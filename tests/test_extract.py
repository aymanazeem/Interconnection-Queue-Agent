import json
import shutil
from unittest.mock import MagicMock

import httpx
import pandas as pd
import pytest
import tiktoken
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from src.config import settings
from src.extract import (
    ESTIMATED_OUTPUT_TOKENS,
    StudyExtract,
    already_extracted_queue_ids,
    build_prompt,
    compute_cost_per_kw,
    extract_all,
    extract_for_project,
    main,
    network_upgrade_total,
    preview_chunks,
    retrieve_chunks,
    run_validation,
    write_extract,
)
from src.ingest_pdfs import open_store
from src.ingest_queue import (
    build_projects_table,
    normalize_frame,
    query_projects,
    read_fixture,
)
from tests.openai_stub import StubOpenAI


@pytest.fixture
def panel(tmp_path, monkeypatch):
    # mirrors the queue panel fixture pattern, redirect the data root then copy the fixture in.
    real_csv = settings.sample_queue_csv
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.sample_queue_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(real_csv, settings.sample_queue_csv)
    build_projects_table(normalize_frame(read_fixture()), settings.queue_db_path)
    return settings.queue_db_path


@pytest.fixture
def store_with_chunks(panel) -> Chroma:
    # panel already redirected data_dir, so the store persists in the same sandbox.
    embeddings = DeterministicFakeEmbedding(size=16)
    store = open_store(embeddings)
    store.add_documents(
        [
            Document(
                page_content="the study estimates a network upgrade cost of 1500000 dollars for 150 mw.",
                metadata={"queue_id": "ac2115", "source": "ac2115.pdf"},
            ),
            Document(
                page_content="a second passage describing the point of interconnection.",
                metadata={"queue_id": "ac2115", "source": "ac2115.pdf"},
            ),
        ]
    )
    return store


def test_study_extract_validates_a_correct_record() -> None:
    extract = StudyExtract.model_validate(
        {"queue_id": "ac2115", "studied_mw": 150.0, "total_network_upgrade_cost_usd": 4_500_000.0}
    )
    assert extract.queue_id == "ac2115"
    assert extract.studied_mw == 150.0


def test_study_extract_rejects_a_malformed_record() -> None:
    with pytest.raises(ValidationError):
        StudyExtract.model_validate({"studied_mw": "not a number"})


def test_compute_cost_per_kw_divides_cost_by_kw() -> None:
    extract = StudyExtract(total_network_upgrade_cost_usd=1_500_000.0, studied_mw=150.0)
    assert compute_cost_per_kw(extract) == pytest.approx(10.0)


def test_network_upgrade_total_prefers_a_single_stated_total() -> None:
    # a stated network total wins, so the total and physical lines are not consulted.
    extract = StudyExtract(
        total_network_upgrade_cost_usd=299_405_000.0,
        total_interconnection_cost_usd=307_257_000.0,
        physical_interconnection_cost_usd=7_852_000.0,
    )
    assert network_upgrade_total(extract) == 299_405_000.0


def test_network_upgrade_total_derives_from_total_minus_physical() -> None:
    # AC2-093 shape, no single network line, so the upgrade is total costs minus the physical cost.
    extract = StudyExtract(
        total_interconnection_cost_usd=280_825_093.0,
        physical_interconnection_cost_usd=2_300_000.0,
    )
    assert network_upgrade_total(extract) == pytest.approx(278_525_093.0)


def test_network_upgrade_total_is_none_when_no_upgrade_figure_is_present() -> None:
    assert network_upgrade_total(StudyExtract(studied_mw=100.0)) is None


def test_network_upgrade_total_is_none_with_a_total_but_no_physical_cost() -> None:
    # the total costs alone cannot separate the network upgrade from the physical cost.
    assert network_upgrade_total(StudyExtract(total_interconnection_cost_usd=280_825_093.0)) is None


def test_compute_cost_per_kw_uses_the_derived_network_total() -> None:
    # the derived case divides total costs minus physical cost by capacity.
    extract = StudyExtract(
        total_interconnection_cost_usd=280_825_093.0,
        physical_interconnection_cost_usd=2_300_000.0,
        studied_mw=675.0,
    )
    assert compute_cost_per_kw(extract) == pytest.approx(
        (280_825_093.0 - 2_300_000.0) / (675.0 * 1000)
    )


def test_compute_cost_per_kw_is_none_when_cost_is_missing() -> None:
    extract = StudyExtract(studied_mw=150.0)
    assert compute_cost_per_kw(extract) is None


def test_compute_cost_per_kw_is_none_when_studied_mw_is_zero() -> None:
    extract = StudyExtract(total_network_upgrade_cost_usd=1000.0, studied_mw=0.0)
    assert compute_cost_per_kw(extract) is None


def test_build_prompt_includes_the_queue_id_and_chunk_text() -> None:
    chunk = Document(page_content="upgrade cost is five million dollars.", metadata={})
    prompt = build_prompt("ac2115", [chunk])
    assert "ac2115" in prompt
    assert "upgrade cost is five million dollars." in prompt


def test_preview_chunks_favors_the_chunk_that_mentions_cost(store_with_chunks) -> None:
    top = preview_chunks(store_with_chunks, "ac2115", k=1)
    assert "network upgrade cost" in top[0].page_content


def test_retrieve_chunks_adds_the_capacity_supplement_without_duplicating(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    embeddings = DeterministicFakeEmbedding(size=16)
    store = open_store(embeddings)
    cost_chunk = Document(page_content="cost chunk", metadata={"queue_id": "ac2115"})
    capacity_chunk = Document(page_content="capacity chunk", metadata={"queue_id": "ac2115"})
    store.add_documents([cost_chunk, capacity_chunk])

    cost_vector = embeddings.embed_query("cost chunk")
    capacity_vector = embeddings.embed_query("capacity chunk")
    combined = retrieve_chunks(store, cost_vector, capacity_vector, "ac2115", k=1)

    contents = {chunk.page_content for chunk in combined}
    assert contents == {"cost chunk", "capacity chunk"}


def _structured_reply(
    parsed: StudyExtract | None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    parsing_error: Exception | None = None,
) -> dict:
    """What the extraction chain returns with include_raw, the parsed record and the raw reply."""
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    raw = AIMessage(content="", usage_metadata=usage)
    return {"raw": raw, "parsed": parsed, "parsing_error": parsing_error}


def test_extract_for_project_overrides_the_model_returned_queue_id() -> None:
    chain = MagicMock()
    chain.invoke.return_value = _structured_reply(StudyExtract(queue_id="wrong-id", studied_mw=100.0))
    result, _ = extract_for_project(chain, "ac2115", "a prompt")
    assert result.queue_id == "ac2115"
    assert result.studied_mw == 100.0


def test_extract_for_project_returns_the_tokens_the_reply_reports() -> None:
    chain = MagicMock()
    chain.invoke.return_value = _structured_reply(StudyExtract(studied_mw=100.0), 900, 40)
    _, usage = extract_for_project(chain, "ac2115", "a prompt")
    assert (usage["input_tokens"], usage["output_tokens"]) == (900, 40)


def test_extract_for_project_skips_a_reply_that_does_not_parse_and_says_why(capsys) -> None:
    chain = MagicMock()
    chain.invoke.return_value = _structured_reply(None, 600, 9, ValueError("bad json\nat line 1"))
    record, usage = extract_for_project(chain, "ac2115", "a prompt")
    assert record is None
    assert (usage["input_tokens"], usage["output_tokens"]) == (600, 9)
    assert "ac2115: no structured reply, skipped, bad json" in capsys.readouterr().out


def test_extract_for_project_returns_no_record_when_the_model_gives_none() -> None:
    chain = MagicMock()
    chain.invoke.return_value = _structured_reply(None, 700, 5)
    record, usage = extract_for_project(chain, "ac2115", "a prompt")
    assert record is None
    assert (usage["input_tokens"], usage["output_tokens"]) == (700, 5)


def test_write_extract_updates_the_panel_cost_per_kw(panel) -> None:
    extract = StudyExtract(
        queue_id="ac2115",
        studied_mw=150.0,
        total_network_upgrade_cost_usd=1_500_000.0,
        notes="upgrade driven by thermal overloads.",
    )
    write_extract(extract)

    rows = query_projects("SELECT cost_per_kw FROM projects WHERE queue_id = 'ac2115'")
    assert rows[0]["cost_per_kw"] == pytest.approx(10.0)

    stored = query_projects("SELECT notes FROM study_extracts WHERE queue_id = 'ac2115'")
    assert stored[0]["notes"] == "upgrade driven by thermal overloads."


def test_write_extract_records_null_cost_when_the_model_found_nothing(panel) -> None:
    write_extract(StudyExtract(queue_id="ac2115"))
    rows = query_projects("SELECT cost_per_kw FROM projects WHERE queue_id = 'ac2115'")
    assert rows[0]["cost_per_kw"] is None


def test_already_extracted_queue_ids_is_empty_before_the_first_write(panel) -> None:
    assert already_extracted_queue_ids() == set()


def test_already_extracted_queue_ids_reflects_a_stored_extract(panel) -> None:
    write_extract(StudyExtract(queue_id="ac2115", studied_mw=100.0))
    assert already_extracted_queue_ids() == {"ac2115"}


def test_dry_run_extract_all_reports_counts_and_never_constructs_a_real_client(
    store_with_chunks, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")

    def _blow_up(*args: object, **kwargs: object) -> None:
        raise AssertionError("dry run must not construct a real client")

    monkeypatch.setattr("src.extract.ChatOpenAI", _blow_up)
    monkeypatch.setattr("src.extract.OpenAIEmbeddings", _blow_up)

    summary = extract_all()
    assert summary["projects"] == 1
    assert summary["input_tokens"] > 0


def test_the_dry_run_estimate_adds_the_reply_schema_and_prices_input_as_cache_writes(
    store_with_chunks, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr("src.extract.build_prompt", lambda queue_id, chunks: "a fixed prompt")
    encoding = tiktoken.get_encoding("o200k_base")
    schema = json.dumps(StudyExtract.model_json_schema())
    expected_input = len(encoding.encode("a fixed prompt")) + len(encoding.encode(schema))

    summary = extract_all()
    assert summary["input_tokens"] == expected_input
    # gpt-6-luna's list prices: $0.125 per million tokens written to the cache, $0.50 for output.
    expected_cost = (expected_input * 0.125 + ESTIMATED_OUTPUT_TOKENS * 0.50) / 1_000_000
    assert summary["cost"] == pytest.approx(expected_cost)


def test_extract_all_writes_the_panel_back_through_the_run_path_with_a_mocked_llm(
    store_with_chunks, monkeypatch
) -> None:
    # exercises the full paid loop offline, retrieve then prompt then chain then write back.
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")

    fixed = StudyExtract(studied_mw=100.0, total_network_upgrade_cost_usd=2_000_000.0)
    chain = MagicMock()
    chain.invoke.return_value = _structured_reply(fixed, 1_234, 56)
    chat = MagicMock()
    chat.with_structured_output.return_value = chain
    monkeypatch.setattr("src.extract.ChatOpenAI", lambda **kwargs: chat)
    monkeypatch.setattr(
        "src.extract.OpenAIEmbeddings", lambda **kwargs: DeterministicFakeEmbedding(size=16)
    )

    summary = extract_all()
    assert summary["projects"] == 1
    # the reported tokens are the ones the reply measured, not an estimate from the prompt.
    assert summary["input_tokens"] == 1_234
    chat.with_structured_output.assert_called_once_with(StudyExtract, include_raw=True)

    rows = query_projects("SELECT cost_per_kw FROM projects WHERE queue_id = 'ac2115'")
    assert rows[0]["cost_per_kw"] == pytest.approx(20.0)


def test_extraction_asks_with_reasoning_off_for_a_reply_in_the_schema(
    store_with_chunks, monkeypatch
) -> None:
    # the whole request path offline, through the real structured output chain to a stub API.
    record = StudyExtract(studied_mw=100.0, total_network_upgrade_cost_usd=2_000_000.0)
    stub = StubOpenAI(record.model_dump_json())
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr(
        "src.extract.ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=stub.http_client)
    )
    monkeypatch.setattr(
        "src.extract.OpenAIEmbeddings", lambda **kwargs: DeterministicFakeEmbedding(size=16)
    )

    summary = extract_all()
    assert summary["projects"] == 1
    # the stub reports 50 input tokens, 10 read from the prompt cache and 30 written to it, so 10
    # are plain input, plus 5 output tokens.
    assert summary["input_tokens"] == 50
    assert summary["cost"] == pytest.approx(
        (10 * 0.10 + 10 * 0.01 + 30 * 0.125 + 5 * 0.50) / 1_000_000
    )
    assert len(stub.paths) == 1 and stub.paths[0].endswith("/chat/completions")
    body = stub.bodies[0]
    assert (body["reasoning_effort"], body["temperature"]) == ("none", 0)
    assert body["service_tier"] == "default"
    assert body["response_format"]["type"] == "json_schema"
    rows = query_projects("SELECT cost_per_kw FROM projects WHERE queue_id = 'ac2115'")
    assert rows[0]["cost_per_kw"] == pytest.approx(20.0)


def test_a_paid_extraction_with_an_unpriced_model_stops_before_any_request(
    store_with_chunks, monkeypatch
) -> None:
    stub = StubOpenAI("{}")
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr(settings, "extract_model", "some-unlisted-model")
    monkeypatch.setattr(
        "src.extract.ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=stub.http_client)
    )
    monkeypatch.setattr(
        "src.extract.OpenAIEmbeddings", lambda **kwargs: DeterministicFakeEmbedding(size=16)
    )

    with pytest.raises(KeyError, match="no price for model 'some-unlisted-model'"):
        extract_all()
    assert stub.paths == []


@pytest.mark.parametrize("parsing_error", [None, ValueError("bad json")])
def test_a_project_with_no_structured_reply_stays_pending(
    store_with_chunks, monkeypatch, parsing_error
) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    chain = MagicMock()
    chain.invoke.return_value = _structured_reply(None, 800, 3, parsing_error)
    chat = MagicMock()
    chat.with_structured_output.return_value = chain
    monkeypatch.setattr("src.extract.ChatOpenAI", lambda **kwargs: chat)
    monkeypatch.setattr(
        "src.extract.OpenAIEmbeddings", lambda **kwargs: DeterministicFakeEmbedding(size=16)
    )

    summary = extract_all()
    assert summary["projects"] == 0
    assert summary["input_tokens"] == 800
    assert already_extracted_queue_ids() == set()


def test_rebuilding_the_panel_keeps_the_extracted_costs(panel) -> None:
    # one study states its megawatts, one omits them and one gives zero, and the last two fall
    # back to the panel capacity.
    write_extract(
        StudyExtract(queue_id="ac2115", studied_mw=120.0, total_network_upgrade_cost_usd=1_500_000.0)
    )
    write_extract(StudyExtract(queue_id="z002", total_network_upgrade_cost_usd=3_000_000.0))
    write_extract(
        StudyExtract(queue_id="z003", studied_mw=0.0, total_network_upgrade_cost_usd=1_000_000.0)
    )
    sql = "SELECT queue_id, cost_per_kw FROM projects WHERE cost_per_kw IS NOT NULL ORDER BY queue_id"
    before = query_projects(sql)

    build_projects_table(normalize_frame(read_fixture()), settings.queue_db_path)

    assert len(before) == 3
    assert query_projects(sql) == before


def test_rebuild_reprocesses_a_project_that_already_has_a_stored_extract(
    store_with_chunks, monkeypatch
) -> None:
    write_extract(StudyExtract(queue_id="ac2115", studied_mw=100.0))
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")

    skipped = extract_all()
    assert skipped["projects"] == 0

    reprocessed = extract_all(rebuild=True)
    assert reprocessed["projects"] == 1


def _serve_lbnl_costs(monkeypatch, rows: list[tuple[str, float, float]]) -> None:
    """Stand in for Berkeley Lab's PJM cost data, with its own sheet and column names."""
    frame = pd.DataFrame(rows, columns=["Project #", "Nameplate MW", "$2022 Network Cost/kW"])
    frame.insert(1, "Queue Date", pd.Timestamp("2020-09-30"))
    frame.insert(2, "Study Type", "System Impact")
    frame.insert(3, "Study Date", pd.Timestamp("2021-08-01"))
    settings.lbnl_costs_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(settings.lbnl_costs_path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="data", index=False)
    monkeypatch.setattr("src.extract.fetch_lbnl_costs", lambda client: settings.lbnl_costs_path)


def test_validation_sets_each_extracted_cost_beside_berkeley_labs(panel, monkeypatch, capsys) -> None:
    write_extract(StudyExtract(queue_id="z002", studied_mw=200, total_network_upgrade_cost_usd=80e6))
    # one study omits its megawatts and one gives zero, so those costs are divided by the panel's
    # 150 MW and 50 MW. z004 isn't in berkeley lab's data, and z005 has no extracted cost.
    write_extract(StudyExtract(queue_id="ac2115", total_network_upgrade_cost_usd=15e6))
    write_extract(StudyExtract(queue_id="z003", studied_mw=0.0, total_network_upgrade_cost_usd=5e6))
    write_extract(StudyExtract(queue_id="z004", studied_mw=120, total_network_upgrade_cost_usd=12e6))
    _serve_lbnl_costs(
        monkeypatch,
        [
            ("ac2115", 160.0, 95.0),
            ("z002", 210.0, 410.0),
            ("z003", 60.0, 99.0),
            ("z005", 300.0, 50.0),
        ],
    )

    run_validation()
    out = capsys.readouterr().out
    assert "Projects with an extracted cost: 4. In Berkeley Lab's PJM cost data: 3." in out
    table = [line.split(maxsplit=6) for line in out.splitlines() if line.startswith(("ac", "z0"))]
    study = "System Impact, August 2021"
    assert table == [
        ["ac2115", "100.00", "95.00", "5.00", "150.0", "160.0", study],
        ["z002", "400.00", "410.00", "-10.00", "200.0", "210.0", study],
        ["z003", "100.00", "99.00", "1.00", "50.0", "60.0", study],
    ]


def test_validation_with_no_extracted_costs_downloads_nothing(panel, monkeypatch, capsys) -> None:
    def must_not_download(client):
        raise AssertionError("nothing to compare, so nothing should be downloaded")

    monkeypatch.setattr("src.extract.fetch_lbnl_costs", must_not_download)
    run_validation()
    assert "no project has an extracted cost yet" in capsys.readouterr().out


def test_validation_says_so_when_the_cost_data_cannot_be_downloaded(panel, monkeypatch, capsys) -> None:
    write_extract(StudyExtract(queue_id="z002", studied_mw=200, total_network_upgrade_cost_usd=80e6))

    def offline(client):
        raise httpx.ConnectError("no network")

    monkeypatch.setattr("src.extract.fetch_lbnl_costs", offline)
    run_validation()
    assert "could not get Berkeley Lab's PJM cost data: no network" in capsys.readouterr().out


def test_validation_says_so_when_the_cost_data_fails_its_checksum(panel, monkeypatch, capsys) -> None:
    write_extract(StudyExtract(queue_id="z002", studied_mw=200, total_network_upgrade_cost_usd=80e6))
    served = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"another file"))
    )
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: served)

    run_validation()
    out = capsys.readouterr().out
    assert "could not get Berkeley Lab's PJM cost data: the downloaded" in out
    assert "not the pinned" in out
    assert not settings.lbnl_costs_path.exists()


def test_validation_without_a_panel_says_to_build_one(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr("sys.argv", ["extract", "--validate"])
    with pytest.raises(SystemExit, match="could not compare the costs: no panel at .*make panel"):
        main()


def test_compute_cost_per_kw_falls_back_to_panel_capacity_when_the_study_omits_mw() -> None:
    extract = StudyExtract(total_network_upgrade_cost_usd=473_529_878.0)
    assert compute_cost_per_kw(extract, capacity_mw=1210.0) == pytest.approx(391.35, abs=0.1)


def test_compute_cost_per_kw_prefers_the_studied_mw_over_the_panel_capacity() -> None:
    extract = StudyExtract(total_network_upgrade_cost_usd=1_000_000.0, studied_mw=100.0)
    # studied mw wins, so the panel figure passed alongside it is ignored.
    assert compute_cost_per_kw(extract, capacity_mw=500.0) == pytest.approx(10.0)


def test_write_extract_falls_back_to_panel_capacity_for_cost_per_kw(panel) -> None:
    capacity = query_projects("SELECT capacity_mw FROM projects WHERE queue_id = 'ac2115'")[0][
        "capacity_mw"
    ]
    write_extract(StudyExtract(queue_id="ac2115", total_network_upgrade_cost_usd=3_000_000.0))
    rows = query_projects("SELECT cost_per_kw FROM projects WHERE queue_id = 'ac2115'")
    assert rows[0]["cost_per_kw"] == pytest.approx(3_000_000.0 / (capacity * 1000))
