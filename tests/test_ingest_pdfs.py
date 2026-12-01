import shutil
import sys
from pathlib import Path

import fitz
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.config import settings
from src.ingest_pdfs import (
    embed_new_pdfs,
    estimate_embedding_cost,
    existing_queue_ids,
    insert_tables,
    load_and_chunk_pdf,
    load_pdf_pages,
    main,
    open_store,
)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    # redirect the data root so tests never touch the real pdf directory or vector store.
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.pdf_raw_dir.mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture
def fixture_pdf(tmp_path, monkeypatch) -> Path:
    # capture the real fixture path before data_dir is redirected, then redirect and copy in.
    real_pdf = settings.sample_study_pdf
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.pdf_raw_dir.mkdir(parents=True, exist_ok=True)
    # the fixture panel keys this project as ac2115, so the pdf keeps that stem.
    destination = settings.pdf_raw_dir / "ac2115.pdf"
    shutil.copy(real_pdf, destination)
    return destination


def draw_table(page: fitz.Page, top: float, rows: list[tuple[str, str]]) -> None:
    """Draw a two column table with ruled lines round every cell."""
    for number, row in enumerate(rows):
        left = 56
        for cell, width in zip(row, (220, 120)):
            box = fitz.Rect(left, top + 20 * number, left + width, top + 20 + 20 * number)
            page.draw_rect(box, color=(0, 0, 0), width=0.8)
            page.insert_text((box.x0 + 4, box.y1 - 6), cell, fontsize=9)
            left += width


def write_cost_table_pdf(path: Path) -> Path:
    """Write a one page pdf whose cost summary is a table with ruled lines round every cell."""
    document = fitz.open()
    page = document.new_page()
    page.insert_text((56, 70), "4 Cost Summary", fontsize=11)
    draw_table(
        page,
        90,
        [
            ("Description", "Total Cost"),
            ("Attachment Facilities", "$ 1,200,000"),
            ("Total Costs", "$ 31,000,000"),
        ],
    )
    document.save(path)
    document.close()
    return path


def write_two_table_pdf(path: Path) -> Path:
    """Write a one page pdf with its footer drawn first, then a heading, two tables and a line."""
    document = fitz.open()
    page = document.new_page()
    page.insert_text((56, 780), "Page 7", fontsize=9)
    page.insert_text((56, 60), "4 Cost Summary", fontsize=11)
    draw_table(page, 80, [("Attachment Facilities", "$ 1,200,000"), ("Total Costs", "$ 31,000,000")])
    draw_table(page, 160, [("Upgrade", "Cost"), ("n1234", "$ 900,000")])
    page.insert_text((56, 240), "Costs are estimates.", fontsize=11)
    document.save(path)
    document.close()
    return path


def test_pymupdf_keeps_each_cost_and_its_amount_on_one_row(tmp_path) -> None:
    # the page's own text puts every cell on a line of its own, which is why tables are added.
    (page,) = load_pdf_pages(write_cost_table_pdf(tmp_path / "table.pdf"))
    assert "4 Cost Summary" in page.page_content
    assert "|Attachment Facilities|$ 1,200,000|" in page.page_content


def test_the_pypdf_reader_adds_no_tables(tmp_path) -> None:
    (page,) = load_pdf_pages(write_cost_table_pdf(tmp_path / "table.pdf"), use_pypdf=True)
    assert "Attachment Facilities $ 1,200,000" in page.page_content
    assert "|" not in page.page_content


# langchain-community's loaders made exactly these pages of this pdf, so a change here changes the
# passages, and so what is embedded.
@pytest.mark.parametrize(
    ("use_pypdf", "expected"),
    [
        (
            False,
            "Page 7\n4 Cost Summary\nAttachment Facilities\n$ 1,200,000\nTotal Costs\n$ 31,000,000\n"
            "Upgrade\nCost\nn1234\n$ 900,000\nCosts are estimates.\n\n\n"
            "|Attachment Facilities|$ 1,200,000|\n|---|---|\n|Total Costs|$ 31,000,000|\n\n\n"
            "|Upgrade|Cost|\n|---|---|\n|n1234|$ 900,000|",
        ),
        (
            True,
            "Page 7\n4 Cost Summary\nAttachment Facilities $ 1,200,000\nTotal Costs $ 31,000,000\n"
            "Upgrade Cost\nn1234 $ 900,000\nCosts are estimates.",
        ),
    ],
)
def test_each_reader_makes_the_page_the_old_loader_made(tmp_path, use_pypdf, expected) -> None:
    (page,) = load_pdf_pages(write_two_table_pdf(tmp_path / "two-tables.pdf"), use_pypdf=use_pypdf)
    assert page.page_content == expected


@pytest.mark.parametrize("use_pypdf", [False, True])
def test_each_reader_gives_one_document_per_page_numbered_from_zero(use_pypdf) -> None:
    pages = load_pdf_pages(settings.sample_study_pdf, use_pypdf=use_pypdf)
    assert [page.metadata for page in pages] == [{"page": 0}, {"page": 1}, {"page": 2}]
    assert "Total Costs" in pages[1].page_content


# the expected pages are what langchain-community's loader made of the same text, so the passages
# stay the same as they were with it.
@pytest.mark.parametrize(
    ("text", "with_table"),
    [
        ("Costs follow.\n\nPage 4", "Costs follow.\n\nTABLE\n\nPage 4"),
        ("Intro\n\nCosts follow.\n\nPage 4", "Intro\n\nTABLE\n\nCosts follow.\n\nPage 4"),
        ("Intro\n\n\nCosts follow.\n\nPage 4", "Intro\n\n\nTABLE\n\n\nCosts follow.\n\nPage 4"),
        ("One paragraph", "One paragraph\n\nTABLE"),
    ],
)
def test_a_table_goes_in_where_the_old_loader_put_it(text, with_table) -> None:
    assert insert_tables(text, "TABLE") == with_table


def test_a_page_without_tables_keeps_its_text() -> None:
    assert insert_tables("Intro\n\nPage 4", "") == "Intro\n\nPage 4"


def test_load_and_chunk_pdf_tags_every_chunk_with_queue_id_and_source(fixture_pdf) -> None:
    chunks = load_and_chunk_pdf(fixture_pdf)
    assert len(chunks) > 0
    assert all(chunk.metadata["queue_id"] == "ac2115" for chunk in chunks)
    assert all(chunk.metadata["source"] == "ac2115.pdf" for chunk in chunks)
    assert all(chunk.page_content.strip() for chunk in chunks)


def test_estimate_embedding_cost_scales_with_token_count() -> None:
    chunks = [Document(page_content="network upgrade cost estimate " * 50)]
    tokens, cost = estimate_embedding_cost(chunks)
    assert tokens > 0
    assert cost > 0
    assert cost == pytest.approx(tokens / 1_000_000 * 0.02)


def test_dry_run_reports_counts_and_never_constructs_a_real_client(fixture_pdf, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")

    def _blow_up(*args: object, **kwargs: object) -> None:
        raise AssertionError("dry run must not construct a real embeddings client")

    monkeypatch.setattr("src.ingest_pdfs.OpenAIEmbeddings", _blow_up)

    summary = embed_new_pdfs()
    assert summary["pdfs"] == 1
    assert summary["chunks"] > 0
    assert summary["tokens"] > 0


def test_second_run_skips_a_pdf_already_in_the_store(fixture_pdf, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(
        "src.ingest_pdfs.OpenAIEmbeddings", lambda **kwargs: DeterministicFakeEmbedding(size=16)
    )

    first = embed_new_pdfs()
    assert first["pdfs"] == 1

    second = embed_new_pdfs()
    assert second["pdfs"] == 0


def test_rebuild_re_embeds_a_pdf_already_in_the_store(fixture_pdf, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(
        "src.ingest_pdfs.OpenAIEmbeddings", lambda **kwargs: DeterministicFakeEmbedding(size=16)
    )

    embed_new_pdfs()
    rebuilt = embed_new_pdfs(rebuild=True)
    assert rebuilt["pdfs"] == 1


def test_a_paid_embed_without_a_key_stops_before_reading_any_pdf(fixture_pdf, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(sys, "argv", ["ingest_pdfs"])

    def must_not_load(*args, **kwargs):
        raise AssertionError("no pdf should be read without a key")

    monkeypatch.setattr("src.ingest_pdfs.load_pdf_pages", must_not_load)
    with pytest.raises(SystemExit, match="no real OpenAI key"):
        main()


def test_existing_queue_ids_reflects_stored_metadata(sandbox) -> None:
    embeddings = DeterministicFakeEmbedding(size=8)
    store = open_store(embeddings)
    store.add_documents([Document(page_content="hello", metadata={"queue_id": "ac2115"})])
    assert existing_queue_ids(store) == {"ac2115"}


def test_store_and_retrieve_round_trip_with_fake_embeddings(sandbox) -> None:
    embeddings = DeterministicFakeEmbedding(size=32)
    store = open_store(embeddings)
    matching = Document(
        page_content="network upgrade cost estimate for the project",
        metadata={"queue_id": "ac2115", "source": "ac2115.pdf"},
    )
    other = Document(
        page_content="unrelated background paragraph about the weather",
        metadata={"queue_id": "z002", "source": "z002.pdf"},
    )
    store.add_documents([matching, other])

    results = store.similarity_search("network upgrade cost estimate for the project", k=1)
    assert results[0].metadata["queue_id"] == "ac2115"
