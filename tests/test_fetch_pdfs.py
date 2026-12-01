import shutil
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pandas as pd
import pytest

from src.config import REPO_ROOT, settings
from src.fetch_pdfs import (
    ALREADY_DOWNLOADED,
    DOWNLOADED,
    MAX_FETCH_ATTEMPTS,
    NO_REPORT,
    NOT_IN_PANEL,
    PJM_UNAVAILABLE,
    build_study_urls,
    fetch_all,
    fetch_named,
    fetch_study_pdf,
    main,
    normalize_pdf_id,
    queue_window,
    select_candidate_queue_ids,
    verify_local_pdfs,
    window_order,
)
from src.ingest_queue import SOURCE_COLUMNS, build_projects_table, normalize_frame


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    # redirect the data root to a sandbox so the test never touches the real pdf directory.
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.pdf_raw_dir.mkdir(parents=True, exist_ok=True)
    return settings.pdf_raw_dir


def test_normalize_pdf_id_lowercases_and_strips_the_hyphen() -> None:
    assert normalize_pdf_id("AC2-115") == "ac2115"


def test_build_study_urls_tries_the_impact_study_first() -> None:
    impact_url, feasibility_url = build_study_urls("AC2-115")
    assert impact_url == (
        "https://www.pjm.com/pjmfiles/pub/planning/project-queues/"
        "impact_studies/ac2115_imp.pdf"
    )
    assert feasibility_url == (
        "https://www.pjm.com/pjmfiles/pub/planning/project-queues/feas_docs/ac2115_fea.pdf"
    )


def test_offline_verification_reads_the_committed_fixture_pdf(sandbox) -> None:
    # data_dir is already redirected to the sandbox, so read the real fixture off repo root.
    real_pdf = REPO_ROOT / "data" / "fixtures" / "sample_study.pdf"
    if not real_pdf.exists():
        pytest.skip("sample_study.pdf fixture is not committed")
    shutil.copy(real_pdf, sandbox / "ac2115.pdf")
    summary = verify_local_pdfs()
    assert summary == {"checked": 1, "readable": 1}


def test_offline_verification_flags_an_unreadable_file(sandbox) -> None:
    (sandbox / "z001.pdf").write_bytes(b"not a real pdf")
    summary = verify_local_pdfs()
    assert summary == {"checked": 1, "readable": 0}


def test_fetch_study_pdf_skips_the_network_when_the_file_already_exists(sandbox) -> None:
    (sandbox / "ac2115.pdf").write_bytes(b"%PDF-1.4 fixture stand in")
    client = MagicMock(spec=httpx.Client)
    client.get.side_effect = AssertionError("should not fetch when the file already exists")
    assert fetch_study_pdf("ac2115", client) == ALREADY_DOWNLOADED
    client.get.assert_not_called()


def test_queue_window_reads_newer_and_older_ids() -> None:
    assert queue_window("AG1-462") == "AG1"
    assert queue_window("U1-001") == "U1"
    assert queue_window("T179") == "T"
    assert queue_window("N05_O24") == "N"
    # some ids end in a letter.
    assert queue_window("AG1-392A") == "AG1"
    assert queue_window("B09b") == "B"
    # a hyphenated id that doesn't fit the newer pattern isn't read as an older one.
    assert queue_window("C01-1013") is None


def test_window_order_puts_pjms_windows_in_sequence() -> None:
    windows = ["A", "T", "U1", "U4", "Z2", "AA1", "AB2", "AF2", "AG1", "AG2", "AH1", "AJ1"]
    assert sorted(reversed(windows), key=window_order) == windows


def _study_era_row(queue_id: str, request_date: str, status: str) -> dict:
    # a minimal panel row in the source layout, only the fields the selection reads matter.
    return {
        "queue_id": queue_id,
        "project_name": queue_id,
        "capacity_mw": "100",
        "fuel_type": "solar",
        "status": status,
        "request_date": request_date,
        "in_service_date": "",
        "county": "",
        "state": "PA",
        "poi": "",
    }


def _build_panel(rows: list[dict]) -> None:
    frame = pd.DataFrame(rows, columns=SOURCE_COLUMNS)
    build_projects_table(normalize_frame(frame), settings.queue_db_path)


def test_selection_keeps_to_the_windows_with_reports_whatever_the_dates(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    _build_panel(
        [
            _study_era_row("AH1-001", "2020-09-29", "active"),
            _study_era_row("AG2-001", "2020-10-01", "active"),
            _study_era_row("AG1-462", "2020-10-01", "active"),
            _study_era_row("AG1-010", "2020-09-30", "active"),
            _study_era_row("AF2-020", "2019-12-01", "withdrawn"),
            _study_era_row("AF2-021", "2019-12-01", "operational"),
            _study_era_row("T179", "2008-01-31", "withdrawn"),
        ]
    )
    assert select_candidate_queue_ids(10) == ["AG1-462", "AG1-010", "AF2-020", "T179"]


def test_the_last_window_setting_moves_the_cutoff(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "pdf_last_window", "AF2")
    _build_panel(
        [
            _study_era_row("AG1-010", "2020-09-30", "active"),
            _study_era_row("AF2-020", "2019-12-01", "active"),
        ]
    )
    assert select_candidate_queue_ids(10) == ["AF2-020"]


def test_projects_that_applied_the_same_day_are_taken_in_queue_id_order(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    ids = [f"AG1-{n:03d}" for n in range(1, 7)]
    _build_panel([_study_era_row(queue_id, "2020-09-30", "active") for queue_id in reversed(ids)])
    assert select_candidate_queue_ids(3) == ids[:3]


def test_selection_respects_the_cap(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    _build_panel(
        [
            _study_era_row("AG1-001", "2020-09-30", "active"),
            _study_era_row("AF2-002", "2019-11-01", "active"),
            _study_era_row("AE2-003", "2018-11-01", "withdrawn"),
        ]
    )
    assert len(select_candidate_queue_ids(2)) == 2


@pytest.fixture
def six_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    ids = [f"AG1-{n:03d}" for n in range(1, 7)]
    _build_panel([_study_era_row(queue_id, "2020-09-30", "active") for queue_id in ids])
    tried = []

    def fake_fetch(queue_id, client):
        tried.append(queue_id)
        # the first two projects have no report.
        return NO_REPORT if queue_id in ("AG1-001", "AG1-002") else DOWNLOADED

    monkeypatch.setattr("src.fetch_pdfs.fetch_study_pdf", fake_fetch)
    return tried


def test_the_fetch_moves_on_until_it_has_enough_reports(six_candidates, capsys) -> None:
    counts = fetch_all(3)
    assert six_candidates == ["AG1-001", "AG1-002", "AG1-003", "AG1-004", "AG1-005"]
    assert counts == {DOWNLOADED: 3, ALREADY_DOWNLOADED: 0, NO_REPORT: 2}
    assert f"AG1-001: {NO_REPORT}" in capsys.readouterr().out


def test_the_fetch_tries_a_limited_number_of_projects(six_candidates, monkeypatch) -> None:
    monkeypatch.setattr(settings, "pdf_candidates_per_report", 1)
    counts = fetch_all(3)
    assert six_candidates == ["AG1-001", "AG1-002", "AG1-003"]
    assert counts[DOWNLOADED] == 1


def test_named_projects_are_fetched_and_unknown_ids_reported(six_candidates, capsys) -> None:
    counts = fetch_named(["AG1-004", "AG1-999", "AG1-001", "AG1-004"])
    assert six_candidates == ["AG1-004", "AG1-001"]
    assert counts == {DOWNLOADED: 1, ALREADY_DOWNLOADED: 0, NO_REPORT: 1, NOT_IN_PANEL: 1}
    assert f"AG1-999: {NOT_IN_PANEL}" in capsys.readouterr().out


PDF_BYTES = b"%PDF-1.4 a stand-in report"


class StandInPJM:
    """Answers the fetch's requests in place of PJM's site: a page for each url set, 404 otherwise."""

    def __init__(self) -> None:
        self.pages: dict[str, tuple[int, bytes]] = {}
        self.requested: list[str] = []
        self.down = False

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requested.append(str(request.url))
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        status, body = self.pages.get(str(request.url), (404, b"not found"))
        return httpx.Response(status, content=body)


@pytest.fixture
def pjm(sandbox, monkeypatch) -> StandInPJM:
    stand_in = StandInPJM()
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(stand_in.answer), **kwargs),
    )
    monkeypatch.setattr(settings, "pdf_fetch_delay_seconds", 0)
    # the retries wait with time.sleep.
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return stand_in


@pytest.fixture
def six_projects(sandbox) -> list[str]:
    ids = [f"AG1-{n:03d}" for n in range(1, 7)]
    _build_panel([_study_era_row(queue_id, "2020-09-30", "active") for queue_id in ids])
    return ids


def test_a_report_at_the_second_address_is_downloaded(pjm, sandbox) -> None:
    impact_url, feasibility_url = build_study_urls("AG1-001")
    pjm.pages[feasibility_url] = (200, PDF_BYTES)
    assert fetch_study_pdf("AG1-001", httpx.Client()) == DOWNLOADED
    assert (sandbox / "AG1-001.pdf").read_bytes() == PDF_BYTES
    assert pjm.requested == [impact_url, feasibility_url]


def test_a_missing_report_or_a_web_page_in_its_place_is_no_report(pjm, sandbox) -> None:
    impact_url, _ = build_study_urls("AG1-002")
    pjm.pages[impact_url] = (200, b"<html>no such report</html>")
    _, gone_url = build_study_urls("AG1-003")
    pjm.pages[gone_url] = (410, b"gone")
    for queue_id in ("AG1-001", "AG1-002", "AG1-003"):
        assert fetch_study_pdf(queue_id, httpx.Client()) == NO_REPORT
    assert list(sandbox.glob("*.pdf")) == []


def test_an_interrupted_write_leaves_no_report_to_skip_next_time(pjm, sandbox, monkeypatch) -> None:
    impact_url, _ = build_study_urls("AG1-001")
    pjm.pages[impact_url] = (200, PDF_BYTES)
    write_bytes = Path.write_bytes

    def write_half_then_fail(path, data):
        write_bytes(path, data[: len(data) // 2])
        raise OSError("no space left on the disk")

    monkeypatch.setattr(Path, "write_bytes", write_half_then_fail)
    with pytest.raises(OSError):
        fetch_study_pdf("AG1-001", httpx.Client())
    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    assert fetch_study_pdf("AG1-001", httpx.Client()) == DOWNLOADED
    assert (sandbox / "AG1-001.pdf").read_bytes() == PDF_BYTES


def test_reports_already_on_disk_count_towards_the_sample(pjm, six_projects, sandbox) -> None:
    for queue_id in six_projects[:3]:
        (sandbox / f"{queue_id}.pdf").write_bytes(PDF_BYTES)
    assert fetch_all(3) == {DOWNLOADED: 0, ALREADY_DOWNLOADED: 3, NO_REPORT: 0}
    assert pjm.requested == []


def test_the_fetch_stops_when_pjms_site_cant_be_reached(pjm, six_projects, capsys) -> None:
    pjm.down = True
    counts = fetch_all(3)
    assert counts == {DOWNLOADED: 0, ALREADY_DOWNLOADED: 0, NO_REPORT: 0, PJM_UNAVAILABLE: 1}
    # the first address, with its retries, and nothing after it.
    assert len(pjm.requested) == MAX_FETCH_ATTEMPTS
    assert "stopped early" in capsys.readouterr().out


@pytest.mark.parametrize("status", [302, 403, 429, 503])
def test_a_redirect_or_an_error_other_than_not_found_stops_the_fetch_rather_than_counting_as_no_report(
    pjm, six_projects, status, capsys
) -> None:
    impact_url, _ = build_study_urls(six_projects[0])
    pjm.pages[impact_url] = (status, b"refused")
    assert fetch_all(3)[PJM_UNAVAILABLE] == 1
    assert pjm.requested == [impact_url]
    assert f"PJM's site answered {status} " in capsys.readouterr().out


def test_the_command_fails_when_pjms_site_fails(pjm, six_projects, monkeypatch, capsys) -> None:
    pjm.down = True
    monkeypatch.setattr(sys, "argv", ["fetch_pdfs"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    assert "PJM's site gave no answer" in capsys.readouterr().out


def test_named_projects_from_the_command_line_are_fetched_once_each(
    pjm, six_projects, monkeypatch, capsys
) -> None:
    impact_url, _ = build_study_urls("AG1-004")
    pjm.pages[impact_url] = (200, PDF_BYTES)
    monkeypatch.setattr(sys, "argv", ["fetch_pdfs", "--ids", "AG1-004", "AG1-004", "XYZ-1"])
    main()
    assert capsys.readouterr().out.endswith(
        "tried 1: 1 downloaded, 0 already downloaded, 0 no report found. "
        "1 not in the panel, so not tried\n"
    )


def test_offline_and_named_projects_cannot_be_combined(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["fetch_pdfs", "--offline", "--ids", "AG1-004"])
    with pytest.raises(SystemExit):
        main()
