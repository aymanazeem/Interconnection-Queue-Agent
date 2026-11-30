import shutil
from unittest.mock import MagicMock

import httpx
import pandas as pd
import pytest

from src.config import REPO_ROOT, settings
from src.fetch_pdfs import (
    ALREADY_DOWNLOADED,
    DOWNLOADED,
    NO_REPORT,
    NOT_IN_PANEL,
    build_study_urls,
    fetch_all,
    fetch_named,
    fetch_study_pdf,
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
    counts = fetch_named(["AG1-004", "AG1-999", "AG1-001"])
    assert six_candidates == ["AG1-004", "AG1-001"]
    assert counts == {DOWNLOADED: 1, ALREADY_DOWNLOADED: 0, NO_REPORT: 1, NOT_IN_PANEL: 1}
    assert f"AG1-999: {NOT_IN_PANEL}" in capsys.readouterr().out
