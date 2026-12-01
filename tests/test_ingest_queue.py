import shutil
import sys
import threading
from datetime import date, datetime

import duckdb
import gridstatus
import openpyxl
import pandas as pd
import pytest

from src.config import settings
from src.fetch_queue import sha256_of
from src.ingest_queue import (
    GRIDSTATUS_COLUMNS,
    LBNL_SHEET,
    SOURCE_COLUMNS,
    build_panel,
    build_projects_table,
    load_source,
    main,
    normalize_frame,
    normalize_fuel,
    query_projects,
    read_fixture,
)

FIXTURE_CSV = settings.sample_queue_csv

# the schema the agent tool relies on, in declaration order.
EXPECTED_SCHEMA = [
    ("queue_id", "VARCHAR"),
    ("project_name", "VARCHAR"),
    ("iso", "VARCHAR"),
    ("capacity_mw", "DOUBLE"),
    ("fuel_type", "VARCHAR"),
    ("status", "VARCHAR"),
    ("request_date", "DATE"),
    ("in_service_date", "DATE"),
    ("withdrawn_date", "DATE"),
    ("operational_date", "DATE"),
    ("county", "VARCHAR"),
    ("state", "VARCHAR"),
    ("poi", "VARCHAR"),
    ("cost_per_kw", "DOUBLE"),
    ("queue_age_days", "INTEGER"),
    ("is_withdrawn", "BOOLEAN"),
]


@pytest.fixture
def panel(tmp_path, monkeypatch):
    # redirect the data root to a sandbox so the test never touches the real panel, then
    # copy the committed fixture in so read_fixture still resolves through config.
    real_csv = settings.sample_queue_csv
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.sample_queue_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(real_csv, settings.sample_queue_csv)
    build_projects_table(normalize_frame(read_fixture()), settings.queue_db_path)
    return settings.queue_db_path


def test_fixture_loads_expected_row_count(panel) -> None:
    rows = query_projects("SELECT count(*) AS n FROM projects")
    assert rows[0]["n"] == 15


def test_projects_schema_matches_contract(panel) -> None:
    rows = query_projects(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_name = 'projects' ORDER BY ordinal_position"
    )
    schema = [(row["column_name"], row["data_type"]) for row in rows]
    assert schema == EXPECTED_SCHEMA


def test_a_new_panel_has_an_empty_study_extracts_table(panel) -> None:
    # queries that join study_extracts, such as the eval's, work before the first extraction.
    assert query_projects("SELECT count(*) AS n FROM study_extracts")[0]["n"] == 0


def test_panel_queries_cannot_read_local_files(panel, tmp_path) -> None:
    secret = tmp_path / "secret.env"
    secret.write_text("OPENAI_API_KEY=sk-not-for-the-agent\n")
    table = tmp_path / "secret.csv"
    table.write_text("key\nsk-not-for-the-agent\n")
    for sql in (
        f"SELECT * FROM read_text('{secret}')",
        f"SELECT * FROM read_csv('{secret}')",
        # a quoted path with a known extension is read as a file.
        f"SELECT * FROM '{table}'",
        f"WITH leaked AS (SELECT * FROM read_text('{secret}')) SELECT * FROM leaked",
    ):
        with pytest.raises(duckdb.PermissionException):
            query_projects(sql)


def test_status_normalization_maps_in_service_to_operational(panel) -> None:
    rows = query_projects("SELECT status FROM projects WHERE queue_id = 'z014'")
    assert rows[0]["status"] == "operational"


def test_status_normalization_falls_back_to_other(panel) -> None:
    rows = query_projects("SELECT status FROM projects WHERE queue_id = 'z009'")
    assert rows[0]["status"] == "other"


def test_fuel_normalization_maps_photovoltaic_to_solar() -> None:
    assert normalize_fuel("Photovoltaic") == "solar"


def test_fuel_normalization_maps_battery_to_storage() -> None:
    assert normalize_fuel("battery") == "storage"


def test_fuel_normalization_keeps_berkeley_labs_other_named_fuels() -> None:
    assert [normalize_fuel(fuel) for fuel in ("Coal", "Nuclear", "Oil", "Diesel")] == [
        "coal",
        "nuclear",
        "oil",
        "diesel",
    ]
    # hybrids other than solar with storage stay in other, as do fuels Berkeley Lab lists as other.
    assert normalize_fuel("Wind+Battery") == "other"
    assert normalize_fuel("Other") == "other"


def _queue_ages() -> dict[str, int | None]:
    rows = query_projects("SELECT queue_id, queue_age_days FROM projects")
    return {row["queue_id"]: row["queue_age_days"] for row in rows}


def test_queue_age_ends_when_a_project_leaves_the_queue_or_the_data_ends(panel) -> None:
    ages = _queue_ages()
    # withdrawn, from its request to its withdrawal.
    assert ages["z002"] == (date(2021, 3, 1) - date(2019, 6, 1)).days
    # operational, from its request to the day it began operating.
    assert ages["z004"] == (date(2020, 6, 30) - date(2017, 5, 20)).days
    # active and suspended, to the end of the data rather than to today.
    assert ages["ac2115"] == (settings.lbnl_data_end - date(2021, 3, 15)).days
    assert ages["z007"] == (settings.lbnl_data_end - date(2016, 11, 11)).days


def test_queue_age_is_null_when_its_end_is_unknown_or_before_the_request(panel) -> None:
    ages = _queue_ages()
    # withdrawn with no withdrawal date.
    assert ages["z006"] is None
    # a withdrawal date before the request date.
    assert ages["z013"] is None


def test_queue_age_stops_at_the_data_end_date_given(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    frame = normalize_frame(pd.read_csv(FIXTURE_CSV, dtype=str, keep_default_na=False))
    build_projects_table(frame, settings.queue_db_path, data_end=date(2030, 1, 1))
    ages = _queue_ages()
    assert ages["ac2115"] == (date(2030, 1, 1) - date(2021, 3, 15)).days
    assert ages["z002"] == (date(2021, 3, 1) - date(2019, 6, 1)).days
    assert query_projects("SELECT DISTINCT iso FROM projects") == [{"iso": settings.iso}]


def _ages_of(rows: list[dict]) -> dict[str, int | None]:
    """Build a panel from rows in the canonical layout, blank wherever a row names no value."""
    raw = pd.DataFrame([{**dict.fromkeys(SOURCE_COLUMNS, ""), **row} for row in rows])
    build_projects_table(normalize_frame(raw), settings.queue_db_path)
    return _queue_ages()


def test_a_status_the_panel_does_not_recognise_ends_on_any_date_it_has(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    applied = {"request_date": "2019-01-01"}
    ages = _ages_of([
        {"queue_id": "r1", "status": "Retracted", "withdrawn_date": "2021-01-01", **applied},
        {"queue_id": "r2", "status": "Deactivated", "operational_date": "2020-01-01", **applied},
        {"queue_id": "r3", "status": "Under Construction", **applied},
        {"queue_id": "r4", "status": "Retracted", "withdrawn_date": "2021-01-01",
         "operational_date": "2020-01-01", **applied},
    ])
    assert ages == {
        "r1": (date(2021, 1, 1) - date(2019, 1, 1)).days,
        "r2": (date(2020, 1, 1) - date(2019, 1, 1)).days,
        "r3": (settings.lbnl_data_end - date(2019, 1, 1)).days,
        "r4": (date(2021, 1, 1) - date(2019, 1, 1)).days,
    }


def test_a_project_that_leaves_the_queue_the_day_it_applied_has_an_age_of_zero(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    same_day = {"request_date": "2019-01-01"}
    ages = _ages_of([
        {"queue_id": "w1", "status": "Withdrawn", "withdrawn_date": "2019-01-01", **same_day},
        {"queue_id": "o1", "status": "Operational", "operational_date": "2019-01-01", **same_day},
    ])
    assert ages == {"w1": 0, "o1": 0}


def test_an_operating_project_with_no_operating_date_has_no_queue_age(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    ages = _ages_of([{"queue_id": "o1", "status": "Operational", "request_date": "2019-01-01"}])
    assert ages == {"o1": None}


def test_the_live_queue_counts_queue_age_to_the_day_it_is_pulled(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    fixture = pd.read_csv(FIXTURE_CSV, dtype=str, keep_default_na=False)
    monkeypatch.setattr("src.ingest_queue.read_gridstatus", lambda: fixture)
    build_panel("gridstatus", None)
    assert _queue_ages()["ac2115"] == (date.today() - date(2021, 3, 15)).days


# the columns gridstatus 0.37.0 gives PJM's queue, written out rather than taken from
# GRIDSTATUS_COLUMNS, so a misspelt mapping fails here.
GRIDSTATUS_PJM_COLUMNS = [
    "Queue ID", "Project Name", "Interconnecting Entity", "County", "State",
    "Interconnection Location", "Transmission Owner", "Generation Type", "Capacity (MW)",
    "Summer Capacity (MW)", "Winter Capacity (MW)", "Queue Date", "Status",
    "Proposed Completion Date", "Withdrawn Date", "Withdrawal Comment", "Actual Completion Date",
]


def test_the_live_queue_keeps_its_withdrawal_and_operating_dates(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    class StandInPJM:
        def __init__(self, api_key=None) -> None:
            pass

        def get_interconnection_queue(self) -> pd.DataFrame:
            applied = {"Queue Date": pd.Timestamp("2015-01-01")}
            rows = [
                {"Queue ID": "AB1-001", "Status": "Withdrawn", **applied,
                 "Withdrawn Date": pd.Timestamp("2016-01-01")},
                {"Queue ID": "AB1-002", "Status": "In Service", **applied,
                 "Actual Completion Date": pd.Timestamp("2018-01-01")},
            ]
            return pd.DataFrame(rows, columns=GRIDSTATUS_PJM_COLUMNS)

    monkeypatch.setattr(gridstatus, "PJM", StandInPJM)
    build_panel("gridstatus", None)
    rows = query_projects(
        "SELECT queue_id, status, withdrawn_date, operational_date, queue_age_days FROM projects "
        "ORDER BY queue_id"
    )
    assert rows == [
        {"queue_id": "AB1-001", "status": "withdrawn", "withdrawn_date": date(2016, 1, 1),
         "operational_date": None, "queue_age_days": 365},
        {"queue_id": "AB1-002", "status": "operational", "withdrawn_date": None,
         "operational_date": date(2018, 1, 1), "queue_age_days": 1096},
    ]


def test_query_projects_returns_dicts_and_keeps_the_real_pjm_id(panel) -> None:
    rows = query_projects("SELECT queue_id FROM projects WHERE queue_id = 'ac2115'")
    assert rows == [{"queue_id": "ac2115"}]


def test_query_projects_rejects_a_non_select() -> None:
    with pytest.raises(ValueError):
        query_projects("DROP TABLE projects")


def test_query_projects_rejects_stacked_statements() -> None:
    with pytest.raises(ValueError):
        query_projects("SELECT 1; DROP TABLE projects")


def test_query_projects_accepts_a_with_clause_but_still_cannot_write(panel) -> None:
    rows = query_projects(
        "WITH solar AS (SELECT * FROM projects WHERE fuel_type = 'solar') "
        "SELECT count(*) AS n FROM solar"
    )
    assert rows[0]["n"] > 0
    before = query_projects("SELECT count(*) AS n FROM projects")[0]["n"]
    with pytest.raises(duckdb.Error, match="read-only"):
        query_projects("WITH gone AS (SELECT queue_id FROM projects) DELETE FROM projects")
    assert query_projects("SELECT count(*) AS n FROM projects")[0]["n"] == before


def test_a_query_that_runs_too_long_is_stopped_with_a_plain_message(panel, monkeypatch) -> None:
    monkeypatch.setattr("src.ingest_queue.QUERY_TIMEOUT_SECONDS", 0.2)
    runaway = "SELECT sum(a.range * b.range) AS s FROM range(100000) a, range(100000) b"
    with pytest.raises(ValueError, match="ran for more than 0.2 seconds and was stopped"):
        query_projects(runaway)
    assert query_projects("SELECT count(*) AS n FROM projects")[0]["n"] == 15


def test_a_query_stopped_while_its_rows_are_read_gets_the_same_message(panel, monkeypatch) -> None:
    monkeypatch.setattr("src.ingest_queue.QUERY_TIMEOUT_SECONDS", 0.2)
    # a join with no condition streams its rows back, so the stop lands while they are read.
    runaway = "SELECT a.range AS x, b.range AS y FROM range(100000) a, range(100000) b"
    with pytest.raises(ValueError, match="was stopped"):
        query_projects(runaway)


def test_a_stop_duckdb_reports_as_another_error_gets_the_same_message(panel, monkeypatch) -> None:
    # a stop that lands while rows are read sometimes comes back as an invalid input error, but
    # not every time, so a stand-in for the connection always does that.
    monkeypatch.setattr("src.ingest_queue.QUERY_TIMEOUT_SECONDS", 0.05)

    class StoppedWhileReading:
        description = [("x",)]

        def __init__(self) -> None:
            self.interrupted = threading.Event()

        def execute(self, sql: str) -> "StoppedWhileReading":
            return self

        def fetchmany(self, size: int | None = None) -> list:
            self.interrupted.wait(timeout=5)
            raise duckdb.InvalidInputException(
                "Attempting to execute an unsuccessful or closed pending query result"
            )

        fetchall = fetchmany

        def interrupt(self) -> None:
            self.interrupted.set()

        def close(self) -> None:
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: StoppedWhileReading())
    for max_rows in (None, 51):
        with pytest.raises(ValueError, match="was stopped"):
            query_projects("SELECT 1 AS x", max_rows=max_rows)


def test_a_row_cap_stops_reading_a_huge_result_early(panel, monkeypatch) -> None:
    monkeypatch.setattr("src.ingest_queue.QUERY_TIMEOUT_SECONDS", 5.0)
    huge = "SELECT a.queue_id, b.range FROM projects a, range(1000000000) b"
    assert len(query_projects(huge, max_rows=51)) == 51


def test_a_query_with_two_columns_of_the_same_name_is_refused(panel) -> None:
    # each row becomes a dict, so one of the two would be lost.
    with pytest.raises(ValueError, match="more than one column named queue_id"):
        query_projects(
            "SELECT a.queue_id, b.queue_id FROM projects a JOIN projects b ON a.state = b.state"
        )


def test_query_projects_rejects_words_that_only_start_like_select_or_with() -> None:
    for sql in ("selection FROM projects", "WITHOUT ROWID", "withdrawn_date FROM projects"):
        with pytest.raises(ValueError, match="only select statements"):
            query_projects(sql)


def test_unparseable_date_becomes_null(panel) -> None:
    rows = query_projects(
        "SELECT request_date, queue_age_days FROM projects WHERE queue_id = 'z015'"
    )
    assert rows[0]["request_date"] is None
    assert rows[0]["queue_age_days"] is None


def test_missing_capacity_becomes_null(panel) -> None:
    rows = query_projects("SELECT capacity_mw FROM projects WHERE queue_id = 'z013'")
    assert rows[0]["capacity_mw"] is None


def test_capacity_strips_commas(panel) -> None:
    rows = query_projects("SELECT capacity_mw FROM projects WHERE queue_id = 'z014'")
    assert rows[0]["capacity_mw"] == 1250.0


def test_is_withdrawn_tracks_status(panel) -> None:
    rows = query_projects(
        "SELECT is_withdrawn FROM projects WHERE queue_id IN ('z002', 'ac2115') ORDER BY queue_id"
    )
    assert [row["is_withdrawn"] for row in rows] == [False, True]


# the columns of Berkeley Lab's workbook that the panel reads, written out so that a misspelt name
# in LBNL_COLUMNS fails here rather than only on the real workbook.
LBNL_WORKBOOK_COLUMNS = [
    "q_id", "project_name", "mw_1", "type_clean", "q_status", "q_date", "prop_date", "wd_date",
    "on_date", "county", "state", "poi_name", "region",
]


def _write_lbnl_workbook(path, rows: list[dict]) -> None:
    """Write a minimal workbook in the LBNL layout, a banner row above the real header."""
    columns = LBNL_WORKBOOK_COLUMNS
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = LBNL_SHEET
    sheet.append(["Queued Up banner row"])
    sheet.append(columns)
    for row in rows:
        sheet.append([row.get(column, "") for column in columns])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


LBNL_ROWS = [
    {"q_id": "AG1-001", "q_status": "withdrawn", "mw_1": 80, "region": "PJM"},
    {"q_id": "J1234", "q_status": "active", "mw_1": 200, "region": "MISO"},
]


def test_lbnl_source_reads_the_pinned_workbook_by_default(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    _write_lbnl_workbook(settings.lbnl_workbook_path, LBNL_ROWS)
    monkeypatch.setattr(settings, "lbnl_workbook_sha256", sha256_of(settings.lbnl_workbook_path))
    raw = load_source("lbnl", None)
    assert raw["queue_id"].tolist() == ["AG1-001"]


def test_lbnl_source_refuses_a_default_workbook_that_is_not_the_pinned_release(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    _write_lbnl_workbook(settings.lbnl_workbook_path, LBNL_ROWS)
    with pytest.raises(ValueError, match="not the pinned release"):
        load_source("lbnl", None)


def test_lbnl_source_reads_a_named_workbook_without_the_checksum(tmp_path) -> None:
    path = tmp_path / "another_release.xlsx"
    _write_lbnl_workbook(path, LBNL_ROWS)
    assert load_source("lbnl", path)["queue_id"].tolist() == ["AG1-001"]


def test_a_berkeley_lab_workbook_keeps_its_withdrawal_and_operating_dates(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    path = tmp_path / "another_release.xlsx"
    applied = {"q_date": datetime(2015, 1, 1), "region": "PJM"}
    _write_lbnl_workbook(path, [
        {"q_id": "AB1-001", "q_status": "withdrawn", "wd_date": datetime(2016, 1, 1), **applied},
        {"q_id": "AB1-002", "q_status": "operational", "on_date": datetime(2018, 1, 1), **applied},
    ])
    build_panel("lbnl", path)
    rows = query_projects(
        "SELECT queue_id, withdrawn_date, operational_date, queue_age_days FROM projects "
        "ORDER BY queue_id"
    )
    assert rows == [
        {"queue_id": "AB1-001", "withdrawn_date": date(2016, 1, 1), "operational_date": None,
         "queue_age_days": 365},
        {"queue_id": "AB1-002", "withdrawn_date": None, "operational_date": date(2018, 1, 1),
         "queue_age_days": 1096},
    ]


def test_a_named_workbook_build_says_which_date_queue_age_counts_to(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    path = tmp_path / "another_release.xlsx"
    _write_lbnl_workbook(path, LBNL_ROWS)
    monkeypatch.setattr(sys, "argv", ["ingest_queue", "--file", str(path)])
    main()
    assert "counts to 31 December 2025" in capsys.readouterr().out


def test_a_live_queue_build_gives_no_note_about_the_workbook_date(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    fixture = pd.read_csv(FIXTURE_CSV, dtype=str, keep_default_na=False)
    monkeypatch.setattr("src.ingest_queue.read_gridstatus", lambda: fixture)
    monkeypatch.setattr(
        sys, "argv", ["ingest_queue", "--source", "gridstatus", "--file", str(tmp_path / "x.xlsx")]
    )
    main()
    assert "LBNL_DATA_END" not in capsys.readouterr().out


def test_lbnl_source_without_a_workbook_says_how_to_download_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    with pytest.raises(FileNotFoundError, match="make data"):
        load_source("lbnl", None)


def test_a_missing_named_workbook_is_reported_without_the_download_hint(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no workbook at") as raised:
        load_source("lbnl", tmp_path / "missing.xlsx")
    assert "make data" not in str(raised.value)


def test_building_the_panel_before_the_download_exits_with_a_plain_message(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(sys, "argv", ["ingest_queue"])
    with pytest.raises(SystemExit, match="could not build the panel: no workbook at .*make data"):
        main()


def test_gridstatus_source_uses_the_pjm_key_from_settings(monkeypatch) -> None:
    # gridstatus reads only the process environment, so the key in .env has to be passed on.
    seen = {}

    class StandInPJM:
        def __init__(self, api_key=None) -> None:
            seen["api_key"] = api_key

        def get_interconnection_queue(self) -> pd.DataFrame:
            return pd.DataFrame(columns=list(GRIDSTATUS_COLUMNS))

    monkeypatch.setattr(gridstatus, "PJM", StandInPJM)
    monkeypatch.setattr(settings, "pjm_api_key", "a-pjm-key")
    load_source("gridstatus", None)
    assert seen["api_key"] == "a-pjm-key"
