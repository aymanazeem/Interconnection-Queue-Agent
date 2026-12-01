"""Build the structured queue panel in DuckDB.

Reads interconnection queue data from one of three sources and writes a single
projects table to the configured DuckDB path, one row per project. The default
source is the LBNL Queued Up workbook because it needs no API key and pins a
reproducible snapshot. The gridstatus source pulls the live PJM queue instead,
and needs a free PJM Data Miner key in PJM_API_KEY. The fixture source reads the
committed sample so the tests run with no network.

The panel is the only thing the agent's structured tool needs from this stage.
That tool imports query_projects from here, which is why the query path is read
only, cannot reach local files, refuses anything that is not a single select, and
stops a query that runs too long.
"""

import argparse
import re
import threading
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from src.config import QUERY_TIMEOUT_SECONDS, settings
from src.fetch_queue import workbook_is_verified

# the LBNL data sits on this sheet. the sheet opens with a banner row, so the real
# column header is the second row.
LBNL_SHEET = "03. Complete Queue Data"
LBNL_HEADER_ROW = 1

# the canonical raw layout every reader returns, so one normalizer serves all sources.
SOURCE_COLUMNS = [
    "queue_id",
    "project_name",
    "capacity_mw",
    "fuel_type",
    "status",
    "request_date",
    "in_service_date",
    "withdrawn_date",
    "operational_date",
    "county",
    "state",
    "poi",
]

LBNL_COLUMNS = {
    "q_id": "queue_id",
    "project_name": "project_name",
    "mw_1": "capacity_mw",
    "type_clean": "fuel_type",
    "q_status": "status",
    "q_date": "request_date",
    "prop_date": "in_service_date",
    "wd_date": "withdrawn_date",
    "on_date": "operational_date",
    "county": "county",
    "state": "state",
    "poi_name": "poi",
}

GRIDSTATUS_COLUMNS = {
    "Queue ID": "queue_id",
    "Project Name": "project_name",
    "Capacity (MW)": "capacity_mw",
    "Generation Type": "fuel_type",
    "Status": "status",
    "Queue Date": "request_date",
    "Proposed Completion Date": "in_service_date",
    "Withdrawn Date": "withdrawn_date",
    "Actual Completion Date": "operational_date",
    "County": "county",
    "State": "state",
    "Interconnection Location": "poi",
}

# raw status spellings mapped to the five allowed values. anything absent becomes other,
# so unusual states are kept rather than dropped.
STATUS_MAP = {
    "active": "active",
    "withdrawn": "withdrawn",
    "operational": "operational",
    "suspended": "suspended",
    "in service": "operational",
}

# raw fuel spellings mapped to the controlled list. anything absent becomes other.
FUEL_MAP = {
    "solar": "solar",
    "photovoltaic": "solar",
    "pv": "solar",
    "wind": "wind",
    "offshore wind": "wind",
    "battery": "storage",
    "bess": "storage",
    "solar+battery": "solar+storage",
    "gas": "gas",
    "natural gas": "gas",
    "hydro": "hydro",
    "coal": "coal",
    "nuclear": "nuclear",
    "oil": "oil",
    "diesel": "diesel",
}

CREATE_PROJECTS_TABLE = """
    CREATE TABLE projects (
        queue_id TEXT PRIMARY KEY,
        project_name TEXT,
        iso TEXT NOT NULL,
        capacity_mw DOUBLE,
        fuel_type TEXT NOT NULL,
        status TEXT NOT NULL,
        request_date DATE,
        in_service_date DATE,
        withdrawn_date DATE,
        operational_date DATE,
        county TEXT,
        state TEXT,
        poi TEXT,
        cost_per_kw DOUBLE,
        queue_age_days INTEGER,
        is_withdrawn BOOLEAN NOT NULL
    )
"""

# the full extracted record for each study, joinable to projects on queue_id. it is created with
# the panel, so queries that join it work before the first extraction, and it survives a rebuild.
CREATE_STUDY_EXTRACTS_TABLE = """
    CREATE TABLE IF NOT EXISTS study_extracts (
        queue_id TEXT PRIMARY KEY,
        studied_mw DOUBLE,
        poi TEXT,
        commercial_probability DOUBLE,
        total_network_upgrade_cost_usd DOUBLE,
        network_upgrade_share DOUBLE,
        notes TEXT
    )
"""

# a rebuilt panel takes its costs back from the stored extracts, since extract skips projects it
# has already done. it must give the same ratio as compute_cost_per_kw in src/extract.py: the
# network upgrade total over the studied megawatts, or over the panel capacity if the study has none.
RESTORE_COST_PER_KW = """
    UPDATE projects
    SET cost_per_kw = study_extracts.total_network_upgrade_cost_usd
        / (nullif(coalesce(nullif(study_extracts.studied_mw, 0), projects.capacity_mw), 0) * 1000)
    FROM study_extracts
    WHERE projects.queue_id = study_extracts.queue_id
"""

# cost_per_kw is filled later by the extraction stage, so it loads as null here.
# queue_age_days and is_withdrawn are derived from the normalized fields at load. a project's time
# in the queue ends when it withdrew or began operating, and for one still in the queue, on the
# date the data runs to. a status the panel doesn't recognise ends on whichever of the two dates
# the project has, or else on the data end. the age is null when the request date or the end is
# missing, or the end comes before the request date.
INSERT_PROJECTS = """
    INSERT INTO projects
    SELECT
        queue_id,
        project_name,
        ? AS iso,
        capacity_mw,
        fuel_type,
        status,
        request_date,
        in_service_date,
        withdrawn_date,
        operational_date,
        county,
        state,
        poi,
        CAST(NULL AS DOUBLE) AS cost_per_kw,
        CASE
            WHEN queue_end >= request_date THEN date_diff('day', request_date, queue_end)
        END AS queue_age_days,
        status = 'withdrawn' AS is_withdrawn
    FROM (
        SELECT
            *,
            CASE status
                WHEN 'withdrawn' THEN withdrawn_date
                WHEN 'operational' THEN operational_date
                WHEN 'other' THEN coalesce(withdrawn_date, operational_date, data_end)
                ELSE data_end
            END AS queue_end
        FROM incoming, (SELECT CAST(? AS DATE) AS data_end)
    )
"""


def clean_text(value: object) -> str | None:
    """Return a trimmed string, or None for blanks and missing values."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def parse_capacity(value: object) -> float | None:
    """Read capacity as MW, stripping commas and units. Returns None when it will not parse."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def parse_date(value: object) -> date | None:
    """Parse a date, returning None rather than raising when the value will not parse."""
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else parsed.date()


def normalize_status(value: object) -> str:
    """Map a raw status onto one of the five allowed values, defaulting to other."""
    text = clean_text(value)
    if text is None:
        return "other"
    return STATUS_MAP.get(text.lower(), "other")


def normalize_fuel(value: object) -> str:
    """Map a raw fuel or resource type onto the controlled list, defaulting to other."""
    text = clean_text(value)
    if text is None:
        return "other"
    return FUEL_MAP.get(text.lower(), "other")


def normalize_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the field level normalization to a raw source frame in the canonical layout."""
    frame = pd.DataFrame()
    frame["queue_id"] = raw["queue_id"].map(clean_text)
    frame["project_name"] = raw["project_name"].map(clean_text)
    frame["capacity_mw"] = raw["capacity_mw"].map(parse_capacity).astype("float64")
    frame["fuel_type"] = raw["fuel_type"].map(normalize_fuel)
    frame["status"] = raw["status"].map(normalize_status)
    frame["request_date"] = raw["request_date"].map(parse_date)
    frame["in_service_date"] = raw["in_service_date"].map(parse_date)
    frame["withdrawn_date"] = raw["withdrawn_date"].map(parse_date)
    frame["operational_date"] = raw["operational_date"].map(parse_date)
    frame["county"] = raw["county"].map(clean_text)
    frame["state"] = raw["state"].map(clean_text)
    frame["poi"] = raw["poi"].map(clean_text)
    return frame


def read_fixture() -> pd.DataFrame:
    """Read the committed sample as raw strings so the normalizer does all the work."""
    return pd.read_csv(settings.sample_queue_csv, dtype=str, keep_default_na=False)[
        SOURCE_COLUMNS
    ]


def read_lbnl(path: Path) -> pd.DataFrame:
    """Read the LBNL Queued Up workbook and return the in scope ISO rows in canonical layout."""
    raw = pd.read_excel(
        path,
        sheet_name=LBNL_SHEET,
        header=LBNL_HEADER_ROW,
        engine="openpyxl",
    )
    in_scope = raw[raw["region"] == settings.iso]
    return in_scope.rename(columns=LBNL_COLUMNS)[SOURCE_COLUMNS]


def read_gridstatus() -> pd.DataFrame:
    """Pull the live PJM queue through gridstatus in the canonical layout."""
    # imported here, only this source needs it and it pulls a heavy dependency tree.
    import gridstatus

    # gridstatus falls back to the PJM_API_KEY environment variable when no key is passed.
    queue = gridstatus.PJM(api_key=settings.pjm_api_key or None).get_interconnection_queue()
    return queue.rename(columns=GRIDSTATUS_COLUMNS)[SOURCE_COLUMNS]


def load_source(source: str, file: Path | None) -> pd.DataFrame:
    """Read the requested source into the canonical raw layout."""
    if source == "fixture":
        return read_fixture()
    if source == "gridstatus":
        return read_gridstatus()
    if source == "lbnl":
        if file is not None:
            if not file.exists():
                raise FileNotFoundError(f"no workbook at {file}")
            return read_lbnl(file)
        path = settings.lbnl_workbook_path
        if not path.exists():
            raise FileNotFoundError(f"no workbook at {path}, download it with make data")
        # the default build only reads the pinned release, any other workbook is passed with --file.
        if not workbook_is_verified(path):
            raise ValueError(
                f"the workbook at {path} is not the pinned release, download it again with make data"
            )
        return read_lbnl(path)
    raise ValueError(f"unknown source {source!r}")


def build_projects_table(frame: pd.DataFrame, db_path: Path, data_end: date | None = None) -> None:
    """Write the normalized frame to a fresh projects table, keeping any costs already extracted.

    data_end is the date the source's data runs to, where queue age stops for projects still in the
    queue. It defaults to the pinned workbook's.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(db_path))
    try:
        connection.register("incoming", frame)
        connection.execute("DROP TABLE IF EXISTS projects")
        connection.execute(CREATE_PROJECTS_TABLE)
        connection.execute(INSERT_PROJECTS, [settings.iso, data_end or settings.lbnl_data_end])
        connection.execute(CREATE_STUDY_EXTRACTS_TABLE)
        connection.execute(RESTORE_COST_PER_KW)
    finally:
        connection.close()


def build_panel(source: str, file: Path | None) -> None:
    """Read the source, normalize it, and write the panel to the configured path."""
    raw = load_source(source, file)
    # the live queue is current to the day it is pulled.
    data_end = date.today() if source == "gridstatus" else settings.lbnl_data_end
    build_projects_table(normalize_frame(raw), settings.queue_db_path, data_end)


def _reject_if_not_select(sql: str) -> None:
    """Read only guard, the agent passes SQL so we reject anything that is not a single select.

    A WITH clause may come first. The connection is read only too, so a WITH that tried to write
    would still fail.
    """
    statement = sql.strip().rstrip(";").strip()
    if ";" in statement:
        raise ValueError("only a single statement is allowed, remove the extra semicolon")
    if not re.match(r"(select|with)\b", statement, re.IGNORECASE):
        raise ValueError("only select statements are allowed, optionally starting with a WITH clause")


def query_projects(sql: str, max_rows: int | None = None) -> list[dict]:
    """Run a read only SQL query against the projects table and return rows as dicts.

    With max_rows, it stops reading after that many rows, so a query that would return millions
    of rows never loads them all.
    """
    _reject_if_not_select(sql)
    if not settings.queue_db_path.exists():
        raise FileNotFoundError(
            f"no panel at {settings.queue_db_path}, build it first with make panel"
        )
    # the agent writes this SQL, and a passage in a study PDF could steer it. with external access
    # off, DuckDB's file functions such as read_text cannot reach .env or any other local file.
    connection = duckdb.connect(
        str(settings.queue_db_path), read_only=True, config={"enable_external_access": False}
    )
    # an interrupt that lands while rows are being read surfaces as another DuckDB error, so the
    # timer records that it fired.
    stopped = threading.Event()

    def stop() -> None:
        stopped.set()
        connection.interrupt()

    timer = threading.Timer(QUERY_TIMEOUT_SECONDS, stop)
    timer.start()
    try:
        cursor = connection.execute(sql)
        columns = [column[0] for column in cursor.description]
        # each row becomes a dict, so a repeated column name would silently drop a column.
        repeated = sorted({column for column in columns if columns.count(column) > 1})
        if repeated:
            raise ValueError(
                f"the query returns more than one column named {', '.join(repeated)}, "
                "give each its own name with AS"
            )
        rows = cursor.fetchall() if max_rows is None else cursor.fetchmany(max_rows)
        return [dict(zip(columns, row)) for row in rows]
    except duckdb.Error as error:
        if not stopped.is_set():
            raise
        raise ValueError(
            f"the query ran for more than {QUERY_TIMEOUT_SECONDS:g} seconds and was stopped, "
            "simplify it, for example by removing a join"
        ) from error
    finally:
        timer.cancel()
        # a timer already firing must finish its interrupt before the connection closes.
        timer.join()
        connection.close()


def format_summary() -> str:
    """Return a plain summary of the built panel, total rows and counts by status and fuel."""
    total = query_projects("SELECT count(*) AS n FROM projects")[0]["n"]
    status_rows = query_projects(
        "SELECT status, count(*) AS n FROM projects GROUP BY status ORDER BY n DESC, status"
    )
    fuel_rows = query_projects(
        "SELECT fuel_type, count(*) AS n FROM projects GROUP BY fuel_type ORDER BY n DESC, fuel_type"
    )
    lines = [f"projects: {total}", "", "by status:"]
    lines += [f"  {row['status']}: {row['n']}" for row in status_rows]
    lines += ["", "by fuel type:"]
    lines += [f"  {row['fuel_type']}: {row['n']}" for row in fuel_rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the interconnection queue panel in DuckDB."
    )
    parser.add_argument(
        "--source",
        choices=["lbnl", "gridstatus", "fixture"],
        default="lbnl",
        help="where to read the queue from, defaults to the LBNL workbook",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help=(
            "path to an LBNL workbook, defaults to the pinned download in data/raw/queue. for "
            "another release, also set LBNL_DATA_END to the date its data runs to"
        ),
    )
    args = parser.parse_args()
    try:
        build_panel(args.source, args.file)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"could not build the panel: {error}") from error
    print(format_summary())
    if args.file is not None and args.source == "lbnl":
        data_end = settings.lbnl_data_end
        print(
            f"\nqueue age for projects still in the queue counts to {data_end.day} "
            f"{data_end:%B %Y}. if this workbook's data runs to another date, set LBNL_DATA_END "
            "to it, for example LBNL_DATA_END=2026-12-31, and build again."
        )


if __name__ == "__main__":
    main()
