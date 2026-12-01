"""The two tools the agent calls, and the background findings its prompt carries.

query_queue runs read only SQL against the structured panel, reusing the select only
guard in ingest_queue so the agent cannot write through it. search_studies retrieves
passages from the embedded study reports and tags each with the project and file it came
from. The withdrawal findings sit here too, as general research the agent module folds
into its system prompt rather than a tool the agent has to call.
"""

import json

import duckdb
from langchain_core.documents import Document
from langchain_core.tools import tool

from src.config import MAX_QUERY_ROWS, settings
from src.ingest_pdfs import get_retriever
from src.ingest_queue import query_projects

DATA_END = f"{settings.lbnl_data_end.day} {settings.lbnl_data_end:%B %Y}"

QUERY_QUEUE_DESCRIPTION = f"""\
Run a read only SQL SELECT against the interconnection queue panel and get the matching rows back.

Use this for anything about which projects exist and their structured facts, capacity, fuel,
status, location, dates, queue age, and cost per kW. It cannot say why a cost is high or what
upgrades a project needs, that lives in the study reports, use search_studies for those.

There is one main table, projects, with these columns:
  queue_id (text, the project identifier, an exact opaque string, do not reformat it),
  project_name (text),
  iso (text),
  capacity_mw (double),
  fuel_type (text),
  status (text),
  request_date (date, when the project entered the queue),
  in_service_date (date, the proposed online date from the interconnection request, which can be
    revised during the interconnection process; it is not the date the project began operating),
  withdrawn_date (date, the withdrawal date the data records; it can be missing for a withdrawn
    project and present for one that isn't, so use status to tell whether a project withdrew),
  operational_date (date, the date the data records the project began operating; it can be
    missing for an operating project and present for one that isn't, so use status to tell
    whether a project is operating),
  county (text),
  state (text),
  poi (text, the point of interconnection),
  cost_per_kw (double, network upgrade cost per kW, null when no study was extracted),
  queue_age_days (integer, the days from request_date until the project withdrew or began
    operating, or for a project still in the queue, until the end of the data, which is
    {DATA_END} for Berkeley Lab's workbook and the download day for PJM's live queue; null when
    request_date or that end date is missing, or the end date comes before request_date),
  is_withdrawn (boolean).

status is one of active, withdrawn, operational, suspended, other.
fuel_type is one of solar, wind, storage, solar+storage, gas, hydro, coal, nuclear, oil, diesel,
other.

A second table, study_extracts, holds the figures behind cost_per_kw, keyed by queue_id, with
columns studied_mw, poi, commercial_probability, total_network_upgrade_cost_usd,
network_upgrade_share, and notes. total_network_upgrade_cost_usd is the dollar total behind
cost_per_kw. When a question is about a project's cost, select both cost_per_kw and, by joining
study_extracts on queue_id, total_network_upgrade_cost_usd. The study reports do not always state
that dollar total, so the panel is the reliable source for it.

Example, the ten most expensive withdrawn solar projects:
  SELECT queue_id, capacity_mw, cost_per_kw FROM projects
  WHERE fuel_type = 'solar' AND is_withdrawn
  ORDER BY cost_per_kw DESC NULLS LAST LIMIT 10

Only a single SELECT is allowed, which may start with a WITH clause. The result is capped at a
fixed number of rows, so aggregate or add a LIMIT when a query could match many projects."""

SEARCH_STUDIES_DESCRIPTION = """\
Search the narrative PJM interconnection study reports and get back the passages most relevant to a query.

This is where the reasons behind the numbers live, network upgrade descriptions, the facilities that
overload, dollar cost estimates in context, lead times, and cost allocation language. Use it whenever
the question is why a cost is high, what upgrades a project needs, or how those costs are shared,
anything the structured panel cannot explain on its own.

Pass a plain language query, not SQL. To search only one project's report, also pass its queue_id
exactly as query_queue returns it. Leave queue_id out to search every report. Each passage comes back
tagged with the queue_id and source file it was drawn from, so cite those when you use it."""

GROUNDING_FINDINGS = """\
General research findings on interconnection withdrawal. Treat these as background knowledge for
interpreting evidence, not as facts about any specific project in the panel.

- Across the United States, roughly 13 percent of the generation and storage capacity in
  megawatts that requested interconnection between 2000 and 2020 was operating by the end of 2025,
  and about 75 percent had withdrawn. These are national shares of capacity across all fuel types,
  not PJM figures and not counts of projects (Berkeley Lab, Queued Up 2026).
- In PJM, projects that withdrew from the queue had the highest estimated interconnection costs.
  For projects whose latest study came out in 2020 to 2022, network upgrades beyond the point of
  interconnection, the part of the cost closest to cost_per_kw, averaged 563 dollars per kW for
  withdrawn projects, 227 for projects still being studied and 71 for projects that completed
  their studies, in 2022 dollars. For withdrawn projects that was 94 percent of their average
  total interconnection cost. Berkeley Lab judges their high costs likely a key driver of those
  withdrawals (Berkeley Lab, Interconnection Cost Analysis in the PJM Territory, 2023).
- A few very expensive projects pull those averages up. Half the withdrawn projects in those years
  had a total interconnection cost below 244 dollars per kW, against 85 for projects still being
  studied and 30 for projects that completed their studies (Berkeley Lab, the same PJM analysis).
- When a project withdraws, projects studied with it or behind it in the queue may need new
  studies, which can delay them and raise their costs, and the cost of network upgrades it shared
  with them can shift onto them. FERC finds that this can lead to further, cascading withdrawals
  (FERC Order No. 2023, paragraphs 47, 49, 793, 798 and 799)."""


def _format_rows(rows: list[dict]) -> str:
    """Render query rows as one JSON object per line, capped so a wide result cannot flood context."""
    if not rows:
        return "no rows matched the query."
    shown = rows[:MAX_QUERY_ROWS]
    lines = [json.dumps(row, default=str) for row in shown]
    if len(rows) > MAX_QUERY_ROWS:
        lines.append(
            f"showing the first {MAX_QUERY_ROWS} rows of more than {MAX_QUERY_ROWS}, "
            "refine with aggregation or a LIMIT."
        )
    return "\n".join(lines)


def _format_passages(passages: list[Document]) -> str:
    """Render retrieved passages with the queue id and source file so the agent can cite them."""
    if not passages:
        return "no study passages matched the query."
    blocks = []
    for passage in passages:
        queue_id = passage.metadata.get("queue_id", "unknown")
        source = passage.metadata.get("source", "unknown")
        blocks.append(f"[queue_id {queue_id}, source {source}]\n{passage.page_content}")
    return "\n\n".join(blocks)


@tool(description=QUERY_QUEUE_DESCRIPTION)
def query_queue(sql: str) -> str:
    """Return rows for a read only SELECT against the panel, capped and formatted as text."""
    try:
        # one row past the cap is enough to know the query returned more.
        rows = query_projects(sql, max_rows=MAX_QUERY_ROWS + 1)
    except (ValueError, FileNotFoundError, duckdb.Error) as error:
        # hand the failure back as text, so the model can correct its SQL or report a missing panel.
        return f"query failed, {error}"
    return _format_rows(rows)


@tool(description=SEARCH_STUDIES_DESCRIPTION)
def search_studies(query: str, queue_id: str | None = None) -> str:
    """Return the study passages most relevant to a query, each tagged with its project and file."""
    queue_id = queue_id.strip() if queue_id else None
    passages = get_retriever(k=settings.search_k, queue_id=queue_id).invoke(query)
    if not passages and queue_id:
        return (
            f"no study passages for queue_id {queue_id}. check it against query_queue, or leave "
            "queue_id out to search every report. its report may not have been embedded."
        )
    return _format_passages(passages)
