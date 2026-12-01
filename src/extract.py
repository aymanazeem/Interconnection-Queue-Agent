"""Extract cost fields from PJM study excerpts and write them back into the queue panel.

Each project sends only its top retrieved chunks to the chat model, never the whole
PDF, which is what keeps a small model both cheap and focused on the passages that
actually mention cost. The full extracted record lands in the study_extracts table,
and cost_per_kw is copied onto the matching row of the projects table, since that is
the field the structured query tool already expects to find populated.
"""

import argparse
import json
from pathlib import Path

import duckdb
import httpx
import pandas as pd
import tiktoken
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

from src.config import (
    REASONING_EFFORT,
    SERVICE_TIER,
    TEMPERATURE,
    require_key_for_paid_run,
    require_price,
    settings,
    token_cost,
    usage_cost,
)
from src.fetch_queue import REQUEST_TIMEOUT_SECONDS, fetch_lbnl_costs
from src.ingest_pdfs import existing_queue_ids, open_store
from src.ingest_queue import CREATE_STUDY_EXTRACTS_TABLE, query_projects

# a fixed vocabulary query, not a per project question, so retrieval stays cheap and consistent.
RETRIEVAL_QUERY = "network upgrade cost estimate point of interconnection"

# studied capacity and the commercial probability assumption tend to sit in a different
# section of the study than the cost language above, so they need their own query.
CAPACITY_RETRIEVAL_QUERY = "studied injection capacity megawatts commercial probability assumption"

# extra chunks pulled by the capacity query, added on top of the cost query's own k.
CAPACITY_SUPPLEMENT_CHUNKS = 2

# the same vocabulary, used to rank dry run previews without spending on a query embedding.
PREVIEW_KEYWORDS = ("cost", "upgrade", "network", "interconnection", "mw", "capacity", "probability")

EXTRACTION_PROMPT_TEMPLATE = """You are reading excerpts from the PJM interconnection study \
report for queue id {queue_id}.

Extract the fields defined by the response schema using only figures and statements found \
in the excerpts below. Leave a field blank if the excerpts do not state it. Do not estimate \
or infer a number that is not written in the text. Copy every dollar and megawatt figure \
exactly as written, digit for digit.

Read the cost summary carefully. From it copy three figures when they are present. Copy the total \
costs line into total_interconnection_cost_usd. Copy the physical interconnection cost or the \
attachment facilities cost into physical_interconnection_cost_usd. If the summary states a single \
network upgrade total on its own line, copy that into total_network_upgrade_cost_usd, otherwise \
leave that field blank. Copy each figure exactly as written and do not add or subtract them.

{context}"""

# a small structured record, used only to size the dry run cost estimate.
ESTIMATED_OUTPUT_TOKENS = 120

# used only if the configured extract model is not in tiktoken's built in table, as gpt-6-luna is
# not in tiktoken 0.14. it is the encoding tiktoken gives the gpt-4o, gpt-4.1, gpt-5 and o series.
FALLBACK_ENCODING = "o200k_base"

# berkeley lab's pjm cost data has one row per project on this sheet. its network cost counts
# every cost but the attachment facilities, in 2022 dollars per kW of nameplate capacity.
LBNL_COSTS_SHEET = "data"
LBNL_COSTS_COLUMNS = {
    "Project #": "queue_id",
    "Study Type": "study_type",
    "Study Date": "study_date",
    "Nameplate MW": "nameplate_mw",
    "$2022 Network Cost/kW": "network_cost_per_kw",
}

# each extracted cost beside the megawatts it was divided by, by the rule in compute_cost_per_kw.
VALIDATION_SQL = """
    SELECT projects.queue_id, projects.cost_per_kw,
        coalesce(nullif(study_extracts.studied_mw, 0), projects.capacity_mw) AS divided_by_mw
    FROM projects LEFT JOIN study_extracts USING (queue_id)
    WHERE projects.cost_per_kw IS NOT NULL
    ORDER BY projects.queue_id
"""


class StudyExtract(BaseModel):
    """A cost record read from a PJM study, every field optional since no study states them all."""

    queue_id: str | None = Field(default=None, description="the project queue id.")
    studied_mw: float | None = Field(
        default=None, description="the injection studied, in megawatts."
    )
    poi: str | None = Field(
        default=None, description="the point of interconnection named in the study."
    )
    commercial_probability: float | None = Field(
        default=None,
        description=(
            "the commercial probability assumption stated in the study, as a fraction between "
            "0 and 1. convert a percentage if that is how the study states it, for example 55 "
            "percent becomes 0.55."
        ),
    )
    total_network_upgrade_cost_usd: float | None = Field(
        default=None,
        description=(
            "a single stated total for the required network upgrades, for example a total system "
            "network upgrade costs line. leave blank when the cost summary has no such single line."
        ),
    )
    total_interconnection_cost_usd: float | None = Field(
        default=None,
        description="the total costs line from the cost summary, every interconnection cost combined.",
    )
    physical_interconnection_cost_usd: float | None = Field(
        default=None,
        description=(
            "the physical interconnection or attachment facilities cost, the customer's own direct "
            "connection facilities. this is not a network upgrade."
        ),
    )
    network_upgrade_share: float | None = Field(
        default=None,
        description="network upgrades as a share of total interconnection cost, if stated.",
    )
    notes: str | None = Field(
        default=None, description="a one sentence summary of the main cost driver."
    )


# every extraction request carries this description of the reply's fields, and openai counts it
# as prompt tokens, so the dry run's estimate adds it to each project's prompt.
REPLY_SCHEMA = json.dumps(StudyExtract.model_json_schema())


def network_upgrade_total(extract: StudyExtract) -> float | None:
    """The network upgrade cost, a single stated total when the study gives one, else derived.

    Some PJM cost summaries print one network upgrade total, others itemize the upgrade across a
    direct connection line and cascade allocation lines with no network total row. In a PJM cost
    summary the total costs are the physical interconnection cost plus the network upgrades, so the
    upgrade is recovered as total minus physical. Doing the subtraction in code avoids trusting the
    model to add or subtract large numbers, which it does unreliably.
    """
    if extract.total_network_upgrade_cost_usd is not None:
        return extract.total_network_upgrade_cost_usd
    if (
        extract.total_interconnection_cost_usd is not None
        and extract.physical_interconnection_cost_usd is not None
    ):
        return extract.total_interconnection_cost_usd - extract.physical_interconnection_cost_usd
    return None


def compute_cost_per_kw(extract: StudyExtract, capacity_mw: float | None = None) -> float | None:
    """Divide network upgrade cost by capacity in kw, or None when a value is missing or zero.

    Prefers the megawatts the study states. Falls back to the panel capacity when the study
    omits it, so a captured cost is not thrown away for lack of a denominator.
    """
    cost = network_upgrade_total(extract)
    megawatts = extract.studied_mw or capacity_mw
    if cost is None or megawatts is None or megawatts == 0:
        return None
    return cost / (megawatts * 1000)


def build_prompt(queue_id: str, chunks: list[Document]) -> str:
    """Build the extraction prompt for one project from its retrieved chunks."""
    context = "\n\n---\n\n".join(chunk.page_content for chunk in chunks)
    return EXTRACTION_PROMPT_TEMPLATE.format(queue_id=queue_id, context=context)


def _cost_vocabulary_hits(text: str) -> int:
    """Count cost vocabulary words in a chunk, used only to rank dry run previews."""
    lowered = text.lower()
    return sum(lowered.count(word) for word in PREVIEW_KEYWORDS)


def preview_chunks(store: Chroma, queue_id: str, k: int) -> list[Document]:
    """Return up to k stored chunks for a project with no query embedding, for dry run previews.

    Real retrieval ranks by similarity to a query, which needs a paid embedding call. This
    ranks by a plain text match against the same cost vocabulary instead, so the preview
    tends to show an actual cost passage rather than a title page or table of contents.
    """
    records = store.get(where={"queue_id": queue_id}, include=["documents", "metadatas"])
    documents = [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(records["documents"], records["metadatas"])
    ]
    documents.sort(key=lambda document: _cost_vocabulary_hits(document.page_content), reverse=True)
    return documents[:k]


def retrieve_chunks_by_vector(
    store: Chroma, query_vector: list[float], queue_id: str, k: int
) -> list[Document]:
    """Return the top k chunks for a project ranked against a precomputed query embedding."""
    return store.similarity_search_by_vector(query_vector, k=k, filter={"queue_id": queue_id})


def retrieve_chunks(
    store: Chroma, cost_vector: list[float], capacity_vector: list[float], queue_id: str, k: int
) -> list[Document]:
    """Return the top k cost chunks for a project, plus a few capacity chunks the cost query misses."""
    primary = retrieve_chunks_by_vector(store, cost_vector, queue_id, k)
    seen = {chunk.page_content for chunk in primary}
    supplement = retrieve_chunks_by_vector(
        store, capacity_vector, queue_id, CAPACITY_SUPPLEMENT_CHUNKS
    )
    extra = [chunk for chunk in supplement if chunk.page_content not in seen]
    return primary + extra


def extract_for_project(
    chain: Runnable, queue_id: str, prompt: str
) -> tuple[StudyExtract | None, UsageMetadata | None]:
    """Run the structured output chain and return the record with the usage the call reported.

    The chain is built with include_raw, so the reply's usage metadata gives the real token
    counts. The record is None, and the reason is printed, when the reply holds no record that
    fits the schema, for example a refusal. The known queue id wins over whatever the model guesses.
    """
    result = chain.invoke(prompt)
    usage = result["raw"].usage_metadata
    if result["parsed"] is None:
        reason = str(result["parsing_error"] or "the reply held no record").partition("\n")[0]
        print(f"{queue_id}: no structured reply, skipped, {reason}")
        return None, usage
    extract = result["parsed"].model_copy(update={"queue_id": queue_id})
    return extract, usage


def already_extracted_queue_ids() -> set[str]:
    """Return queue ids that already have a stored extraction record, empty before the first run."""
    tables = query_projects(
        "SELECT table_name FROM information_schema.tables WHERE table_name = 'study_extracts'"
    )
    if not tables:
        return set()
    rows = query_projects("SELECT queue_id FROM study_extracts")
    return {row["queue_id"] for row in rows}


def write_extract(extract: StudyExtract) -> float | None:
    """Store the full extraction record and update the panel's cost_per_kw for this project.

    query_projects only allows select statements, so this is the one place that opens its
    own connection, since populating cost_per_kw is the reason this stage exists.
    """
    if extract.queue_id is None:
        raise ValueError("cannot write an extract with no queue_id")
    connection = duckdb.connect(str(settings.queue_db_path))
    try:
        connection.execute(CREATE_STUDY_EXTRACTS_TABLE)
        # studies often omit the studied mw, so fall back to the panel capacity for the ratio.
        panel_row = connection.execute(
            "SELECT capacity_mw FROM projects WHERE queue_id = ?", [extract.queue_id]
        ).fetchone()
        cost_per_kw = compute_cost_per_kw(extract, panel_row[0] if panel_row else None)
        # store the consolidated network upgrade figure, so the stored total matches cost_per_kw
        # when the study itemized the upgrade rather than giving one total.
        network_total = network_upgrade_total(extract)
        connection.execute("DELETE FROM study_extracts WHERE queue_id = ?", [extract.queue_id])
        connection.execute(
            "INSERT INTO study_extracts VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                extract.queue_id,
                extract.studied_mw,
                extract.poi,
                extract.commercial_probability,
                network_total,
                extract.network_upgrade_share,
                extract.notes,
            ],
        )
        connection.execute(
            "UPDATE projects SET cost_per_kw = ? WHERE queue_id = ?",
            [cost_per_kw, extract.queue_id],
        )
    finally:
        connection.close()
    return cost_per_kw


def _extract_encoding() -> tiktoken.Encoding:
    """Return the tiktoken encoding for the configured extraction model."""
    try:
        return tiktoken.encoding_for_model(settings.extract_model)
    except KeyError:
        return tiktoken.get_encoding(FALLBACK_ENCODING)


def _estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """Estimate the dollar cost of these token counts at the extract model's list price.

    Each project's prompt is new, so OpenAI may write all of it to its prompt cache, which costs
    more than plain input. Every input token is priced at that cache write rate.
    """
    return token_cost(
        settings.extract_model, input_tokens, output_tokens, cache_write_tokens=input_tokens
    )


def extract_all(limit: int | None = None, rebuild: bool = False) -> dict[str, float]:
    """Extract cost fields for projects already in the vector store, up to the configured cap.

    rebuild reprocesses projects that already have a stored extract, instead of skipping them.
    """
    cap = settings.max_pdfs if limit is None else limit
    store = open_store(embeddings=None)
    candidates = existing_queue_ids(store)
    if not rebuild:
        candidates -= already_extracted_queue_ids()
    pending = sorted(candidates)[:cap]

    if not pending:
        print("no new projects to extract")
        return {"projects": 0, "input_tokens": 0, "cost": 0.0}

    if settings.dry_run:
        return _preview_extraction(store, pending)
    return _run_extraction(store, pending)


def _preview_extraction(store: Chroma, pending: list[str]) -> dict[str, float]:
    """Print the prompt for one sample project and a cost estimate for the full run, no api call."""
    sample_id = pending[0]
    chunks = preview_chunks(store, sample_id, settings.retrieval_k + CAPACITY_SUPPLEMENT_CHUNKS)
    prompt = build_prompt(sample_id, chunks)
    encoding = _extract_encoding()
    tokens_per_project = len(encoding.encode(prompt)) + len(encoding.encode(REPLY_SCHEMA))
    input_tokens = tokens_per_project * len(pending)
    output_tokens = ESTIMATED_OUTPUT_TOKENS * len(pending)
    cost = _estimate_cost(input_tokens, output_tokens)

    print(f"dry run, sample project {sample_id}")
    print(prompt)
    print(
        f"{len(pending)} projects pending, estimated input tokens {input_tokens}, "
        f"estimated cost ${cost:.4f}"
    )
    return {"projects": len(pending), "input_tokens": input_tokens, "cost": cost}


def _run_extraction(store: Chroma, pending: list[str]) -> dict[str, float]:
    """Extract and write back cost fields for every pending project, then report measured usage."""
    require_price(settings.extract_model)
    chat = ChatOpenAI(
        model=settings.extract_model,
        api_key=settings.openai_api_key,
        temperature=TEMPERATURE,
        reasoning_effort=REASONING_EFFORT,
        service_tier=SERVICE_TIER,
    )
    chain = chat.with_structured_output(StudyExtract, include_raw=True)
    embeddings = OpenAIEmbeddings(model=settings.embed_model, api_key=settings.openai_api_key)
    # both queries are fixed, so embed each once and reuse them for every project.
    cost_vector = embeddings.embed_query(RETRIEVAL_QUERY)
    capacity_vector = embeddings.embed_query(CAPACITY_RETRIEVAL_QUERY)

    extracted = 0
    usage = add_usage(None, None)
    for queue_id in pending:
        chunks = retrieve_chunks(store, cost_vector, capacity_vector, queue_id, settings.retrieval_k)
        prompt = build_prompt(queue_id, chunks)
        extract, call_usage = extract_for_project(chain, queue_id, prompt)
        usage = add_usage(usage, call_usage)
        if extract is None:
            # nothing is stored, so the project stays pending for the next run.
            continue
        cost_per_kw = write_extract(extract)
        extracted += 1
        print(f"{queue_id}: extracted, cost_per_kw {cost_per_kw}")

    cost = usage_cost(settings.extract_model, usage)
    cached = usage.get("input_token_details") or {}
    print(
        f"extracted {extracted} of {len(pending)} projects, measured input tokens "
        f"{usage['input_tokens']} ({cached.get('cache_creation') or 0} written to and "
        f"{cached.get('cache_read') or 0} read from the prompt cache), "
        f"output tokens {usage['output_tokens']}, cost ${cost:.4f}"
    )
    return {"projects": extracted, "input_tokens": usage["input_tokens"], "cost": cost}


def load_lbnl_costs(path: Path) -> dict[str, tuple[float, float, str]]:
    """Map queue id to Berkeley Lab's network cost per kW, the nameplate MW it divides by, and the
    study it read the cost from, such as "System Impact, August 2021"."""
    raw = pd.read_excel(
        path, sheet_name=LBNL_COSTS_SHEET, usecols=list(LBNL_COSTS_COLUMNS), engine="openpyxl"
    )
    costs = raw.rename(columns=LBNL_COSTS_COLUMNS).dropna(subset=["network_cost_per_kw"])
    return {
        str(row.queue_id).strip(): (
            row.network_cost_per_kw,
            row.nameplate_mw,
            f"{row.study_type}, {row.study_date:%B %Y}",
        )
        for row in costs.itertuples()
    }


def run_validation() -> None:
    """Print each extracted cost per kW beside Berkeley Lab's, for the projects it read by hand.

    Downloads Berkeley Lab's PJM cost data the first time, and makes no call to OpenAI.
    """
    extracted = query_projects(VALIDATION_SQL)
    if not extracted:
        print("no project has an extracted cost yet, so there is nothing to compare")
        return
    headers = {"User-Agent": settings.pdf_user_agent}
    try:
        with httpx.Client(
            headers=headers, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True
        ) as client:
            path = fetch_lbnl_costs(client)
    except (httpx.HTTPError, ValueError) as error:
        print(f"could not get Berkeley Lab's PJM cost data: {error}")
        return
    reference = load_lbnl_costs(path)
    rows = [(row, reference[row["queue_id"]]) for row in extracted if row["queue_id"] in reference]
    print(
        f"Projects with an extracted cost: {len(extracted)}. "
        f"In Berkeley Lab's PJM cost data: {len(rows)}."
    )
    if not rows:
        return
    print(
        "Costs are in dollars per kW. The difference is the extracted cost minus Berkeley Lab's, "
        "and MW used is the megawatts the extracted cost was divided by."
    )
    print(
        f"{'queue_id':<12}{'extracted':>11}{'Berkeley Lab':>14}{'difference':>12}"
        f"{'MW used':>10}{'Berkeley Lab MW':>17}  Berkeley Lab's study"
    )
    for row, (lbnl_cost, nameplate_mw, study) in rows:
        print(
            f"{row['queue_id']:<12}{row['cost_per_kw']:>11.2f}{lbnl_cost:>14.2f}"
            f"{row['cost_per_kw'] - lbnl_cost:>12.2f}{row['divided_by_mw']:>10.1f}"
            f"{nameplate_mw:>17.1f}  {study}"
        )
    print(
        "Berkeley Lab counts every cost except attachment facilities, divides by nameplate capacity "
        "and gives 2022 dollars. The extracted cost is the study's network upgrades, probably in "
        "the dollars of the study's year, as Berkeley Lab assumes, divided by the MW used. So the "
        "two can differ even when both are read correctly, and more so if Berkeley Lab read a "
        "different study from the report in data/raw/pdfs."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract cost fields from PJM study PDFs already in the vector store."
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="set each extracted cost per kW beside the one Berkeley Lab read by hand",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="reprocess projects that already have a stored extract"
    )
    args = parser.parse_args()
    if args.validate:
        try:
            run_validation()
        except FileNotFoundError as error:
            raise SystemExit(f"could not compare the costs: {error}") from error
        return
    require_key_for_paid_run()
    extract_all(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
