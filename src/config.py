"""Central configuration for the whole project.

Every module imports the shared settings instance from here, so model names, paths,
and cost caps live in one place rather than scattered through the feature code. All
paths derive from a single data root, so the data tree can be relocated by changing
one value.
"""

import re
from datetime import date
from pathlib import Path

from langchain_core.messages.ai import UsageMetadata
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# repo root sits one level above this file.
REPO_ROOT = Path(__file__).resolve().parents[1]

# the key .env.example ships with, so a copied but unedited .env counts as having no key.
PLACEHOLDER_API_KEY = "sk-your-key-here"

# openai list prices in dollars per million tokens, keyed by model so a model swap picks up the
# right price with no change in the calling code. standard tier, from
# https://developers.openai.com/api/docs/pricing as of 28 November 2026. gpt-6-luna caches any
# prompt of 1,024 tokens or more by default, and bills cached tokens at their own rates:
# cache_write for a prompt written with the default 30 minute lifetime, cache_read for one read
# back (https://developers.openai.com/api/docs/guides/prompt-caching). it charges more for prompts
# over 272,000 input tokens, far beyond any request here. the embedding model bills input only.
MODEL_PRICES: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "cache_read": 0.01, "cache_write": 0.125, "output": 0.50},
    "text-embedding-3-small": {"input": 0.02, "output": 0.00},
}

# gpt-6-luna reasons before it answers unless reasoning is off. with it off the model accepts
# temperature 0 and can call tools on the chat completions API, which the agent uses. a swapped
# chat model has to do both with reasoning off, as gpt-6-sol does.
REASONING_EFFORT = "none"

# standard processing, the tier MODEL_PRICES lists. a request that leaves it unset gets the tier
# set in the openai project's settings, and a faster or cheaper tier is billed at other prices.
SERVICE_TIER = "default"

# zero temperature. the extraction copies figures and the agent answers from evidence, so both
# should vary as little as possible between runs.
TEMPERATURE = 0

# how long a query on the panel may run before it is stopped. the panel holds under ten thousand
# rows, so a sensible query takes milliseconds, and one still running after this is almost always
# a runaway join written by the agent, which would otherwise hang it.
QUERY_TIMEOUT_SECONDS = 10.0

# a careless SELECT could pull thousands of rows into the model context, so the query tool reads
# at most one row more than this, enough to tell the agent there were more.
MAX_QUERY_ROWS = 50


def token_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Dollar cost for the given token counts at a model's list price.

    input_tokens counts every prompt token. The ones read from or written to OpenAI's prompt cache
    are billed at their own rates and the rest at the plain input rate. Raises for a model with no
    listed price rather than guessing, so an unpriced model is caught at the point of use instead
    of silently reporting a wrong cost.
    """
    price = MODEL_PRICES.get(model)
    if price is None:
        raise KeyError(
            f"no price for model {model!r} in MODEL_PRICES in src/config.py. "
            "if .env names an older model, delete that line to use the default"
        )
    plain_input_tokens = input_tokens - cache_read_tokens - cache_write_tokens
    return (
        plain_input_tokens * price["input"]
        + cache_read_tokens * price.get("cache_read", price["input"])
        + cache_write_tokens * price.get("cache_write", price["input"])
        + output_tokens * price["output"]
    ) / 1_000_000


def require_price(model: str) -> None:
    """Raise before the first paid call if the model has no listed price, as token_cost would after it."""
    token_cost(model, 0, 0)


def usage_cost(model: str, usage: UsageMetadata | None) -> float:
    """Dollar cost of the token counts OpenAI reported for one or more replies.

    The counts come from LangChain's usage metadata, whose input details say how many prompt
    tokens were read from or written to the cache.
    """
    if not usage:
        return 0.0
    details = usage.get("input_token_details") or {}
    return token_cost(
        model,
        usage["input_tokens"],
        usage["output_tokens"],
        cache_read_tokens=details.get("cache_read") or 0,
        cache_write_tokens=details.get("cache_creation") or 0,
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # anchored at the repo root, so a command run from another directory reads the same file.
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        # an override left blank keeps the default rather than setting an empty value.
        env_ignore_empty=True,
        extra="ignore",
    )

    # empty by default so config loads without a key. the setup check reports whether one is set.
    openai_api_key: str = ""
    # a free PJM Data Miner key, needed only by the gridstatus source.
    pjm_api_key: str = ""

    # the env names carry an OPENAI_ prefix, the public attributes stay short.
    chat_model: str = Field(default="gpt-6-luna", validation_alias="OPENAI_CHAT_MODEL")
    extract_model: str = Field(default="gpt-6-luna", validation_alias="OPENAI_EXTRACT_MODEL")
    embed_model: str = Field(default="text-embedding-3-small", validation_alias="OPENAI_EMBED_MODEL")

    # one ISO keeps the first build tight. the queue panel and the study PDFs both come
    # from PJM, so the structured and document tools line up on the same projects.
    iso: str = "PJM"

    # the panel source, Berkeley Lab's Queued Up 2026 workbook with data through the end of 2025,
    # licensed CC BY 4.0 with credit to Lawrence Berkeley National Laboratory and GridTracker.
    # the checksum pins this exact release, so every build starts from the same data.
    lbnl_workbook_url: str = (
        "https://eta-publications.lbl.gov/sites/default/files/2026-05/"
        "lbnl_ix_queue_data_file_thru2025.xlsx"
    )
    lbnl_workbook_sha256: str = "794582d3281c6a305e9615fcfec3fae9dc85be2165216d33760b677e976a08b6"
    # the pinned release gives each project's status "as of the end of 2025" (its sheet 02, Data
    # Sample by Region), so queue age stops here for projects still in the queue. a newly pinned
    # release needs its own date, and so does a workbook passed with --file (set LBNL_DATA_END).
    lbnl_data_end: date = date(2025, 12, 31)

    # the reference for --validate, Berkeley Lab's PJM cost data (January 2023,
    # https://emp.lbl.gov/publications/interconnection-cost-analysis-pjm), with costs read by hand
    # from PJM's studies of 1,127 projects. it states no open licence, so it is downloaded for local
    # use, never committed.
    lbnl_costs_url: str = (
        "https://eta-publications.lbl.gov/sites/default/files/pjm_costs_2022_clean_data.xlsx"
    )
    lbnl_costs_sha256: str = "50a363318b18e36418ac1af4f7afb923998c0863d990a73b59816d014c0af245"

    # cost caps. dry_run true means no paid call runs until it is flipped on a small sample.
    max_pdfs: int = 25
    dry_run: bool = True

    # fetch politeness. identifies the script to PJM and spaces out requests as a courtesy.
    pdf_user_agent: str = (
        "interconnection-queue-intelligence-agent/0.1 "
        "(personal research project, contact via github issues)"
    )
    pdf_fetch_delay_seconds: float = 1.0

    # none of the AG2 or later projects checked has a study PDF at the fetch urls, so the fetch
    # selection only considers projects in this queue window or an earlier one.
    pdf_last_window: str = "AG1"
    # the fetch tries up to this many projects per report it needs, so projects without a report
    # don't shrink the sample, while a network failure can't send it through the whole queue.
    pdf_candidates_per_report: int = 2

    # chunking for the PDF ingester.
    chunk_size: int = 1000
    chunk_overlap: int = 150
    # extraction pulls a focused set of cost chunks, retrieval_k. the agent's search tool answers
    # open ended questions, so it reads wider to catch cost summary lines, search_k.
    retrieval_k: int = 5
    search_k: int = 8

    # the chat page's port on this machine, http://127.0.0.1:8000 by default.
    app_port: int = 8000

    # the single root every path below derives from.
    data_dir: Path = REPO_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def queue_raw_dir(self) -> Path:
        return self.raw_dir / "queue"

    @property
    def lbnl_workbook_path(self) -> Path:
        # named after the file in the url, so a newly pinned release keeps its own name.
        return self.queue_raw_dir / self.lbnl_workbook_url.rsplit("/", 1)[-1]

    @property
    def lbnl_costs_path(self) -> Path:
        return self.raw_dir / "costs" / self.lbnl_costs_url.rsplit("/", 1)[-1]

    @property
    def pdf_raw_dir(self) -> Path:
        return self.raw_dir / "pdfs"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def queue_db_path(self) -> Path:
        return self.processed_dir / "queue.duckdb"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def chroma_dir(self) -> Path:
        return self.vectors_dir / "chroma"

    @property
    def fixtures_dir(self) -> Path:
        return self.data_dir / "fixtures"

    @property
    def sample_queue_csv(self) -> Path:
        return self.fixtures_dir / "sample_queue.csv"

    @property
    def sample_study_pdf(self) -> Path:
        return self.fixtures_dir / "sample_study.pdf"

    @field_validator("pdf_last_window")
    @classmethod
    def _read_queue_window(cls, value: str) -> str:
        # a window is letters with at most one digit, such as T or AG1, so a typo such as AG 1 is
        # refused rather than quietly moving the cutoff.
        window = value.strip().upper()
        if not re.fullmatch(r"[A-Z]+\d?", window):
            raise ValueError(
                f"PDF_LAST_WINDOW should name a PJM queue window, such as AG1, not {value!r}"
            )
        return window

    def model_post_init(self, _context: object) -> None:
        # create the writable output dirs on load so later stages do not have to.
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.vectors_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()


def require_key_for_paid_run() -> None:
    """Exit before a paid step starts if DRY_RUN is false and no real OpenAI key is loaded.

    Without this a run with no key fails only at its first API call, which for the embed step
    comes after several minutes of reading PDFs.
    """
    if not settings.dry_run and settings.openai_api_key in ("", PLACEHOLDER_API_KEY):
        raise SystemExit(
            "DRY_RUN is false but there is no real OpenAI key, put your own key in OPENAI_API_KEY in .env"
        )


# the chat page listens on this machine only, so no other computer can send it questions that
# spend on the key. it is fixed here rather than a setting for that reason.
APP_HOST = "127.0.0.1"
# a longer question is refused before it reaches the model.
MAX_QUESTION_CHARS = 2000
# the page keeps one conversation per browser tab in memory and drops the oldest past this many.
MAX_CHAT_SESSIONS = 20
# the chat page's html, css and javascript.
STATIC_DIR = REPO_ROOT / "src" / "static"
