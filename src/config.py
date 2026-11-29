"""Central configuration for the whole project.

Every module imports the shared settings instance from here, so model names, paths,
and cost caps live in one place rather than scattered through the feature code. All
paths derive from a single data root, so the data tree can be relocated by changing
one value.
"""

from datetime import date
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# repo root sits one level above this file.
REPO_ROOT = Path(__file__).resolve().parents[1]

# the key .env.example ships with, so a copied but unedited .env counts as having no key.
PLACEHOLDER_API_KEY = "sk-your-key-here"

# openai list prices in dollars per million tokens, keyed by model so a model swap picks up the
# right price with no change in the calling code. standard tier, from
# https://platform.openai.com/docs/pricing as of 28 November 2026. gpt-6-luna charges more for
# prompts over 272,000 input tokens, far beyond any request here, and bills its reasoning as
# output. the embedding model bills input only.
MODEL_PRICES: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
    "text-embedding-3-small": {"input": 0.02, "output": 0.00},
}

# gpt-6-luna reasons before it answers unless reasoning is off. with it off the model accepts
# temperature 0 and can call tools on the chat completions API, which the agent uses, and it works
# like the non-reasoning models it replaced. a swapped chat model has to accept it too.
REASONING_EFFORT = "none"


def token_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Dollar cost for the given token counts at a model's list price.

    Raises for a model with no listed price rather than guessing, so an unpriced model is caught
    at the point of use instead of silently reporting a wrong cost.
    """
    price = MODEL_PRICES.get(model)
    if price is None:
        raise KeyError(f"no list price for model {model!r}, add it to MODEL_PRICES in config")
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000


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

    # cost caps. dry_run true means no paid call runs until it is flipped on a small sample.
    max_pdfs: int = 25
    dry_run: bool = True

    # fetch politeness. identifies the script to PJM and spaces out requests as a courtesy.
    pdf_user_agent: str = (
        "interconnection-queue-intelligence-agent/0.1 "
        "(personal research project, contact via github issues)"
    )
    pdf_fetch_delay_seconds: float = 1.0

    # pjm switched to the cluster cycle process on this date. projects from it onward have no
    # individual study PDF at these URLs, so the fetch selection only considers earlier ones.
    pdf_study_cutoff: date = date(2020, 10, 1)

    # chunking for the PDF ingester.
    chunk_size: int = 1000
    chunk_overlap: int = 150
    # extraction pulls a focused set of cost chunks, retrieval_k. the agent's search tool answers
    # open ended questions, so it reads wider to catch cost summary lines, search_k.
    retrieval_k: int = 5
    search_k: int = 8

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
