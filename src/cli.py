"""Command line entry point for the queue intelligence agent.

Three subcommands. setup-check inspects the local environment and makes no api call, so it
is safe to run first on a fresh clone. ask answers one question. chat opens a session that
carries context across questions. The reasoning lives in the agent and ingest modules, this
file parses arguments, routes to them, and prints.
"""

import argparse

from src.agent import Conversation, ask
from src.config import MODEL_PRICES, PLACEHOLDER_API_KEY, require_key_for_paid_run, settings
from src.fetch_queue import workbook_is_verified
from src.ingest_pdfs import existing_queue_ids, get_querying_store, open_store
from src.ingest_queue import query_projects

# chroma writes this file at the root of its persist directory, so its presence marks a built store.
CHROMA_DB_FILE = "chroma.sqlite3"

EXIT_WORDS = {"exit", "quit"}


def _key_status() -> str:
    """Whether an api key is loaded, without printing the key itself."""
    if settings.openai_api_key == PLACEHOLDER_API_KEY:
        return "missing, .env still has the placeholder from .env.example, put your own key there"
    return "present" if settings.openai_api_key else "missing, set OPENAI_API_KEY in .env"


def _model_status(model: str) -> str:
    """The model name, flagged if it has no price, as for a retired model named in an older .env."""
    if model in MODEL_PRICES:
        return model
    return f"{model}, which has no price in src/config.py. delete its line in .env to use the default"


def _workbook_status() -> str:
    """Whether the pinned LBNL workbook is on disk and unaltered."""
    path = settings.lbnl_workbook_path
    if not path.exists():
        return "missing, download it with make data"
    if not workbook_is_verified(path):
        return "present, but not the pinned release, download it again with make data"
    return "present, matches the pinned checksum"


def _panel_status() -> str:
    """The panel readiness line, plus how many projects it holds once it exists."""
    if not settings.queue_db_path.exists():
        return "missing, build it with make panel"
    count = query_projects("SELECT count(*) AS n FROM projects")[0]["n"]
    return f"present, {count} projects"


def _pdf_status() -> str:
    """How many study PDFs are on disk."""
    count = len(list(settings.pdf_raw_dir.glob("*.pdf")))
    if count == 0:
        return "none yet, download them with make fetch"
    return f"{count} downloaded"


def _vector_store_status() -> str:
    """The vector store readiness line, plus how many studies are embedded in it."""
    if not (settings.chroma_dir / CHROMA_DB_FILE).exists():
        return "missing, build it with make embed"
    studies = existing_queue_ids(open_store(embeddings=None))
    return f"present, {len(studies)} studies embedded"


def run_setup_check() -> None:
    """Print key, model, and data readiness so a new user can see what is and is not ready."""
    print("setup check")
    print(f"  openai key: {_key_status()}")
    print(f"  dry run: {settings.dry_run}")
    print(f"  chat model: {_model_status(settings.chat_model)}")
    print(f"  extract model: {_model_status(settings.extract_model)}")
    print(f"  embed model: {_model_status(settings.embed_model)}")
    print(f"  queue workbook: {_workbook_status()}")
    print(f"  queue panel: {_panel_status()}")
    print(f"  study pdfs: {_pdf_status()}")
    print(f"  vector store: {_vector_store_status()}")


def run_ask(question: str) -> None:
    """Answer one question and print it."""
    require_key_for_paid_run()
    if not settings.dry_run:
        # build the chroma client on the main thread before the agent uses it from worker threads.
        get_querying_store()
    print(ask(question))


def run_chat() -> None:
    """Open a read eval print loop that carries context until the user exits."""
    require_key_for_paid_run()
    if settings.dry_run:
        print("dry run, answers are canned and no api call is made. set DRY_RUN=false for real answers.")
    else:
        # build the chroma client on the main thread before the agent uses it from worker threads.
        get_querying_store()
    print("ask a question, or type exit to quit.")
    conversation = Conversation()
    while True:
        try:
            question = input("ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            # ctrl d or ctrl c leaves the loop cleanly rather than dumping a traceback.
            print()
            break
        if question.lower() in EXIT_WORDS:
            break
        if not question:
            continue
        print(conversation.ask(question))


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the interconnection queue intelligence agent.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("setup-check", help="check the key, models, and data before asking anything")
    ask_parser = subparsers.add_parser("ask", help="answer one question and exit")
    ask_parser.add_argument("question", help="the question to ask, in plain English")
    subparsers.add_parser("chat", help="ask several questions in one session, carrying context")

    args = parser.parse_args()
    if args.command == "setup-check":
        run_setup_check()
    elif args.command == "ask":
        run_ask(args.question)
    elif args.command == "chat":
        run_chat()


if __name__ == "__main__":
    main()
