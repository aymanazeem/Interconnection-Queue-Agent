"""The chat page, a minimal web front end for the agent, served on this machine only.

make app starts it and opens the browser. Each browser tab holds its own conversation, so a
follow up question carries the context of the earlier ones, as in the terminal chat. The agent
writes its answers in Markdown, a plain text format for bold, lists and tables, which is turned
into HTML here with raw HTML and images switched off. Text read from a study report therefore
cannot add its own markup to the page or make the browser fetch an outside address.
"""

import argparse
import re
import threading
import time
import traceback
import webbrowser
from collections import OrderedDict

import openai
import uvicorn
from markdown_it import MarkdownIt
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.agent import RECURSION_LIMIT, STEP_LIMIT_REPLY, Conversation
from src.config import (
    APP_HOST,
    MAX_CHAT_SESSIONS,
    MAX_QUESTION_CHARS,
    STATIC_DIR,
    require_key_for_paid_run,
    settings,
)
from src.ingest_pdfs import get_querying_store

# the page may load only its own files, a second guard behind the markdown settings below, and
# the browser does not look up the address of a link in an answer before it is clicked.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-DNS-Prefetch-Control": "off",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}

# a tab names its conversation with a random id, so anything else is refused.
SESSION_ID = re.compile(r"[A-Za-z0-9-]{8,64}")

# raw html in an answer is shown as text, and an image is shown as a link rather than fetched.
MARKDOWN = MarkdownIt("js-default").disable("image")

# the page's own wording for two of the agent's replies, plainer than the terminal's.
DRY_RUN_PAGE_REPLY = (
    "Dry run, so nothing was sent to the model.\n\n"
    "For real answers, restart with `make app DRY_RUN=false`."
)
STEP_LIMIT_PAGE_REPLY = (
    f"The agent stopped after {RECURSION_LIMIT} steps without an answer. "
    "Try a narrower question, such as one about a single project."
)


def render_answer(text: str) -> str:
    """Turn the agent's Markdown answer into HTML that cannot carry markup of its own."""
    tokens = MARKDOWN.parse(text)
    for token in tokens:
        # a table column's alignment comes as an inline style, which the page's policy blocks.
        style = str(token.attrs.pop("style", ""))
        if style.startswith("text-align:"):
            token.attrSet("class", "align-" + style.removeprefix("text-align:"))
    return MARKDOWN.renderer.render(tokens, MARKDOWN.options, {})


def failure_reason(error: Exception) -> str:
    """A short, plain reason for a failed answer, for the page. The full error goes to the terminal."""
    if isinstance(error, openai.AuthenticationError):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY in .env."
    if isinstance(error, openai.RateLimitError):
        if "insufficient_quota" in (error.code, error.type) or error.code == "credit_balance_exhausted":
            return "The OpenAI account has no credit left."
        return "Too many requests to OpenAI. Try again in a minute."
    if isinstance(error, openai.APIConnectionError):
        return "Could not reach OpenAI. Check the internet connection."
    return "Something went wrong. The details are in the terminal."


class PageFiles(StaticFiles):
    """The page's CSS and JavaScript, which the browser checks for a newer copy on every load.

    Without this a browser can keep running an old script for days after the project is updated.
    """

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class Sessions:
    """The open conversations, one per browser tab, keeping only the most recent ones."""

    def __init__(self, limit: int = MAX_CHAT_SESSIONS) -> None:
        self._limit = limit
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()

    def get(self, session_id: str, start: bool = True) -> Conversation | None:
        """The tab's conversation, or a new one for a tab not seen before unless start is false."""
        conversation = self._conversations.get(session_id)
        if conversation is not None:
            self._conversations.move_to_end(session_id)
        elif start:
            conversation = self._conversations[session_id] = Conversation()
            if len(self._conversations) > self._limit:
                self._conversations.popitem(last=False)
        return conversation


async def page(request: Request) -> Response:
    return FileResponse(STATIC_DIR / "index.html", headers=PAGE_HEADERS)


async def no_icon(request: Request) -> Response:
    # a browser asks for a tab icon by itself, and an empty reply keeps its console free of errors.
    return Response(status_code=204)


async def status(request: Request) -> Response:
    return JSONResponse({"dry_run": settings.dry_run})


def chat_reply(content: dict, status_code: int = 200) -> JSONResponse:
    """A reply to the page, which also says whether this is a dry run, in case the app restarted."""
    return JSONResponse({**content, "dry_run": settings.dry_run}, status_code=status_code)


async def chat(request: Request) -> Response:
    """Answer one question in the tab's conversation and return the answer as HTML."""
    # a browser asks first before sending json to another site, and this app never agrees, so
    # a page on some other website cannot send questions that spend on the key.
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        return chat_reply({"error": "Send the question as JSON."}, status_code=415)
    try:
        body = await request.json()
    except ValueError:
        return chat_reply({"error": "Send the question as JSON."}, status_code=400)
    if not isinstance(body, dict):
        body = {}
    session_id, question = body.get("session"), body.get("question")
    if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
        return chat_reply({"error": "Reload the page and try again."}, status_code=400)
    if not isinstance(question, str) or not question.strip():
        return chat_reply({"error": "Type a question first."}, status_code=400)
    if len(question) > MAX_QUESTION_CHARS:
        return chat_reply(
            {"error": f"Keep the question to {MAX_QUESTION_CHARS:,} characters or fewer."}, status_code=400
        )
    if settings.dry_run:
        return chat_reply({"html": render_answer(DRY_RUN_PAGE_REPLY)})
    # a tab that has had answers expects the app to still hold its chat, which a restart loses.
    conversation = request.app.state.sessions.get(session_id, start=body.get("continuing") is not True)
    if conversation is None:
        return chat_reply({"error": "This chat has ended. Start a new chat."}, status_code=409)
    try:
        answer = await run_in_threadpool(conversation.ask, question.strip())
    except Exception as error:
        traceback.print_exc()
        return chat_reply({"error": failure_reason(error)}, status_code=502)
    if answer == STEP_LIMIT_REPLY:
        answer = STEP_LIMIT_PAGE_REPLY
    return chat_reply({"html": render_answer(answer)})


def create_app() -> Starlette:
    app = Starlette(
        routes=[
            Route("/", page),
            Route("/favicon.ico", no_icon),
            Route("/api/status", status),
            Route("/api/chat", chat, methods=["POST"]),
            Mount("/static", PageFiles(directory=STATIC_DIR), name="static"),
        ],
        # a request addressed to any other name is refused, so another website cannot reach the
        # page by pointing its own address at this machine.
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=[APP_HOST, "localhost"])],
    )
    app.state.sessions = Sessions()
    return app


def build_server() -> uvicorn.Server:
    """The web server for the chat page, listening on this machine only."""
    config = uvicorn.Config(create_app(), host=APP_HOST, port=settings.app_port, log_level="warning")
    return uvicorn.Server(config)


def _announce_when_ready(server: uvicorn.Server, url: str, open_browser: bool) -> None:
    """Print the address, and open the page if wanted, once the server is listening."""
    while not server.started:
        time.sleep(0.1)
    print(f"chat page at {url}, press ctrl c to stop.")
    if open_browser:
        webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the chat page for the agent in your browser.")
    parser.add_argument("--no-browser", action="store_true", help="start the page without opening a browser")
    args = parser.parse_args()
    require_key_for_paid_run()
    if settings.dry_run:
        print("dry run, answers are canned and no api call is made. set DRY_RUN=false for real answers.")
    else:
        # build the chroma client on the main thread before the agent uses it from worker threads.
        get_querying_store()
    server = build_server()
    url = f"http://{APP_HOST}:{settings.app_port}"
    # a daemon thread, so it ends with the app if the server never starts.
    threading.Thread(target=_announce_when_ready, args=(server, url, not args.no_browser), daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        # uvicorn passes ctrl c on once it has stopped, and a traceback would look like a crash.
        pass


if __name__ == "__main__":
    main()
