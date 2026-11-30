import httpx
import openai
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from starlette.testclient import TestClient

import src.app as app
from src.agent import RECURSION_LIMIT, STEP_LIMIT_REPLY
from src.config import APP_HOST, MAX_QUESTION_CHARS, settings

TAB = "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed"
OTHER_TAB = "6ec0bd7f-11c0-43da-975e-2a8ad9ebae0b"
NO_CREDIT = "The OpenAI account has no credit left."


class EchoQuestionsModel(BaseChatModel):
    """Answers with every question it has seen, so a test can tell whether context carried over."""

    @property
    def _llm_type(self) -> str:
        return "echo-questions"

    def bind_tools(self, tools, **kwargs) -> "EchoQuestionsModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        questions = [message.content for message in messages if isinstance(message, HumanMessage)]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=" | ".join(questions)))])


class NoConversation:
    def __init__(self) -> None:
        raise AssertionError("a refused request must not start a conversation")


@pytest.fixture
def client() -> TestClient:
    return TestClient(app.create_app(), base_url=f"http://{APP_HOST}:{settings.app_port}")


def ask(client: TestClient, question: str, session: str = TAB, continuing: bool = False) -> httpx.Response:
    return client.post("/api/chat", json={"session": session, "question": question, "continuing": continuing})


def openai_error(kind: type, status: int, body: dict) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return kind("refused", response=httpx.Response(status, request=request), body=body)


def test_the_page_loads_and_reaches_no_other_site_by_itself(client) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="question"' in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    # the browser would otherwise look up the address of each link in an answer as it appears.
    assert page.headers["x-dns-prefetch-control"] == "off"
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/favicon.ico").status_code == 204


def test_the_browser_checks_for_a_newer_copy_of_the_page_on_every_load(client) -> None:
    for path in ("/", "/static/app.js", "/static/style.css"):
        assert client.get(path).headers["cache-control"] == "no-cache"
    etag = client.get("/static/app.js").headers["etag"]
    unchanged = client.get("/static/app.js", headers={"if-none-match": etag})
    assert unchanged.status_code == 304 and unchanged.headers["cache-control"] == "no-cache"


def test_the_page_is_told_whether_this_is_a_dry_run(client, monkeypatch) -> None:
    assert client.get("/api/status").json() == {"dry_run": True}
    assert ask(client, "anything").json()["dry_run"] is True
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "Conversation", NoConversation)
    assert client.get("/api/status").json() == {"dry_run": False}
    # every reply says so, so a tab left open while the app restarts shows the right state.
    assert ask(client, "   ").json()["dry_run"] is False


def test_a_dry_run_question_gets_a_plain_reply_without_starting_the_agent(client, monkeypatch) -> None:
    monkeypatch.setattr(app, "Conversation", NoConversation)
    response = ask(client, "which projects withdrew?")
    assert response.status_code == 200
    assert response.json()["html"].startswith("<p>Dry run, so nothing was sent to the model.")
    assert "<code>make app DRY_RUN=false</code>" in response.json()["html"]


def test_each_tab_keeps_its_own_conversation_through_the_agent(client, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: EchoQuestionsModel())

    assert ask(client, "first").json()["html"] == "<p>first</p>\n"
    # the second answer sees both questions, so the tab's conversation carried the first one.
    assert ask(client, "second", continuing=True).json()["html"] == "<p>first | second</p>\n"
    assert ask(client, "elsewhere", session=OTHER_TAB).json()["html"] == "<p>elsewhere</p>\n"


def test_a_follow_up_in_a_chat_the_app_no_longer_holds_is_refused(client, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "Conversation", NoConversation)
    # after a restart the earlier answers are gone, so a follow up would silently lose its context.
    response = ask(client, "and the second one?", continuing=True)
    assert response.status_code == 409
    assert response.json() == {"error": "This chat has ended. Start a new chat.", "dry_run": False}


def test_only_the_most_recent_conversations_are_kept(monkeypatch) -> None:
    monkeypatch.setattr(app, "Conversation", object)
    sessions = app.Sessions(limit=2)
    tab_a = sessions.get("tab-aaaaaaaa")
    sessions.get("tab-bbbbbbbb")
    assert sessions.get("tab-aaaaaaaa") is tab_a
    # a third tab goes past the limit, so tab b, the least recently used, is dropped.
    sessions.get("tab-cccccccc")
    assert sessions.get("tab-aaaaaaaa", start=False) is tab_a
    assert sessions.get("tab-bbbbbbbb", start=False) is None


def test_a_question_that_hits_the_step_limit_gets_a_plain_reply(client, monkeypatch) -> None:
    class StoppedConversation:
        def ask(self, question: str) -> str:
            return STEP_LIMIT_REPLY

    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "Conversation", StoppedConversation)
    html = ask(client, "tell me everything").json()["html"]
    assert html.startswith(f"<p>The agent stopped after {RECURSION_LIMIT} steps without an answer.")


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (openai_error(openai.RateLimitError, 429, {"code": "insufficient_quota"}), NO_CREDIT),
        (openai_error(openai.RateLimitError, 429, {"code": "credit_balance_exhausted"}), NO_CREDIT),
        (openai_error(openai.RateLimitError, 429, {"type": "insufficient_quota"}), NO_CREDIT),
        (
            openai_error(openai.RateLimitError, 429, {"code": "rate_limit_exceeded"}),
            "Too many requests to OpenAI. Try again in a minute.",
        ),
        (openai_error(openai.AuthenticationError, 401, {"code": "invalid_api_key"}), "OpenAI rejected the API key. Check OPENAI_API_KEY in .env."),
        (
            openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com")),
            "Could not reach OpenAI. Check the internet connection.",
        ),
        (RuntimeError("boom"), "Something went wrong. The details are in the terminal."),
    ],
)
def test_a_failed_answer_shows_a_short_reason_and_logs_the_detail(client, monkeypatch, capsys, error, reason) -> None:
    class FailingConversation:
        def ask(self, question: str) -> str:
            raise error

    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "Conversation", FailingConversation)
    response = ask(client, "anything")
    assert response.status_code == 502
    assert response.json() == {"error": reason, "dry_run": False}
    assert type(error).__name__ in capsys.readouterr().err


def test_bad_requests_are_refused_before_any_conversation_starts(client, monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "Conversation", NoConversation)
    plain_text = client.post("/api/chat", content="hi", headers={"content-type": "text/plain"})
    assert plain_text.status_code == 415
    broken_json = client.post("/api/chat", content="{", headers={"content-type": "application/json"})
    assert broken_json.status_code == 400
    assert ask(client, "   ").json()["error"] == "Type a question first."
    too_long = ask(client, "x" * (MAX_QUESTION_CHARS + 1))
    assert too_long.status_code == 400 and "characters or fewer" in too_long.json()["error"]
    assert ask(client, "hi", session="../../etc").json()["error"] == "Reload the page and try again."
    assert client.post("/api/chat", json=["not", "an", "object"]).status_code == 400


def test_no_other_website_is_allowed_to_send_questions(client) -> None:
    # a browser sends json from another site's page only if this check says it may.
    preflight = client.options(
        "/api/chat",
        headers={
            "origin": "https://example.com",
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        },
    )
    assert "access-control-allow-origin" not in preflight.headers


def test_only_requests_addressed_to_this_machine_are_answered(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "Conversation", NoConversation)
    for name in (APP_HOST, "localhost"):
        local = TestClient(app.create_app(), base_url=f"http://{name}:{settings.app_port}")
        assert local.get("/").status_code == 200
    elsewhere = TestClient(app.create_app(), base_url="http://attacker.example")
    assert elsewhere.get("/").status_code == 400
    assert elsewhere.post("/api/chat", json={"session": TAB, "question": "hi"}).status_code == 400


def test_answers_keep_their_formatting_but_not_raw_html_or_images() -> None:
    html = app.render_answer(
        "**AC2-093** has the highest cost.\n\n- one\n- two\n\n| queue id | $/kW |\n|---|---|\n| AC2-093 | 412 |\n\n"
        "<script>alert(1)</script>\n\n![chart](https://example.com/x.png)\n\n[bad](javascript:alert(1))"
    )
    assert "<strong>AC2-093</strong>" in html and "<li>one</li>" in html
    assert "<td>AC2-093</td>" in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<img" not in html
    assert 'href="javascript' not in html


def test_table_columns_keep_their_alignment_without_inline_styles() -> None:
    # the page's security policy blocks inline styles, so the alignment travels as a class.
    html = app.render_answer("| queue id | $/kW |\n|:--|--:|\n| AC2-093 | 412 |")
    assert '<td class="align-right">412</td>' in html
    assert "style=" not in html


def test_real_answers_need_a_key_before_the_page_starts(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(app, "build_server", lambda: pytest.fail("the server must not start"))
    monkeypatch.setattr("sys.argv", ["src.app", "--no-browser"])
    with pytest.raises(SystemExit, match="no real OpenAI key"):
        app.main()


def test_ctrl_c_stops_the_page_without_a_traceback(monkeypatch) -> None:
    class InterruptedServer:
        started = True

        def run(self) -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(app, "build_server", InterruptedServer)
    monkeypatch.setattr("sys.argv", ["src.app", "--no-browser"])
    try:
        app.main()
    except KeyboardInterrupt:
        pytest.fail("ctrl c reached the terminal as a traceback")


def test_the_page_listens_on_this_machine_only() -> None:
    server = app.build_server()
    assert server.config.host == "127.0.0.1"
    assert server.config.port == settings.app_port
