import shutil

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import tests.eval_questions as eval_questions
from src.agent import STEP_LIMIT_REPLY, build_agent
from src.config import settings
from src.ingest_queue import build_projects_table, normalize_frame, read_fixture


class MeteredLoopingModel(BaseChatModel):
    """Always calls query_queue and reports 100 input and 10 output tokens per reply."""

    @property
    def _llm_type(self) -> str:
        return "metered-looping-fake"

    def bind_tools(self, tools, **kwargs) -> "MeteredLoopingModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        call_number = sum(isinstance(message, AIMessage) for message in messages)
        reply = AIMessage(
            content="",
            tool_calls=[{"name": "query_queue", "args": {"sql": "SELECT 1"}, "id": f"call-{call_number}"}],
            usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def panel(tmp_path, monkeypatch):
    real_csv = settings.sample_queue_csv
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.sample_queue_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(real_csv, settings.sample_queue_csv)
    build_projects_table(normalize_frame(read_fixture()), settings.queue_db_path)


def test_the_dry_run_walks_every_question_on_a_panel_with_no_extractions(panel, capsys) -> None:
    eval_questions.main()
    assert f"{len(eval_questions.build_questions())} questions wired" in capsys.readouterr().out


def test_the_eval_without_a_panel_exits_with_a_plain_message(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    with pytest.raises(SystemExit, match="could not build the questions: no panel"):
        eval_questions.main()


@pytest.fixture
def looping_agent(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: MeteredLoopingModel())
    monkeypatch.setattr("src.tools.query_projects", lambda sql: [{"n": 1}])
    monkeypatch.setattr(eval_questions, "get_querying_store", lambda: None)


def test_a_question_stopped_at_the_step_limit_still_counts_its_tokens(looping_agent) -> None:
    answer, tools, input_tokens, output_tokens = eval_questions.answer_question(build_agent(), "loop")
    assert answer is None
    assert tools and set(tools) == {"query_queue"}
    # five model replies ran before the stop, each reporting 100 in and 10 out.
    assert (input_tokens, output_tokens) == (500, 50)


def test_a_question_stopped_at_the_step_limit_fails_every_check(looping_agent, capsys) -> None:
    question = eval_questions.EvalQuestion(
        prompt="loop",
        checks=[
            ("used the structured tool", eval_questions._used_tool("query_queue")),
            ("stays out of the study reports", eval_questions._did_not_use_tool("search_studies")),
            ("frames risk without certainty", eval_questions._avoids_certainty()),
        ],
    )
    eval_questions.run_eval([question])
    output = capsys.readouterr().out
    assert STEP_LIMIT_REPLY in output
    assert "checks passed 0 of 3" in output
