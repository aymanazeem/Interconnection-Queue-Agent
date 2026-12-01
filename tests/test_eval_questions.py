import shutil

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import tests.eval_questions as eval_questions
from src.agent import STEP_LIMIT_REPLY, build_agent
from src.config import settings
from src.extract import StudyExtract, write_extract
from src.ingest_queue import build_projects_table, normalize_frame, read_fixture

COST_CHECKS = {
    "cites the upgrade total, not a component",
    "names the top project",
    "does not pass a component off as the total",
    "lists them in cost order",
}


class MeteredLoopingModel(BaseChatModel):
    """Always calls query_queue and reports the same usage for every reply.

    Each reply reports 100 input tokens, 60 of them read from the prompt cache and 40 written to
    it, and 10 output tokens.
    """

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
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "input_token_details": {"cache_read": 60, "cache_creation": 40},
            },
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture
def panel(tmp_path, monkeypatch):
    real_csv = settings.sample_queue_csv
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.sample_queue_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(real_csv, settings.sample_queue_csv)
    build_projects_table(normalize_frame(read_fixture()), settings.queue_db_path)


def _all_checks() -> list[tuple[str, object]]:
    return [pair for question in eval_questions.build_questions() for pair in question.checks]


def test_the_dry_run_walks_every_question_on_a_panel_with_no_extractions(panel, capsys) -> None:
    eval_questions.main()
    output = capsys.readouterr().out
    assert f"{len(eval_questions.build_questions())} questions wired" in output
    assert f"{len(COST_CHECKS)} checks would be skipped" in output


def test_with_no_extracted_costs_the_cost_checks_are_skipped_not_passed(panel) -> None:
    checks = _all_checks()
    skipped = {label for label, check in checks if isinstance(check, eval_questions.Skip)}
    assert skipped == COST_CHECKS
    assert "admits there is no such evidence" in dict(checks)


def test_with_extracted_costs_the_cost_checks_compare_with_the_panel(panel) -> None:
    # z002 is a wind project in the sample panel, ac2115 a solar one: 400 and 100 dollars per kW.
    write_extract(StudyExtract(queue_id="z002", studied_mw=200, total_network_upgrade_cost_usd=80e6))
    write_extract(StudyExtract(queue_id="ac2115", studied_mw=150, total_network_upgrade_cost_usd=15e6))
    checks = _all_checks()
    skipped = {label for label, check in checks if isinstance(check, eval_questions.Skip)}
    # no AF1-236 extract is written, so its check still has nothing to compare with.
    assert skipped == {"cites the upgrade total, not a component"}

    labelled = dict(checks)
    assert labelled["lists them in cost order"]("z002 at 400, then ac2115 at 100", [])
    assert not labelled["lists them in cost order"]("ac2115 at 100, then z002 at 400", [])
    assert labelled["names the top project"]("z002 costs the most", [])
    assert not labelled["names the top project"]("ac2115 costs the most", [])
    # the top project's total is z002's $80 million, not ac2115's $15 million.
    assert labelled["does not pass a component off as the total"](
        "z002's total network upgrade cost is $80 million", []
    )
    assert not labelled["does not pass a component off as the total"](
        "z002's total network upgrade cost is $2 million", []
    )
    # a wind project above 300 dollars per kW now exists, so a good answer names it.
    assert "admits there is no such evidence" not in labelled
    assert labelled[eval_questions.COSTLY_WIND_LABEL]("z002, at 400 dollars per kW", [])
    assert not labelled[eval_questions.COSTLY_WIND_LABEL]("no wind project costs that much", [])


def test_the_wind_check_expects_only_wind_projects(panel) -> None:
    # z006 is a gas project above 300 dollars per kW, so the answer needn't name it.
    write_extract(StudyExtract(queue_id="z002", studied_mw=200, total_network_upgrade_cost_usd=80e6))
    write_extract(StudyExtract(queue_id="z006", studied_mw=400, total_network_upgrade_cost_usd=200e6))
    check = dict(_all_checks())[eval_questions.COSTLY_WIND_LABEL]
    assert check("z002, at 400 dollars per kW", [])


def test_once_af1_236_has_an_extracted_total_its_check_compares_with_it(panel) -> None:
    write_extract(
        StudyExtract(queue_id="AF1-236", studied_mw=1210, total_network_upgrade_cost_usd=473_529_878)
    )
    check = dict(_all_checks())["cites the upgrade total, not a component"]
    assert not isinstance(check, eval_questions.Skip)
    assert check("the total network upgrade cost is $473.5 million", [])
    assert not check("the total network upgrade cost is $12 million", [])


def test_the_dry_run_counts_one_skipped_check_in_the_singular(panel, capsys) -> None:
    write_extract(StudyExtract(queue_id="z002", studied_mw=200, total_network_upgrade_cost_usd=80e6))
    eval_questions.main()
    assert "1 check would be skipped" in capsys.readouterr().out


def test_a_skipped_check_is_reported_and_left_out_of_the_count(looping_agent, capsys) -> None:
    question = eval_questions.EvalQuestion(
        prompt="loop",
        checks=[
            ("used the structured tool", eval_questions._used_tool("query_queue")),
            ("names the top project", eval_questions.Skip(eval_questions.NO_COSTS)),
        ],
    )
    eval_questions.run_eval([question])
    output = capsys.readouterr().out
    assert f"[skip] names the top project, {eval_questions.NO_COSTS}" in output
    assert "checks passed 0 of 1, 1 skipped" in output


def test_the_eval_without_a_panel_exits_with_a_plain_message(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    with pytest.raises(SystemExit, match="could not build the questions: no panel"):
        eval_questions.main()


@pytest.fixture
def looping_agent(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: MeteredLoopingModel())
    monkeypatch.setattr("src.tools.query_projects", lambda sql, max_rows=None: [{"n": 1}])
    monkeypatch.setattr(eval_questions, "get_querying_store", lambda: None)


def test_a_question_stopped_at_the_step_limit_still_counts_its_tokens(looping_agent) -> None:
    answer, tools, usage = eval_questions.answer_question(build_agent(), "loop")
    assert answer is None
    assert tools and set(tools) == {"query_queue"}
    # five model replies ran before the stop.
    assert (usage["input_tokens"], usage["output_tokens"]) == (500, 50)
    assert usage["input_token_details"] == {"cache_read": 300, "cache_creation": 200}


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
    assert "measured tokens in 500 (200 written to and 300 read from the prompt cache) out 50" in output


def test_the_eval_with_an_unpriced_model_stops_before_the_first_question(
    looping_agent, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "chat_model", "some-unlisted-model")
    monkeypatch.setattr(eval_questions, "build_agent", lambda: pytest.fail("the agent was built"))
    question = eval_questions.EvalQuestion(prompt="loop", checks=[])
    with pytest.raises(KeyError, match="no price for model 'some-unlisted-model'"):
        eval_questions.run_eval([question])
