import re

import duckdb
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from src.agent import (
    RECURSION_LIMIT,
    STEP_LIMIT_REPLY,
    SYSTEM_PROMPT,
    Conversation,
    ask,
    build_agent,
)
from src.config import MAX_QUERY_ROWS, settings
from src.ingest_pdfs import open_store
from src.ingest_queue import CREATE_PROJECTS_TABLE, FUEL_MAP, STATUS_MAP
from src.tools import GROUNDING_FINDINGS, query_queue, search_studies
from tests.openai_stub import StubOpenAI


class RoutingFakeChatModel(BaseChatModel):
    """A stand in that routes by keyword on the first turn, then writes a final answer.

    The real model never runs in the suite. This lets routing and tool execution be checked
    offline, a queue style question reaches query_queue and a why style question reaches
    search_studies. The final message names the tool that ran so a test can assert the route.
    """

    @property
    def _llm_type(self) -> str:
        return "routing-fake"

    def bind_tools(self, tools, **kwargs) -> "RoutingFakeChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            reply = AIMessage(content=f"final answer from {last.name}")
            return ChatResult(generations=[ChatGeneration(message=reply)])
        question = next(
            (message.content for message in reversed(messages) if isinstance(message, HumanMessage)),
            "",
        )
        if "why" in question.lower() or "upgrade" in question.lower():
            call = {"name": "search_studies", "args": {"query": question}, "id": "call-1"}
        else:
            call = {"name": "query_queue", "args": {"sql": "SELECT count(*) FROM projects"}, "id": "call-1"}
        routed = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=routed)])


class StrictRoutingFakeChatModel(RoutingFakeChatModel):
    """Routes like RoutingFakeChatModel, but refuses a history with an unanswered tool call, as the API does."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        open_calls: set[str] = set()
        for message in messages:
            if isinstance(message, ToolMessage):
                open_calls.discard(message.tool_call_id)
            elif open_calls:
                raise ValueError("a tool call has no reply")
            if isinstance(message, AIMessage):
                open_calls = {call["id"] for call in message.tool_calls}
        return super()._generate(messages, stop, run_manager, **kwargs)


class FakeRetriever:
    """Returns a fixed passage list, standing in for the Chroma retriever with no api call."""

    def __init__(self, passages: list[Document]) -> None:
        self.passages = passages
        self.seen_query: str | None = None

    def invoke(self, query: str) -> list[Document]:
        self.seen_query = query
        return self.passages


class ContextEchoFakeChatModel(BaseChatModel):
    """Answers with the human turns it has seen, so context carry over is observable offline.

    A turn that sees both questions proves the checkpointer threaded the earlier one back in.
    """

    @property
    def _llm_type(self) -> str:
        return "context-echo-fake"

    def bind_tools(self, tools, **kwargs) -> "ContextEchoFakeChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        human_turns = [message.content for message in messages if isinstance(message, HumanMessage)]
        reply = AIMessage(content=f"seen {len(human_turns)}: {' | '.join(human_turns)}")
        return ChatResult(generations=[ChatGeneration(message=reply)])


class LoopingFakeChatModel(BaseChatModel):
    """Keeps calling query_queue while the latest question says loop, so a run hits the step limit.

    Any other question gets a plain answer, which shows whether a session still works afterwards.
    """

    @property
    def _llm_type(self) -> str:
        return "looping-fake"

    def bind_tools(self, tools, **kwargs) -> "LoopingFakeChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        question = next(message.content for message in reversed(messages) if isinstance(message, HumanMessage))
        if "loop" not in question:
            reply = AIMessage(content=f"answered {question}")
        else:
            call_number = sum(isinstance(message, AIMessage) for message in messages)
            call = {"name": "query_queue", "args": {"sql": "SELECT 1"}, "id": f"call-{call_number}"}
            reply = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _use_looping_model(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: LoopingFakeChatModel())
    monkeypatch.setattr("src.tools.query_projects", lambda sql, max_rows=None: [{"n": 1}])


def test_a_question_that_hits_the_step_limit_gets_a_plain_reply(monkeypatch) -> None:
    _use_looping_model(monkeypatch)
    assert ask("loop forever") == STEP_LIMIT_REPLY


def test_a_chat_carries_on_after_a_turn_hits_the_step_limit(monkeypatch) -> None:
    _use_looping_model(monkeypatch)
    conversation = Conversation()
    assert conversation.ask("loop forever") == STEP_LIMIT_REPLY
    # the stopped turn must not leave an unanswered tool call, which the real model would reject.
    history = conversation._agent.get_state(conversation._config).values["messages"]
    assert isinstance(history[-1], ToolMessage)
    assert conversation.ask("a plain question") == "answered a plain question"


def test_a_chat_carries_on_after_a_tool_fails(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: StrictRoutingFakeChatModel())

    def refuse(*args, **kwargs):
        raise RuntimeError("the embedding call was refused")

    monkeypatch.setattr("src.tools.get_retriever", refuse)
    monkeypatch.setattr("src.tools.query_projects", lambda sql, max_rows=None: [{"n": 1}])
    conversation = Conversation()
    with pytest.raises(RuntimeError, match="refused"):
        conversation.ask("why is the upgrade cost so high")
    assert conversation.ask("how many projects are there") == "final answer from query_queue"


def test_query_queue_reports_a_missing_panel_as_text(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    result = query_queue.invoke({"sql": "SELECT count(*) FROM projects"})
    assert result.startswith("query failed")
    assert "make panel" in result


def test_build_agent_constructs_with_a_fake_key_and_binds_both_tools(monkeypatch) -> None:
    # a real ChatOpenAI is built with a fake key, offline, this checks wiring without a model call.
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    agent = build_agent()
    node_names = set(agent.get_graph().nodes)
    assert {"model", "tools"} <= node_names


def test_build_agent_applies_the_recursion_limit(monkeypatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    agent = build_agent()
    assert agent.config.get("recursion_limit") == RECURSION_LIMIT


def test_a_queue_style_question_routes_to_query_queue(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: RoutingFakeChatModel())

    seen = {}

    def fake_query_projects(sql: str, max_rows: int | None = None) -> list[dict]:
        seen["sql"] = sql
        return [{"queue_id": "ac2115", "cost_per_kw": 90.0}]

    def fail_retriever(*args, **kwargs):
        raise AssertionError("a queue style question must not reach search_studies")

    monkeypatch.setattr("src.tools.query_projects", fake_query_projects)
    monkeypatch.setattr("src.tools.get_retriever", fail_retriever)

    answer = ask("which solar projects have the highest cost per kW")
    assert seen["sql"].lower().startswith("select")
    assert "query_queue" in answer
    assert isinstance(answer, str) and answer


def test_a_why_style_question_routes_to_search_studies(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: RoutingFakeChatModel())

    retriever = FakeRetriever(
        [Document(page_content="thermal overloads drive the upgrade cost.",
                  metadata={"queue_id": "ac2115", "source": "ac2115.pdf"})]
    )
    monkeypatch.setattr("src.tools.get_retriever", lambda *args, **kwargs: retriever)

    def fail_query(*args, **kwargs):
        raise AssertionError("a why style question must not reach query_queue")

    monkeypatch.setattr("src.tools.query_projects", fail_query)

    answer = ask("why are the network upgrade costs so high for this cluster")
    assert retriever.seen_query
    assert "search_studies" in answer
    assert isinstance(answer, str) and answer


def test_dry_run_returns_the_canned_string_and_makes_no_model_call(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", True)

    def blow_up(*args, **kwargs):
        raise AssertionError("dry run must not construct or call the model")

    monkeypatch.setattr("src.agent.ChatOpenAI", blow_up)

    answer = ask("which projects are most at risk")
    assert "dry run" in answer
    assert "query_queue" in answer and "search_studies" in answer
    assert "which projects are most at risk" in answer


def test_build_agent_accepts_a_checkpointer_and_keeps_the_recursion_limit(monkeypatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    agent = build_agent(checkpointer=InMemorySaver())
    assert agent.config.get("recursion_limit") == RECURSION_LIMIT
    assert {"model", "tools"} <= set(agent.get_graph().nodes)


def test_conversation_dry_run_returns_canned_and_builds_no_model(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", True)

    def blow_up(*args, **kwargs):
        raise AssertionError("dry run must not construct or call the model")

    monkeypatch.setattr("src.agent.ChatOpenAI", blow_up)

    answer = Conversation().ask("which projects are most at risk")
    assert "dry run" in answer
    assert "query_queue" in answer and "search_studies" in answer


def test_conversation_carries_context_across_turns(monkeypatch) -> None:
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr("src.agent.ChatOpenAI", lambda **kwargs: ContextEchoFakeChatModel())

    conversation = Conversation()
    first = conversation.ask("first question")
    second = conversation.ask("second question")
    # the second turn sees both questions, which only happens if the checkpointer threaded the first.
    assert "first question" in second and "second question" in second
    # the first turn saw only itself, so the history grew rather than resetting each turn.
    assert "first question" in first and "second question" not in first


def test_both_tools_have_names_and_descriptions() -> None:
    assert query_queue.name == "query_queue"
    assert search_studies.name == "search_studies"
    assert query_queue.description.strip()
    assert search_studies.description.strip()


def test_query_queue_description_names_every_column_and_allowed_value() -> None:
    # the model knows the panel only from this description, so a column or value left out of it
    # is one the agent can't use.
    description = query_queue.description
    connection = duckdb.connect()
    connection.execute(CREATE_PROJECTS_TABLE)
    for column, *_ in connection.execute("DESCRIBE projects").fetchall():
        assert f"  {column} (" in description

    def allowed(name: str) -> set[str]:
        listed = description.split(f"{name} is one of ")[1].split(".")[0]
        return {value.strip() for value in listed.split(",")}

    assert allowed("status") == set(STATUS_MAP.values()) | {"other"}
    assert allowed("fuel_type") == set(FUEL_MAP.values()) | {"other"}
    # a worked example so the model does not have to guess the SQL shape.
    assert "SELECT" in description


def test_search_studies_description_points_at_narrative_cost_drivers() -> None:
    description = search_studies.description.lower()
    assert "study" in description
    assert "upgrade" in description


def test_query_queue_surfaces_the_read_only_guard_refusal() -> None:
    # DELETE never reaches the database, the select only guard rejects it and the tool returns
    # that failure as text for the model to read.
    result = query_queue.invoke({"sql": "DELETE FROM projects WHERE 1=1"})
    assert "failed" in result.lower()


def test_query_queue_caps_the_rows_it_reads_and_returns(monkeypatch) -> None:
    many = [{"queue_id": f"id{index}"} for index in range(MAX_QUERY_ROWS * 3)]
    asked = {}

    def fake_query_projects(sql: str, max_rows: int | None = None) -> list[dict]:
        asked["max_rows"] = max_rows
        return many[:max_rows]

    monkeypatch.setattr("src.tools.query_projects", fake_query_projects)
    result = query_queue.invoke({"sql": "SELECT queue_id FROM projects"})
    # one row past the cap is read, so the tool can say there were more.
    assert asked["max_rows"] == MAX_QUERY_ROWS + 1
    lines = result.splitlines()
    # capped rows plus one truncation notice line.
    assert len(lines) == MAX_QUERY_ROWS + 1
    assert f"more than {MAX_QUERY_ROWS}" in lines[-1]


def test_query_queue_reports_when_no_rows_match(monkeypatch) -> None:
    monkeypatch.setattr("src.tools.query_projects", lambda sql, max_rows=None: [])
    result = query_queue.invoke({"sql": "SELECT * FROM projects WHERE false"})
    assert "no rows" in result.lower()


def test_search_studies_tags_each_passage_with_queue_id_and_source(monkeypatch) -> None:
    retriever = FakeRetriever(
        [Document(page_content="thermal overloads require a new transformer.",
                  metadata={"queue_id": "ac2115", "source": "ac2115.pdf"})]
    )
    monkeypatch.setattr("src.tools.get_retriever", lambda *args, **kwargs: retriever)
    result = search_studies.invoke({"query": "why is the cost high"})
    assert "ac2115" in result
    assert "ac2115.pdf" in result
    assert "thermal overloads" in result


def test_search_studies_reports_when_nothing_matches(monkeypatch) -> None:
    monkeypatch.setattr("src.tools.get_retriever", lambda *args, **kwargs: FakeRetriever([]))
    result = search_studies.invoke({"query": "nothing relevant"})
    assert "no study passages" in result.lower()


def test_search_studies_with_a_queue_id_reads_only_that_projects_report(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    store = open_store(DeterministicFakeEmbedding(size=16))
    store.add_documents(
        [
            Document(page_content=f"passage {n} of the {queue_id} study, network upgrades.",
                     metadata={"queue_id": queue_id, "source": f"{queue_id}.pdf"})
            for queue_id in ("AC2-093", "AF1-236")
            for n in range(3)
        ]
    )
    monkeypatch.setattr("src.ingest_pdfs.get_querying_store", lambda: store)

    result = search_studies.invoke({"query": "network upgrades", "queue_id": "AF1-236"})
    assert result.count("[queue_id AF1-236") == 3
    assert "AC2-093" not in result
    padded = search_studies.invoke({"query": "network upgrades", "queue_id": " AF1-236 "})
    assert padded.count("[queue_id AF1-236") == 3
    both = search_studies.invoke({"query": "network upgrades"})
    assert "AC2-093" in both and "AF1-236" in both
    missing = search_studies.invoke({"query": "network upgrades", "queue_id": "ZZ9-999"})
    assert "no study passages for queue_id ZZ9-999" in missing
    assert "query_queue" in missing


def test_grounding_findings_are_framed_as_general_research() -> None:
    lowered = GROUNDING_FINDINGS.lower()
    assert "13 percent" in lowered
    assert "75 percent" in lowered
    assert "94 percent" in lowered
    # framed as background so the model does not read them as facts about a queried project.
    assert "background" in lowered or "general" in lowered
    # the headline shares are capacity weighted and national, stated so the agent does not read
    # them as counts or as PJM figures.
    assert "capacity" in lowered
    assert "not pjm figures" in lowered
    # the panel's cost is network upgrades only, so the findings say which research figure matches.
    assert "closest to cost_per_kw" in lowered
    # each finding ends by naming its publisher, so the agent can cite it.
    findings = GROUNDING_FINDINGS.split("\n- ")[1:]
    assert len(findings) == 4
    for finding in findings:
        assert re.search(r"\((Berkeley Lab|FERC)[^()]*\)\.?$", " ".join(finding.split()))


def test_system_prompt_carries_the_findings_and_the_withdrawal_caveats() -> None:
    assert GROUNDING_FINDINGS in SYSTEM_PROMPT
    lowered = SYSTEM_PROMPT.lower()
    assert "query_queue" in lowered and "search_studies" in lowered
    # the two hard rules from the caveats, never certainty and preliminary costs.
    assert "certainty" in lowered
    assert "preliminary" in lowered
    # comparing a count based share to a capacity share needs the basis called out.
    assert "counting projects" in lowered or "capacity share" in lowered
    # the research costs and cost_per_kw differ in their dollars and in the megawatts they divide by.
    assert "2022 dollars per kw of each plant's nameplate capacity" in lowered
    assert "megawatts the study assessed" in lowered
    assert "or of capacity_mw when the study gives none" in lowered


def test_the_agent_asks_with_reasoning_off_and_both_tools_on_chat_completions(monkeypatch) -> None:
    # gpt-6-luna takes tools on chat completions, and temperature 0, only with reasoning off.
    stub = StubOpenAI("the panel holds 15 projects.")
    monkeypatch.setattr(settings, "dry_run", False)
    monkeypatch.setattr(settings, "openai_api_key", "fake-key-for-test")
    monkeypatch.setattr(
        "src.agent.ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=stub.http_client)
    )
    assert ask("how many projects are in the panel?") == "the panel holds 15 projects."
    assert len(stub.paths) == 1 and stub.paths[0].endswith("/chat/completions")
    body = stub.bodies[0]
    assert (body["reasoning_effort"], body["temperature"]) == ("none", 0)
    assert body["service_tier"] == "default"
    assert {tool["function"]["name"] for tool in body["tools"]} == {"query_queue", "search_studies"}
