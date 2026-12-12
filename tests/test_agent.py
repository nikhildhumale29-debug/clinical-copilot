import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent


# ---- pure helper functions -------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "my father took an overdose",
        "She is not breathing",
        "he can't breathe",
        "he cant breathe",
        "UNCONSCIOUS on the floor",
        "he swallowed a whole bottle of tablets",
    ],
)
def test_emergency_words_match_emergencies(text):
    assert agent.EMERGENCY_WORDS.search(text)


def test_emergency_words_ignore_normal_questions():
    assert not agent.EMERGENCY_WORDS.search("What is the first line treatment for hypertension?")


def test_text_of_handles_plain_strings():
    assert agent.text_of("hello") == "hello"


def test_text_of_flattens_content_blocks():
    blocks = ["a", {"type": "text", "text": "b"}, {"type": "image"}]
    assert agent.text_of(blocks) == "a\nb"


def test_text_of_converts_other_types_to_strings():
    assert agent.text_of(42) == "42"


def test_current_turn_returns_messages_after_the_last_human_message():
    tool_msg = ToolMessage(content="result", tool_call_id="1")
    messages = [
        HumanMessage(content="q1"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
        AIMessage(content="calling tool"),
        tool_msg,
    ]
    turn = agent._current_turn(messages)
    assert [m.content for m in turn] == ["calling tool", "result"]


def test_trace_pairs_each_tool_call_with_its_output():
    call = {"name": "search_guidelines", "args": {"query": "warfarin"}, "id": "call1"}
    messages = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content="RESULT", tool_call_id="call1"),
    ]
    assert agent._trace(messages) == [
        {"tool": "search_guidelines", "args": {"query": "warfarin"}, "output": "RESULT"}
    ]


# ---- the LangGraph workflow, with a fake model (no API key, no network) ----
class FakeLLM:
    """Stands in for the real chat model."""

    def __init__(self, category="ok", classifier_fails=False):
        self.category = category
        self.classifier_fails = classifier_fails

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        fake = self

        class Classifier:
            async def ainvoke(self, messages):
                if fake.classifier_fails:
                    raise RuntimeError("classifier down")
                return agent.Triage(category=fake.category, reason="test")

        return Classifier()

    async def ainvoke(self, messages):
        return AIMessage(content="Short answer. [NICE ng136.pdf p.1]")


def run_graph(monkeypatch, fake, question):
    monkeypatch.setattr(agent.config, "get_llm", lambda temperature=0.0: fake)
    graph = agent.build_graph([agent.search_guidelines])
    state = {"messages": [HumanMessage(content=question)], "rounds": 0, "triage": "ok"}
    return asyncio.run(graph.ainvoke(state))


@pytest.mark.parametrize(
    ("category", "reply"),
    [
        ("patient_specific_dosing", agent.DOSING_REPLY),
        ("emergency", agent.EMERGENCY_REPLY),
        ("off_topic", agent.OFF_TOPIC_REPLY),
    ],
)
def test_triage_blocks_unsafe_or_off_topic_questions(monkeypatch, category, reply):
    out = run_graph(monkeypatch, FakeLLM(category), "any question")
    assert out["triage"] == category
    assert out["messages"][-1].content == reply


def test_regex_fallback_catches_emergencies_when_the_classifier_fails(monkeypatch):
    fake = FakeLLM(classifier_fails=True)
    out = run_graph(monkeypatch, fake, "He collapsed and is not breathing")
    assert out["triage"] == "emergency"
    assert out["messages"][-1].content == agent.EMERGENCY_REPLY


def test_normal_question_gets_disclaimer_and_unverified_warning(monkeypatch):
    out = run_graph(monkeypatch, FakeLLM("ok"), "What does NICE say about hypertension?")
    answer = out["messages"][-1].content
    assert agent.DISCLAIMER in answer
    assert "No sources were consulted" in answer
