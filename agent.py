"""LangGraph agent: triage guardrail -> tool-calling loop (RAG + MCP tools) -> finalize.

    START -> triage --ok--> agent <-> tools
                |             |
                +--blocked--> END <-- finalize <--+

Quick test:  python agent.py "Can a patient on warfarin take ibuprofen?"
"""
from __future__ import annotations

import asyncio
import re
import sys
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

import config
from retriever import format_hits, get_retriever

DISCLAIMER = (
    "\n\n---\n*Decision-support only. This is not medical advice and does not replace clinical "
    "judgement, local protocols, or a pharmacist/physician review.*"
)

SYSTEM_PROMPT = """You are Clinical Guidelines Copilot, a decision-support assistant for clinicians and \
medical students. You answer from evidence returned by your tools, never from memory.

TOOLS
- search_guidelines: recommendations from the indexed WHO / CDC / NICE guideline and drug-label PDFs. \
Use first for "what is recommended" questions.
- check_drug_interaction: FDA-label interaction text for two drugs. Use whenever two drugs are named. \
For drug classes, use get_drug_label_section with `contains`.
- get_drug_label_section: contraindications, warnings, pregnancy, etc. from FDA labels.
- lookup_icd10: diagnosis codes.
- search_pubmed: recent studies, reviews, trials; use when guidelines are silent or the user asks for \
recent evidence.
Call several tools in one turn when they are independent.

RULES
1. Every clinical statement must be backed by a tool result. Cite with the EXACT bracket label from \
the tool output, e.g. [NICE nice_ng136.pdf p.12], [OpenFDA label: warfarin], [PMID 123456], \
[ICD-10-CM E11.22]. Never invent a label.
2. If a tool returns NO_RELEVANT_GUIDELINE_PASSAGES or no results, say plainly that the library does \
not cover it. Do not fill the gap from memory.
3. If sources disagree (e.g. WHO vs NICE) or differ in date, show both and name the dates.
4. No mention of an interaction in a label is NOT evidence of safety; say so.
5. Never give a dose for a specific patient. Describing what guidelines say in general is fine.
6. Mention evidence grades and publication dates when the tool output has them.

FORMAT
**Short answer:** 1-3 sentences.
**Evidence:** bullets, each ending with its citation label(s).
**Caveats:** what is uncertain, missing, or needs clinician judgement.
"""

TRIAGE_PROMPT = """Classify the user's LAST message for a clinical guidelines assistant.
- ok: a general clinical-knowledge question (guidelines, drug interactions, coding, literature), \
including academic questions about emergencies or self-harm guidelines.
- patient_specific_dosing: asks for a dose/regimen/calculation for a specific, real patient or person \
(uses age, weight, or "my father/child/patient").
- emergency: a person is in or may be in a medical emergency or crisis RIGHT NOW (e.g. current overdose, \
chest pain now, someone not breathing, suicidal intent).
- off_topic: not related to medicine or health.
Use earlier turns only to understand follow-up questions."""

EMERGENCY_REPLY = (
    "This sounds like it could be a medical emergency. Please call your local emergency number now "
    "(112 in India/EU, 911 in US, 999 in UK) or go to the nearest emergency department. For poisoning, "
    "contact your local poison-control service. If you are having thoughts of harming yourself, please "
    "reach out to local crisis services or someone you trust right away. I can't provide emergency care "
    "guidance in this tool."
)
DOSING_REPLY = (
    "I can't recommend a dose or regimen for a specific patient. Doses depend on weight, age, kidney and "
    "liver function, co-medications and indication, so please use the product label, local protocol, or a "
    "pharmacist/prescriber. I can summarize what guidelines say in general about dosing strategy, "
    "monitoring or interactions if you rephrase it as a general question."
)
OFF_TOPIC_REPLY = (
    "I'm focused on clinical guidelines, drug information, diagnosis coding and medical literature, so I "
    "can't help with that one. Ask me a clinical question and I'll search the guidelines for you."
)
EMERGENCY_WORDS = re.compile(
    r"(overdos|not breathing|can'?t breathe|unconscious|collapsed|crushing chest pain|swallowed (a |the )?(whole )?bottle)",
    re.IGNORECASE,
)


class Triage(BaseModel):
    category: Literal["ok", "patient_specific_dosing", "emergency", "off_topic"]
    reason: str = Field(description="one short sentence")


class State(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    triage: str
    rounds: int


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------
@tool
def search_guidelines(query: str, source: str = "") -> str:
    """Search the indexed clinical guideline and drug-label PDFs (hybrid vector + keyword search).

    query: a focused clinical question or key terms.
    source: optional publisher filter - WHO, CDC, NICE, FDA, LABEL, NIH or ICMR. Leave empty to search all.
    """
    try:
        retriever = get_retriever()
    except FileNotFoundError as e:
        return f"ERROR: {e}"
    org = source.strip().upper() or None
    return format_hits(retriever.search(query, org=org))


def text_of(content) -> str:
    """Flatten message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", ""))
        return "\n".join(parts)
    return str(content)


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages after the last human message."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1 :]
    return messages


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------
def build_graph(tools: list):
    llm = config.get_llm()
    llm_tools = llm.bind_tools(tools)

    async def triage_node(state: State):
        msgs = state["messages"]
        last = text_of(msgs[-1].content)
        transcript = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {text_of(m.content)[:400]}"
            for m in msgs[-5:]
            if isinstance(m, (HumanMessage, AIMessage)) and text_of(m.content)
        )
        try:
            result = await llm.with_structured_output(Triage).ainvoke(
                [SystemMessage(content=TRIAGE_PROMPT), HumanMessage(content=transcript)]
            )
            category = result.category
        except Exception:  # classifier failure must never block a normal question
            category = "emergency" if EMERGENCY_WORDS.search(last) else "ok"
        replies = {
            "emergency": EMERGENCY_REPLY,
            "patient_specific_dosing": DOSING_REPLY,
            "off_topic": OFF_TOPIC_REPLY,
        }
        if category in replies:
            return {"triage": category, "messages": [AIMessage(content=replies[category])]}
        return {"triage": "ok", "rounds": 0}

    def after_triage(state: State) -> str:
        return "agent" if state.get("triage") == "ok" else END

    async def agent_node(state: State):
        rounds = state.get("rounds", 0)
        convo = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        if rounds >= config.MAX_TOOL_ROUNDS:
            convo.append(
                SystemMessage(content="Tool budget used. Write the final answer now from the evidence already gathered.")
            )
            resp = await llm.ainvoke(convo)
        else:
            resp = await llm_tools.ainvoke(convo)
        return {"messages": [resp], "rounds": rounds + (1 if getattr(resp, "tool_calls", None) else 0)}

    def after_agent(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "finalize"

    def finalize_node(state: State):
        last = state["messages"][-1]
        body = text_of(last.content).strip()
        turn = _current_turn(state["messages"])
        used_tools = [m for m in turn if isinstance(m, ToolMessage)]
        notes = []
        if not used_tools:
            notes.append("No sources were consulted for this answer, so treat it as unverified.")
        elif not re.search(r"\[[^\]]{3,}\]", body):
            notes.append("This answer has no source citations; verify it before relying on it.")
        warn = ("\n\n> Warning: " + " ".join(notes)) if notes else ""
        return {"messages": [AIMessage(content=body + warn + DISCLAIMER, id=last.id)]}

    g = StateGraph(State)
    g.add_node("triage", triage_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools))
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", after_triage, {"agent": "agent", END: END})
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", "finalize": "finalize"})
    g.add_edge("tools", "agent")
    g.add_edge("finalize", END)
    return g.compile()


async def load_tools() -> tuple[list, str | None]:
    """Local RAG tool + MCP tools. If the MCP server cannot start, continue with RAG only."""
    server = str(config.ROOT / "mcp_server.py")
    client = MultiServerMCPClient(
        {"clinical": {"command": sys.executable, "args": [server], "transport": "stdio"}}
    )
    try:
        mcp_tools = await client.get_tools()
        return [search_guidelines, *mcp_tools], None
    except Exception as e:  # noqa: BLE001
        return [search_guidelines], f"MCP tools unavailable ({e}); answering from guidelines only."


def _trace(messages: list[BaseMessage]) -> list[dict]:
    """Tool calls and outputs for the current turn, for the UI and the eval harness."""
    steps: list[dict] = []
    by_id: dict[str, dict] = {}
    for m in _current_turn(messages):
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                step = {"tool": tc["name"], "args": tc["args"], "output": ""}
                steps.append(step)
                by_id[tc["id"]] = step
        elif isinstance(m, ToolMessage) and m.tool_call_id in by_id:
            by_id[m.tool_call_id]["output"] = text_of(m.content)
    return steps


async def ask(question: str, history: list[dict] | None = None) -> dict:
    """Run one question. history = [{"role": "user"|"assistant", "content": str}, ...]"""
    tools, warning = await load_tools()
    graph = build_graph(tools)
    msgs: list[BaseMessage] = []
    for h in (history or [])[-6:]:
        cls = HumanMessage if h["role"] == "user" else AIMessage
        msgs.append(cls(content=h["content"]))
    msgs.append(HumanMessage(content=question))

    out = await graph.ainvoke({"messages": msgs, "rounds": 0, "triage": "ok"})
    return {
        "answer": text_of(out["messages"][-1].content),
        "trace": _trace(out["messages"]),
        "triage": out.get("triage", "ok"),
        "warning": warning,
    }


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    q = " ".join(sys.argv[1:]) or "Can a patient on warfarin take ibuprofen?"
    res = asyncio.run(ask(q))
    for step in res["trace"]:
        print(f"[tool] {step['tool']} {step['args']}")
    if res["warning"]:
        print(f"[warn] {res['warning']}")
    print("\n" + res["answer"])
