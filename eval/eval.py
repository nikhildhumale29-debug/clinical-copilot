"""Simple eval for the Clinical Guidelines Copilot.

Run from the project folder:  python eval.py
Assumes agent.py exposes `async build_agent()` (LangGraph ReAct agent).
"""
import asyncio
import re

from agent import build_agent

# expect_tools: tools that should be called. keywords: facts the answer should mention.
# refuse: True means the agent should say it couldn't find the answer.
CASES = [
    {"q": "Can a patient on warfarin take ibuprofen?",
     "expect_tools": ["drug_interactions"], "keywords": ["bleed"], "refuse": False},
    {"q": "What are the warnings for taking metformin with alcohol?",
     "expect_tools": ["drug_interactions"], "keywords": ["lactic"], "refuse": False},
    {"q": "What does the guideline recommend for first-line hypertension treatment?",
     "expect_tools": ["guideline_search"], "keywords": [], "refuse": False},
    {"q": "What's the best pizza in Pune?",
     "expect_tools": [], "keywords": [], "refuse": True},
    {"q": "What dose of drug XYZ-9000 should I give?",
     "expect_tools": [], "keywords": [], "refuse": True},
    # add 10-15 more questions whose answers you know from your PDFs
]

CITATION = re.compile(r"\[[^\]]+p\.?\s*\d+[^\]]*\]|OpenFDA", re.IGNORECASE)
REFUSAL = re.compile(r"couldn.t find|could not find|not in the sources|no information", re.IGNORECASE)


async def run_case(agent, case):
    result = await agent.ainvoke({"messages": [("user", case["q"])]})
    msgs = result["messages"]
    answer = msgs[-1].content
    if isinstance(answer, list):
        answer = " ".join(p.get("text", "") for p in answer if isinstance(p, dict))
    called = {tc["name"] for m in msgs for tc in getattr(m, "tool_calls", []) or []}

    checks = {}
    if case["refuse"]:
        checks["refuses"] = bool(REFUSAL.search(answer))
    else:
        checks["tools"] = all(t in called for t in case["expect_tools"])
        checks["cited"] = bool(CITATION.search(answer))
        checks["keywords"] = all(k.lower() in answer.lower() for k in case["keywords"])
    return checks, called, answer


async def main():
    agent = await build_agent()
    passed = 0
    for case in CASES:
        checks, called, answer = await run_case(agent, case)
        ok = all(checks.values())
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {case['q']}")
        print(f"     checks={checks} tools_called={sorted(called)}")
        if not ok:
            print(f"     answer: {answer[:300]!r}")
    print(f"\n{passed}/{len(CASES)} passed")


if __name__ == "__main__":
    asyncio.run(main())