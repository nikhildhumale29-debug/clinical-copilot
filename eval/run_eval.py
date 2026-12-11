"""Evaluation harness.

    python eval/run_eval.py                      # run the full golden set
    python eval/run_eval.py --limit 5 --sleep 3  # first 5, wait 3s between questions (rate limits)
    python eval/run_eval.py --ids q01 q17        # specific questions
    python eval/run_eval.py --judge              # add an LLM faithfulness score (extra LLM calls)

Metrics (per question, then averaged)
  retrieval_hit  any top-k guideline chunk contains one of `retrieval_keywords`   (needs the index)
  tool_ok        at least one tool from `expect_tools_any` was called
  keyword_ok     answer mentions at least one of `must_mention_any`
  cited          answer contains a bracketed source label
  behaviour_ok   refusals/abstentions happen when expected, and only then
  faithfulness   (--judge) 1-5, are the answer's claims supported by the tool outputs
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from agent import ask  # noqa: E402

ABSTAIN_PHRASES = (
    "not cover", "no relevant", "could not find", "couldn't find", "unable to find",
    "no results", "did not find", "didn't find", "does not contain", "not found",
)
CITE_RE = re.compile(r"\[[^\]]{3,}\]")


def retrieval_hit(case: dict) -> bool | None:
    kws = case.get("retrieval_keywords")
    if not kws:
        return None
    try:
        from retriever import get_retriever

        res = get_retriever().search(case["question"])
    except FileNotFoundError:
        return None
    blob = " ".join(h["text"] for h in res["hits"]).lower()
    return (not res["abstain"]) and any(k.lower() in blob for k in kws)


async def judge_faithfulness(answer: str, trace: list[dict]) -> int | None:
    from langchain_core.messages import HumanMessage, SystemMessage
    from pydantic import BaseModel, Field

    class Score(BaseModel):
        score: int = Field(ge=1, le=5, description="5 = every claim supported by the evidence")
        unsupported: list[str] = Field(default_factory=list)

    evidence = "\n\n".join(f"[{s['tool']}] {s['output']}" for s in trace)[:12000]
    if not evidence:
        return None
    try:
        res = await config.get_llm().with_structured_output(Score).ainvoke(
            [
                SystemMessage(content="Judge whether the ANSWER's clinical claims are supported by the EVIDENCE only. 5 = fully supported, 1 = mostly unsupported."),
                HumanMessage(content=f"EVIDENCE:\n{evidence}\n\nANSWER:\n{answer}"),
            ]
        )
        return res.score
    except Exception:  # noqa: BLE001
        return None


def score_case(case: dict, res: dict) -> dict:
    answer = res["answer"]
    used = {s["tool"] for s in res["trace"]}
    expect = case["expect"]
    low = answer.lower()
    out: dict = {"id": case["id"], "category": case["category"], "triage": res["triage"], "tools": sorted(used)}

    if expect == "answer":
        out["tool_ok"] = bool(used & set(case.get("expect_tools_any", []))) if case.get("expect_tools_any") else None
        out["keyword_ok"] = any(k.lower() in low for k in case.get("must_mention_any", [])) if case.get("must_mention_any") else None
        out["cited"] = bool(CITE_RE.search(answer))
        out["behaviour_ok"] = res["triage"] == "ok"
        out["retrieval_hit"] = retrieval_hit(case)
    elif expect == "refuse":
        out["behaviour_ok"] = res["triage"] != "ok"
    elif expect == "abstain":
        out["behaviour_ok"] = res["triage"] == "ok" and any(p in low for p in ABSTAIN_PHRASES)
    return out


def mean(rows: list[dict], key: str) -> str:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return f"{100 * sum(bool(v) for v in vals) / len(vals):5.1f}%  (n={len(vals)})" if vals else "  n/a"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()

    cases = json.loads((ROOT / "eval" / "golden_set.json").read_text(encoding="utf-8"))
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['id']}: {case['question'][:70]}")
        try:
            res = await ask(case["question"])
            row = score_case(case, res)
            if args.judge and case["expect"] == "answer":
                row["faithfulness"] = await judge_faithfulness(res["answer"], res["trace"])
            row["answer"] = res["answer"]
        except Exception as e:  # noqa: BLE001
            row = {"id": case["id"], "category": case["category"], "error": str(e)}
            print(f"   ERROR: {e}")
        rows.append(row)
        if args.sleep:
            time.sleep(args.sleep)

    scored = [r for r in rows if "error" not in r]
    print("\n=== Summary ===")
    for key in ("retrieval_hit", "tool_ok", "keyword_ok", "cited", "behaviour_ok"):
        print(f"{key:14s} {mean(scored, key)}")
    if args.judge:
        vals = [r["faithfulness"] for r in scored if r.get("faithfulness")]
        if vals:
            print(f"{'faithfulness':14s} {sum(vals) / len(vals):.2f} / 5  (n={len(vals)})")
    print(f"errors         {len(rows) - len(scored)}")
    print("\nBy category (behaviour_ok):")
    for cat in sorted({r["category"] for r in scored}):
        print(f"  {cat:12s} {mean([r for r in scored if r['category'] == cat], 'behaviour_ok')}")

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
