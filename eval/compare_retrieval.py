"""Compare retrieval modes on eval/golden_set.json using each case's retrieval_keywords.

Run from the project root:   python eval\compare_retrieval.py
A case is a HIT if ANY retrieval keyword appears in the top-k chunks.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_retriever import HybridRetriever  # noqa: E402

K = 4
MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]


def load_cases():
    data = json.loads((ROOT / "eval" / "golden_set.json").read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = next(v for v in data.values() if isinstance(v, list))
    return data


def question_of(case):
    for key in ("question", "q", "query", "prompt"):
        if key in case:
            return case[key]
    raise KeyError(f"No question field in case: {list(case)}")


def is_hit(chunks, keywords):
    text = " ".join(c["text"] for c in chunks).lower()
    return any(k.lower() in text for k in keywords)


def main():
    cases = [c for c in load_cases() if c.get("retrieval_keywords")]
    hr = HybridRetriever()
    hits = {m: 0 for m in MODES}
    misses = {m: [] for m in MODES}
    for case in cases:
        q = question_of(case)
        for mode in MODES:
            ok = is_hit(hr.search(q, k=K, mode=mode), case["retrieval_keywords"])
            hits[mode] += ok
            if not ok:
                misses[mode].append(q)
    print(f"Retrieval hit rate @ top-{K} over {len(cases)} cases\n")
    for mode in MODES:
        print(f"  {mode:<14} {hits[mode]}/{len(cases)}  ({100 * hits[mode] / max(len(cases), 1):.0f}%)")
    print("\nMissed by hybrid_rerank:")
    for q in misses["hybrid_rerank"]:
        print("  -", q)


if __name__ == "__main__":
    main()
