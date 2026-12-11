"""Stricter retrieval comparison on eval/golden_v2.json.

Run from the project root:  python eval/compare_v2.py

Each case may have:
  keywords_all - every word must appear in the SAME chunk
  keywords_any - at least one word must appear in that chunk
  source       - text that must appear in the chunk's [label] at its start
A chunk is RELEVANT only if it passes every rule the case gives.
Cases with no relevant chunk anywhere in your corpus are skipped and listed,
because a retriever cannot be blamed for a chunk that does not exist.

Scores: hit@4 (a relevant chunk in the top 4) and MRR@8
(1 / rank of the first relevant chunk in the top 8, else 0).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HIT_K = 4
MRR_K = 8
MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]


def label_of(text):
    m = re.match(r"\s*\[([^\]]*)\]", text)
    return m.group(1).lower() if m else ""


def is_relevant(text, case):
    t = text.lower()
    if case.get("source") and case["source"].lower() not in label_of(text):
        return False
    if any(k.lower() not in t for k in case.get("keywords_all", [])):
        return False
    any_k = case.get("keywords_any", [])
    if any_k and not any(k.lower() in t for k in any_k):
        return False
    return True


def has_rules(case):
    return bool(case.get("source") or case.get("keywords_all") or case.get("keywords_any"))


def evaluate(hr, cases, modes=MODES):
    """Return {mode: [rank or None per case]}."""
    ranks = {m: [] for m in modes}
    for case in cases:
        for mode in modes:
            hits = hr.search(case["question"], k=MRR_K, mode=mode)
            rank = next((i for i, h in enumerate(hits, 1) if is_relevant(h["text"], case)), None)
            ranks[mode].append(rank)
    return ranks


def summarize(ranks):
    out = {}
    for mode, rs in ranks.items():
        n = max(len(rs), 1)
        hit = sum(1 for r in rs if r is not None and r <= HIT_K)
        mrr = sum(1.0 / r for r in rs if r) / n
        out[mode] = (hit, len(rs), mrr)
    return out


def load_cases(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = next(v for v in data.values() if isinstance(v, list))
    return data


def main():
    from hybrid_retriever import HybridRetriever

    cases = load_cases(ROOT / "eval" / "golden_v2.json")
    hr = HybridRetriever()

    valid = []
    print("Corpus check (relevant chunks per case):")
    for case in cases:
        if not has_rules(case):
            print(f"  {case['id']}: SKIPPED, no rules given")
            continue
        n = sum(1 for c in hr.chunks if is_relevant(c["text"], case))
        status = "ok" if n else "SKIPPED (no relevant chunk in corpus: fix the keywords)"
        print(f"  {case['id']}: {n:>4} relevant chunks  {status}")
        if n:
            valid.append(case)

    if not valid:
        print("No valid cases.")
        return

    ranks = evaluate(hr, valid)
    print(f"\nHit@{HIT_K} and MRR@{MRR_K} over {len(valid)} valid cases\n")
    for mode, (hit, total, mrr) in summarize(ranks).items():
        print(f"  {mode:<14} hit {hit}/{total} ({100 * hit / total:.0f}%)   MRR {mrr:.2f}")

    print("\nRank of first relevant chunk per case ('-' = not in top 8):")
    print(f"  {'case':<5}" + "".join(f"{m:>15}" for m in MODES))
    for i, case in enumerate(valid):
        row = "".join(f"{(ranks[m][i] or '-'):>15}" for m in MODES)
        print(f"  {case['id']:<5}{row}")


if __name__ == "__main__":
    main()
