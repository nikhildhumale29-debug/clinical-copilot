"""Hybrid retrieval: dense vectors (Chroma) + BM25, merged with reciprocal rank fusion.

Dense search handles paraphrases; BM25 catches exact drug names, codes and abbreviations
that embeddings often blur. The result also reports whether anything was relevant enough,
so the agent can abstain instead of guessing.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

import config

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_STOP = {
    "the", "a", "an", "of", "and", "or", "in", "on", "to", "for", "with", "is", "are",
    "be", "by", "as", "at", "it", "this", "that", "from", "should", "may", "can",
}
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def label(meta: dict) -> str:
    """Citation label the LLM must copy exactly, e.g. [NICE nice_ng136.pdf p.12]."""
    return f"{meta['org']} {meta['source']} p.{meta['page']}"


class HybridRetriever:
    def __init__(self) -> None:
        if not config.CHUNKS_FILE.exists():
            raise FileNotFoundError(
                "Guideline index not found. Put PDFs in data/guidelines/ and run `python ingest.py` first."
            )
        lines = config.CHUNKS_FILE.read_text(encoding="utf-8").splitlines()
        self.chunks = [json.loads(line) for line in lines if line.strip()]
        if not self.chunks:
            raise FileNotFoundError("The guideline index is empty. Re-run `python ingest.py`.")
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

        from langchain_chroma import Chroma

        self.db = Chroma(
            collection_name=config.COLLECTION,
            embedding_function=config.get_embeddings(),
            persist_directory=str(config.CHROMA_DIR),
            collection_metadata={"hnsw:space": "cosine"},
        )

    # -- the two retrievers -------------------------------------------------
    def _vector(self, query: str, n: int, org: str | None):
        flt = {"org": org} if org else None
        res = self.db.similarity_search_with_relevance_scores(query, k=n, filter=flt)
        return [(d.metadata["chunk_id"], float(score)) for d, score in res]

    def _bm25(self, query: str, n: int, org: str | None):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            chunk = self.chunks[i]
            if org and chunk["meta"]["org"] != org:
                continue
            out.append((chunk["id"], float(scores[i])))
            if len(out) >= n:
                break
        return out

    # -- public API ---------------------------------------------------------
    def search(self, query: str, k: int | None = None, org: str | None = None) -> dict:
        k = k or config.TOP_K
        n = max(20, k * 4)
        vec = self._vector(query, n, org)
        kw = self._bm25(query, n, org)

        fused: dict[str, float] = {}
        for rank, (cid, _) in enumerate(vec):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, (cid, _) in enumerate(kw):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        vscore = dict(vec)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        hits = [
            {
                "id": cid,
                "text": self.by_id[cid]["text"],
                "meta": self.by_id[cid]["meta"],
                "rrf": fused[cid],
                "vector_score": vscore.get(cid),
            }
            for cid in top
        ]
        best = max((s for _, s in vec), default=0.0)
        return {
            "query": query,
            "hits": hits,
            "best_vector_score": best,
            "abstain": (not hits) or best < config.MIN_VECTOR_SCORE,
        }


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def format_hits(result: dict) -> str:
    """Render a search result as text for the LLM, with copy-able citation labels."""
    if result["abstain"]:
        return (
            "NO_RELEVANT_GUIDELINE_PASSAGES: nothing in the indexed guidelines matched this "
            f"query well (best similarity {result['best_vector_score']:.2f}). "
            "Do not answer from memory; say the guidelines library does not cover it."
        )
    blocks = []
    for h in result["hits"]:
        m = h["meta"]
        extras = []
        if m.get("section"):
            extras.append(f"Section: {m['section']}")
        if m.get("doc_date"):
            extras.append(f"Doc date: {m['doc_date']}")
        if m.get("evidence_grade"):
            extras.append(f"Grade: {m['evidence_grade']}")
        blocks.append(f"[{label(m)}] " + " | ".join(extras) + f"\n{h['text']}")
    return "\n\n---\n\n".join(blocks)
