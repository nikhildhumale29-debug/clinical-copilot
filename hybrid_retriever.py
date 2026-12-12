"""Hybrid retrieval: BM25 + Chroma vector search, fused with Reciprocal Rank Fusion
(RRF), then reranked with a cross-encoder.

    from hybrid_retriever import HybridRetriever
    hr = HybridRetriever()
    hits = hr.search("Can a patient on warfarin take ibuprofen?", k=4)

Requires: pip install rank_bm25
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHUNKS_PATH = ROOT / "data" / "store" / "chunks.jsonl"
CHROMA_PATH = ROOT / "data" / "store" / "chroma"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60

TEXT_KEYS = ("text", "content", "page_content", "chunk")


def stem(word: str) -> str:
    """Very light stemmer so 'statins' matches 'statin' and 'treated' matches 'treat'."""
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"\w+", text.lower())]


def norm(text: str) -> str:
    """Key used to match the same chunk across BM25 and Chroma."""
    return " ".join(text.split())


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = next((k for k in TEXT_KEYS if k in row), None)
            if key is None:
                raise KeyError(
                    f"No text field found in chunks.jsonl row. Keys: {list(row)}. "
                    f"Add the right name to TEXT_KEYS."
                )
            text = row[key]
            meta = row.get("metadata")
            if not isinstance(meta, dict):
                meta = {k: v for k, v in row.items() if k != key}
            chunks.append({"text": text, "metadata": meta})
    unique, seen = [], set()
    for c in chunks:
        k = norm(c["text"])
        if k not in seen:
            seen.add(k)
            unique.append(c)
    print(f"[hybrid_retriever] {len(chunks)} chunks loaded, {len(chunks) - len(unique)} duplicates removed")
    return unique


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Each key scores sum(1 / (k + rank)) over the lists, rank starting at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, chunks_path: Path = CHUNKS_PATH, chroma_path: Path = CHROMA_PATH,
                 collection_name: str | None = None, vector_search_fn=None):
        """vector_search_fn(query, n) -> list[str] of chunk texts, best first.
        Pass it if your ingest used a custom embedding model."""
        from rank_bm25 import BM25Okapi

        self.chunks = load_chunks(chunks_path)
        self.by_key = {norm(c["text"]): c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

        self._vector_fn = vector_search_fn
        self._chroma_path = chroma_path
        self._collection_name = collection_name
        self._collection = None
        self._embed = None
        self._reranker = None

    def bm25_search(self, query: str, n: int = 20) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [norm(self.chunks[i]["text"]) for i in order if scores[i] > 0]

    def vector_search(self, query: str, n: int = 20) -> list[str]:
        if self._vector_fn is not None:
            return [norm(t) for t in self._vector_fn(query, n)]
        if self._collection is None:
            import chromadb

            import config
            client = chromadb.PersistentClient(path=str(self._chroma_path))
            self._collection = client.get_collection(self._collection_name or config.COLLECTION)
            self._embed = config.get_embeddings()
        vec = self._embed.embed_query(query)
        res = self._collection.query(query_embeddings=[vec], n_results=n * 3)
        keys = list(dict.fromkeys(norm(d) for d in res["documents"][0]))
        return keys[:n]

    def rerank(self, query: str, keys: list[str]) -> list[tuple[str, float]]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL)
        scores = self._reranker.predict([(query, self._text(k)) for k in keys])
        return sorted(zip(keys, (float(s) for s in scores), strict=False), key=lambda kv: kv[1], reverse=True)

    def _text(self, key: str) -> str:
        c = self.by_key.get(key)
        return c["text"] if c else key

    def search(self, query: str, k: int = 4, fetch: int = 20, mode: str = "hybrid_rerank") -> list[dict]:
        """mode: vector | bm25 | hybrid (RRF only) | hybrid_rerank (RRF then cross-encoder)."""
        if mode == "vector":
            ranked = [(key, 0.0) for key in self.vector_search(query, k)]
        elif mode == "bm25":
            ranked = [(key, 0.0) for key in self.bm25_search(query, k)]
        else:
            fused = rrf_fuse([self.bm25_search(query, fetch), self.vector_search(query, fetch)])
            ranked = fused[:fetch]
            if mode == "hybrid_rerank" and ranked:
                ranked = self.rerank(query, [key for key, _ in ranked])
        out = []
        for key, score in ranked[:k]:
            c = self.by_key.get(key)
            out.append({"text": c["text"] if c else key,
                        "metadata": c["metadata"] if c else {},
                        "score": score})
        return out

