import json

import pytest

from hybrid_retriever import HybridRetriever, load_chunks, norm, rrf_fuse, stem, tokenize

CORPUS = [
    {"text": "Warfarin and ibuprofen together increase bleeding risk.",
     "metadata": {"org": "FDA", "page": 1}},
    {"text": "Metformin is the first line treatment for type 2 diabetes.",
     "metadata": {"org": "NICE", "page": 2}},
    {"text": "Statins reduce cardiovascular risk in adults.",
     "metadata": {"org": "WHO", "page": 3}},
]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture
def retriever(tmp_path):
    """HybridRetriever over a tiny corpus, with a fake vector search (no Chroma, no model)."""
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, CORPUS)

    def fake_vector_search(query, n):
        return [CORPUS[1]["text"], CORPUS[0]["text"]]

    return HybridRetriever(chunks_path=path, vector_search_fn=fake_vector_search)


# ---- small helpers --------------------------------------------------------
def test_stem_strips_common_suffixes():
    assert stem("statins") == "statin"
    assert stem("treated") == "treat"
    assert stem("testing") == "test"


def test_stem_leaves_short_words_alone():
    assert stem("bed") == "bed"
    assert stem("gas") == "gas"


def test_tokenize_lowercases_stems_and_drops_punctuation():
    assert tokenize("Statins treated, TESTING!") == ["statin", "treat", "test"]


def test_norm_collapses_whitespace():
    assert norm("  a   b\n c ") == "a b c"


# ---- reciprocal rank fusion -----------------------------------------------
def test_rrf_scores_use_rank_starting_at_one():
    assert dict(rrf_fuse([["x"]], k=60))["x"] == pytest.approx(1 / 61)


def test_rrf_rewards_items_found_by_both_rankings():
    fused = rrf_fuse([["a", "b"], ["b", "c"]], k=60)
    assert [key for key, _ in fused] == ["b", "a", "c"]
    assert dict(fused)["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_with_no_rankings_is_empty():
    assert rrf_fuse([]) == []


# ---- loading chunks -------------------------------------------------------
def test_load_chunks_removes_duplicates_after_whitespace_normalising(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, [
        {"text": "Warfarin  interacts with ibuprofen", "metadata": {"page": 1}},
        {"text": "Warfarin interacts with ibuprofen", "metadata": {"page": 2}},
        {"text": "Metformin is first line", "metadata": {"page": 3}},
    ])
    chunks = load_chunks(path)
    assert len(chunks) == 2
    assert chunks[0]["metadata"] == {"page": 1}


def test_load_chunks_accepts_other_text_field_names(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, [{"content": "some text", "page": 4}])
    assert load_chunks(path) == [{"text": "some text", "metadata": {"page": 4}}]


def test_load_chunks_skips_blank_lines(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text('{"text": "one"}\n\n\n{"text": "two"}\n', encoding="utf-8")
    assert len(load_chunks(path)) == 2


def test_load_chunks_raises_when_no_text_field(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, [{"foo": "bar"}])
    with pytest.raises(KeyError):
        load_chunks(path)


# ---- searching ------------------------------------------------------------
def test_bm25_finds_the_matching_chunk(retriever):
    assert retriever.bm25_search("warfarin bleeding") == [norm(CORPUS[0]["text"])]


def test_bm25_returns_nothing_for_unknown_terms(retriever):
    assert retriever.bm25_search("zzzzzz") == []


def test_search_bm25_mode(retriever):
    hits = retriever.search("warfarin bleeding", mode="bm25")
    assert hits[0]["text"] == CORPUS[0]["text"]
    assert hits[0]["metadata"] == {"org": "FDA", "page": 1}


def test_search_vector_mode_uses_the_vector_function(retriever):
    hits = retriever.search("anything", k=1, mode="vector")
    assert len(hits) == 1
    assert hits[0]["text"] == CORPUS[1]["text"]


def test_search_hybrid_puts_chunk_found_by_both_retrievers_first(retriever):
    hits = retriever.search("warfarin bleeding", mode="hybrid")
    assert hits[0]["text"] == CORPUS[0]["text"]
    assert hits[0]["score"] > hits[1]["score"]


def test_search_handles_vector_results_missing_from_corpus(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, CORPUS)
    hr = HybridRetriever(chunks_path=path, vector_search_fn=lambda q, n: ["Not in corpus"])
    hits = hr.search("anything", mode="vector")
    assert hits == [{"text": "Not in corpus", "metadata": {}, "score": 0.0}]
