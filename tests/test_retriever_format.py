from retriever import format_hits, label, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The risk of Bleeding with Warfarin") == ["risk", "bleeding", "warfarin"]


def test_tokenize_keeps_hyphenated_terms_together():
    assert tokenize("beta-blocker") == ["beta-blocker"]


def test_label_matches_the_citation_format_the_prompt_expects():
    meta = {"org": "NICE", "source": "nice_ng136.pdf", "page": 12}
    assert label(meta) == "NICE nice_ng136.pdf p.12"


def test_format_hits_tells_the_model_to_abstain_when_nothing_matched():
    result = {"abstain": True, "best_vector_score": 0.12, "hits": []}
    text = format_hits(result)
    assert text.startswith("NO_RELEVANT_GUIDELINE_PASSAGES")
    assert "0.12" in text


def test_format_hits_includes_citation_label_and_optional_details():
    result = {
        "abstain": False,
        "hits": [{
            "text": "Avoid NSAIDs.",
            "meta": {"org": "NICE", "source": "ng136.pdf", "page": 12,
                     "section": "Hypertension", "evidence_grade": "A"},
        }],
    }
    text = format_hits(result)
    assert "[NICE ng136.pdf p.12]" in text
    assert "Section: Hypertension" in text
    assert "Grade: A" in text
    assert "Avoid NSAIDs." in text
    assert "Doc date" not in text


def test_format_hits_separates_multiple_passages():
    hit = {"text": "x", "meta": {"org": "WHO", "source": "a.pdf", "page": 1}}
    text = format_hits({"abstain": False, "hits": [hit, hit]})
    assert text.count("---") == 1
