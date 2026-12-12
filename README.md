# Clinical Guidelines Copilot

![CI](https://github.com/nikhildhumale29-debug/clinical-copilot/actions/workflows/ci.yml/badge.svg)

An agent that answers clinical questions from public sources and cites them.

- **RAG** over WHO / CDC / NICE guideline PDFs and drug labels (hybrid vector + BM25, rank fusion)
- **MCP tools** (one stdio server): drug interactions and label sections (RxNorm + OpenFDA), ICD-10-CM lookup, PubMed search
- **LangGraph agent**: triage guardrail, tool loop, finalizer that flags uncited answers
- **Streamlit UI** with a visible evidence/tool-call trail
- **Eval harness** with a 30-question golden set

Example: "Can a patient on warfarin take ibuprofen?" -> searches guidelines, checks both FDA labels, answers with `[OpenFDA label: warfarin]`-style citations.

```
User -> triage (guardrail) -> agent <-> tools -> finalize -> answer
                                         |-- search_guidelines  (local hybrid RAG)
                                         |-- check_drug_interaction, get_drug_label_section
                                         |-- lookup_icd10, search_pubmed   (MCP server)
```

## Setup (Windows PowerShell)

```powershell
cd clinical-copilot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then add your GROQ_API_KEY (or switch to Gemini)
```

## Run

1. Put guideline PDFs in `data/guidelines/` (see the README there for naming).
2. `python ingest.py` builds the index (first run downloads the embedding model).
3. `python agent.py "Can a patient on warfarin take ibuprofen?"` for a CLI test.
4. `streamlit run app.py` for the UI.
5. `python eval/run_eval.py --sleep 3` (add `--judge` for an LLM faithfulness score).

Without PDFs the interaction, ICD-10 and PubMed tools still work; guideline questions will say the library is empty.

## Design notes (good interview talking points)

- **Hybrid retrieval**: embeddings handle paraphrase; BM25 catches drug names, codes and abbreviations. Merged with reciprocal rank fusion (k=60).
- **Section-aware chunking**: headings detected from font size/weight, running headers/footers stripped, each chunk carries org, page, section, date and evidence grade, and is embedded with a context header.
- **Abstention**: if the best cosine similarity is below `MIN_VECTOR_SCORE`, the tool returns `NO_RELEVANT_GUIDELINE_PASSAGES` and the prompt forbids answering from memory. Tune the threshold with the eval set.
- **Citations by construction**: tools emit exact bracket labels the model must copy; the finalizer warns when an answer has none or used no tools.
- **Guardrails**: LLM triage refuses patient-specific dosing, redirects emergencies, and rejects off-topic questions; a keyword fallback covers classifier failure.
- **Graceful degradation**: if the MCP server cannot start, the agent continues with guideline RAG only and says so.
- **Honest data caveats**: NLM retired the RxNorm interaction API in 2024, so interactions come from FDA label text (which often names classes, not drugs); "not mentioned" is never reported as "safe". ICD lookup is ICD-10-CM (US); WHO ICD-10 codes can differ.

## Known limits / next steps

- Each question starts the MCP server process (about a second of overhead); a persistent session would remove that.
- Add a cross-encoder reranker (e.g. bge-reranker) after fusion.
- Retrieval hit-rate in the eval depends on which PDFs you indexed; adjust `retrieval_keywords` to your corpus.
- Free-tier LLM rate limits: use `--sleep` in the eval; model names change, override via `GROQ_MODEL` / `GEMINI_MODEL`.
- Decision support for learning and portfolio use only, not a medical device.
