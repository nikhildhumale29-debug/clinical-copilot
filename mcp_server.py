"""MCP server exposing clinical lookup tools over stdio.

Tools
  check_drug_interaction   RxNorm name normalisation + OpenFDA label text (both directions)
  get_drug_label_section   a section of an OpenFDA drug label (contraindications, warnings, ...)
  lookup_icd10             NLM Clinical Tables ICD-10-CM search
  search_pubmed            NCBI E-utilities (esearch + efetch) with abstracts

NOTE: NLM retired the old RxNorm drug-interaction API in 2024, so interactions come from the
"Drug Interactions" section of FDA labels. Label text often names classes (e.g. "NSAIDs",
"anticoagulants") rather than every drug, so the agent can re-query with class names.

Run standalone to test:  python mcp_server.py   (speaks MCP on stdin/stdout - keep stdout clean)
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

import config

try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
except ImportError:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

mcp = FastMCP("clinical-tools")

RXNAV = "https://rxnav.nlm.nih.gov/REST"
OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"
ICD10_URL = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

LABEL_SECTIONS = {
    "drug_interactions",
    "contraindications",
    "warnings",
    "warnings_and_cautions",
    "boxed_warning",
    "indications_and_usage",
    "adverse_reactions",
    "use_in_specific_populations",
    "pregnancy",
    "dosage_and_administration",
}
PUBLICATION_TYPES = {
    "Review",
    "Systematic Review",
    "Meta-Analysis",
    "Randomized Controlled Trial",
    "Clinical Trial",
    "Practice Guideline",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
class NotFound(Exception):
    pass


def _get(url: str, params: dict | None = None, *, as_text: bool = False):
    params = dict(params or {})
    try:
        r = httpx.get(url, params=params, timeout=config.HTTP_TIMEOUT, follow_redirects=True)
    except httpx.HTTPError as e:
        raise RuntimeError(f"network error calling {url.split('?')[0]}: {e}") from e
    if r.status_code == 404:
        raise NotFound(url)
    if r.status_code >= 400:
        raise RuntimeError(f"{url.split('?')[0]} returned HTTP {r.status_code}")
    return r.text if as_text else r.json()


def _ncbi_params() -> dict:
    p = {"tool": "clinical-guidelines-copilot"}
    if config.NCBI_EMAIL:
        p["email"] = config.NCBI_EMAIL
    if config.NCBI_API_KEY:
        p["api_key"] = config.NCBI_API_KEY
    return p


def _windows(text: str, term: str, width: int = 350, max_n: int = 3) -> list[str]:
    """Return up to max_n snippets of text around occurrences of term."""
    low, t = text.lower(), term.lower()
    out, start = [], 0
    while len(out) < max_n:
        i = low.find(t, start)
        if i < 0:
            break
        a, b = max(0, i - width), min(len(text), i + len(t) + width)
        out.append(("..." if a else "") + text[a:b].strip() + ("..." if b < len(text) else ""))
        start = b
    return out


def _normalize_drug(name: str) -> tuple[str, str | None]:
    """Map a brand/misspelt name to an RxNorm ingredient name. Falls back to the input."""
    try:
        r = _get(f"{RXNAV}/approximateTerm.json", {"term": name, "maxEntries": 1})
        cands = r.get("approximateGroup", {}).get("candidate", [])
        if not cands:
            return name.lower(), None
        rxcui = cands[0]["rxcui"]
        rel = _get(f"{RXNAV}/rxcui/{rxcui}/related.json", {"tty": "IN"})
        for group in rel.get("relatedGroup", {}).get("conceptGroup", []) or []:
            props = group.get("conceptProperties") or []
            if props:
                return props[0]["name"].lower(), rxcui
        props = _get(f"{RXNAV}/rxcui/{rxcui}/properties.json").get("properties", {})
        return (props.get("name") or name).lower(), rxcui
    except (NotFound, RuntimeError, KeyError, ValueError):
        return name.lower(), None


def _label_query(search: str, limit: int = 3) -> list[dict]:
    params = {"search": search, "limit": limit}
    if config.OPENFDA_API_KEY:
        params["api_key"] = config.OPENFDA_API_KEY
    try:
        return _get(OPENFDA_LABEL, params).get("results", [])
    except NotFound:
        return []


def _field(label: dict, name: str) -> str:
    val = label.get(name) or []
    return " ".join(val) if isinstance(val, list) else str(val)


def _label_name(label: dict, fallback: str) -> str:
    of = label.get("openfda", {})
    names = of.get("generic_name") or of.get("brand_name") or [fallback]
    return names[0].lower()


def _mentions(subject: str, other: str) -> list[str]:
    """Snippets from `subject`'s label Drug Interactions section that mention `other`."""
    labels = _label_query(f'openfda.generic_name:"{subject}" AND drug_interactions:"{other}"')
    out = []
    for lab in labels:
        text = _field(lab, "drug_interactions")
        snippets = _windows(text, other) or [text[:600]]
        date = lab.get("effective_time", "")
        out.append(
            f"[OpenFDA label: {_label_name(lab, subject)}] (label effective {date or 'n/a'}) "
            f"Drug Interactions section mentions '{other}':\n  " + "\n  ".join(snippets)
        )
        break  # one label per direction is enough
    return out


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------
@mcp.tool()
def check_drug_interaction(drug_a: str, drug_b: str) -> str:
    """Check whether the FDA label of drug A mentions drug B in its Drug Interactions section, and vice versa.

    Accepts brand or generic names (normalised through RxNorm). Absence of a mention is NOT
    evidence of safety; labels often use class names, so also try class terms such as
    'NSAID' or 'anticoagulant' with get_drug_label_section.
    """
    try:
        a, a_id = _normalize_drug(drug_a)
        b, b_id = _normalize_drug(drug_b)
        lines = [
            f"Resolved: '{drug_a}' -> {a}" + (f" (RxCUI {a_id})" if a_id else "") + f"; "
            f"'{drug_b}' -> {b}" + (f" (RxCUI {b_id})" if b_id else "")
        ]
        found = _mentions(a, b) + _mentions(b, a)
        if found:
            lines.extend(found)
        else:
            lines.append(
                f"No explicit mention of {b} in {a}'s label (or {a} in {b}'s label) was found in "
                "OpenFDA. This does not prove the combination is safe; labels may use class names."
            )
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001 - tools should return errors as text
        return f"ERROR: interaction lookup failed: {e}"


@mcp.tool()
def get_drug_label_section(drug: str, section: str = "drug_interactions", contains: str = "") -> str:
    """Fetch part of a drug's FDA label.

    section: one of drug_interactions, contraindications, warnings, warnings_and_cautions,
    boxed_warning, indications_and_usage, adverse_reactions, use_in_specific_populations,
    pregnancy, dosage_and_administration.
    contains: optional word/class (e.g. 'NSAID', 'renal') to return only snippets around it.
    """
    section = section.strip().lower()
    if section not in LABEL_SECTIONS:
        return f"ERROR: section must be one of {sorted(LABEL_SECTIONS)}"
    try:
        name, _ = _normalize_drug(drug)
        labels = _label_query(f'openfda.generic_name:"{name}" AND _exists_:{section}')
        if not labels:
            return f"No OpenFDA label with a '{section}' section found for '{drug}' (resolved as '{name}')."
        lab = labels[0]
        text = _field(lab, section)
        head = f"[OpenFDA label: {_label_name(lab, name)}] {section} (label effective {lab.get('effective_time', 'n/a')})"
        if contains:
            snippets = _windows(text, contains)
            if not snippets:
                return f"{head}\nNo mention of '{contains}' in this section."
            return head + "\n  " + "\n  ".join(snippets)
        return f"{head}\n{text[:1800]}" + ("..." if len(text) > 1800 else "")
    except Exception as e:  # noqa: BLE001
        return f"ERROR: label lookup failed: {e}"


@mcp.tool()
def lookup_icd10(query: str, max_results: int = 8) -> str:
    """Search ICD-10-CM (US clinical modification) codes by diagnosis text or by code prefix.

    Note: India and most of the world use WHO ICD-10, where 4th/5th characters can differ.
    """
    try:
        data = _get(ICD10_URL, {"sf": "code,name", "terms": query, "maxList": max(1, min(max_results, 20))})
        total, rows = data[0], data[3]
        if not rows:
            return f"No ICD-10-CM codes found for '{query}'."
        lines = [f"[ICD-10-CM {code}] {name}" for code, name in rows]
        return f"ICD-10-CM matches for '{query}' ({total} total, showing {len(rows)}):\n" + "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: ICD-10 lookup failed: {e}"


@mcp.tool()
def search_pubmed(query: str, max_results: int = 5, publication_type: str = "") -> str:
    """Search PubMed and return titles, journals, years and abstracts.

    publication_type (optional): Review, Systematic Review, Meta-Analysis,
    Randomized Controlled Trial, Clinical Trial or Practice Guideline.
    """
    try:
        term = query
        if publication_type:
            if publication_type not in PUBLICATION_TYPES:
                return f"ERROR: publication_type must be one of {sorted(PUBLICATION_TYPES)}"
            term = f'({query}) AND "{publication_type}"[Publication Type]'
        n = max(1, min(max_results, 10))
        ids = (
            _get(
                f"{EUTILS}/esearch.fcgi",
                {"db": "pubmed", "term": term, "retmax": n, "retmode": "json", "sort": "relevance", **_ncbi_params()},
            )
            .get("esearchresult", {})
            .get("idlist", [])
        )
        if not ids:
            return f"No PubMed results for '{query}'."
        xml = _get(
            f"{EUTILS}/efetch.fcgi",
            {"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **_ncbi_params()},
            as_text=True,
        )
        out = []
        for art in ET.fromstring(xml).iter("PubmedArticle"):
            pmid = art.findtext(".//PMID") or "?"
            title_el = art.find(".//ArticleTitle")
            title = "".join(title_el.itertext()).strip() if title_el is not None else "(no title)"
            journal = art.findtext(".//Journal/Title") or ""
            year = art.findtext(".//JournalIssue/PubDate/Year") or (
                (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
            )
            ptypes = [p.text for p in art.findall(".//PublicationType") if p.text]
            parts = []
            for ab in art.findall(".//Abstract/AbstractText"):
                text = "".join(ab.itertext()).strip()
                lab = ab.get("Label")
                parts.append(f"{lab}: {text}" if lab else text)
            abstract = " ".join(parts) or "(no abstract available)"
            if len(abstract) > 900:
                abstract = abstract[:900] + "..."
            out.append(
                f"[PMID {pmid}] {title} ({journal}, {year}) [{', '.join(ptypes[:3])}]\n"
                f"  https://pubmed.ncbi.nlm.nih.gov/{pmid}/\n  {abstract}"
            )
        return "\n\n".join(out)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: PubMed search failed: {e}"


if __name__ == "__main__":
    mcp.run()  # stdio transport
