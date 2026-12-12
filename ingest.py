"""Build the guideline index.

PDFs in data/guidelines/  ->  section-aware chunks  ->  Chroma (vectors) + chunks.jsonl (BM25)

Name your files with the publisher as a prefix so the org filter works:
    who_malaria_2023.pdf, cdc_pneumococcal_2024.pdf, nice_ng136_hypertension.pdf, label_warfarin.pdf

Usage:
    python ingest.py                 # index everything in data/guidelines
    python ingest.py --dir some/dir  # index another folder
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

ORGS = {
    "who": "WHO",
    "cdc": "CDC",
    "nice": "NICE",
    "fda": "FDA",
    "label": "LABEL",
    "nih": "NIH",
    "icmr": "ICMR",
}

GRADE_RE = re.compile(
    r"(strong recommendation|conditional recommendation|weak recommendation"
    r"|grade\s+[A-D]\b|level of evidence\s*[:\-]?\s*[IV1-4A-C]+"
    r"|class\s+I{1,3}[ab]?\b|quality of evidence:?\s*\w+)",
    re.IGNORECASE,
)


def org_from_name(stem: str) -> str:
    prefix = re.split(r"[_\-\s]", stem.lower())[0]
    return ORGS.get(prefix, "OTHER")


# --------------------------------------------------------------------------
# PDF reading
# --------------------------------------------------------------------------
def _page_lines(page):
    """Yield (text, max_font_size, is_bold) for every text line on a page."""
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            size = max(s["size"] for s in spans)
            bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
            yield text, size, bool(bold)


def read_pdf(path: Path):
    doc = fitz.open(path)
    pages = [list(_page_lines(p)) for p in doc]
    meta = doc.metadata or {}
    doc.close()
    return pages, meta


def _norm_line(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def strip_boilerplate(pages):
    """Drop running headers/footers: short lines that repeat on >=30% of pages."""
    n = len(pages)
    if n < 4:
        return pages
    counts: Counter = Counter()
    for lines in pages:
        for norm in {_norm_line(t) for t, _, _ in lines}:
            counts[norm] += 1
    limit = max(3, int(0.3 * n))
    noisy = {k for k, v in counts.items() if v >= limit and len(k) < 120}
    return [[ln for ln in lines if _norm_line(ln[0]) not in noisy] for lines in pages]


def body_font_size(pages) -> float:
    counts: Counter = Counter()
    for lines in pages:
        for text, size, _ in lines:
            counts[round(size, 1)] += len(text)
    return counts.most_common(1)[0][0] if counts else 10.0


def is_heading(text: str, size: float, bold: bool, body: float) -> bool:
    if len(text) > 120 or len(text.split()) > 16:
        return False
    if text.endswith((".", ",", ";")):
        return False
    if not re.search(r"[A-Za-z]", text) or re.fullmatch(r"[\d\s.]+", text):
        return False
    return size >= body * 1.15 or (bold and size >= body * 0.95)


def segment(pages):
    """Split pages into (heading, page_number, text) segments."""
    body = body_font_size(pages)
    heading = ""
    segments = []
    for pno, lines in enumerate(pages, start=1):
        buf: list[str] = []
        prev_head = False
        for text, size, bold in lines:
            if is_heading(text, size, bold, body):
                if prev_head:  # multi-line heading
                    heading = f"{heading} {text}".strip()
                else:
                    if buf:
                        segments.append((heading, pno, "\n".join(buf)))
                        buf = []
                    heading = text
                prev_head = True
            else:
                buf.append(text)
                prev_head = False
        if buf:
            segments.append((heading, pno, "\n".join(buf)))
    return segments


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)        # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n(?=[a-z(])", " ", text)       # join soft-wrapped lines
    return text.strip()


def doc_date(meta: dict) -> str:
    m = re.match(r"D:(\d{4})(\d{2})?", meta.get("creationDate") or "")
    if not m:
        return ""
    return f"{m.group(1)}-{m.group(2)}" if m.group(2) else m.group(1)


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------
def build_documents(pdf: Path, splitter) -> list[Document]:
    pages, meta = read_pdf(pdf)
    if sum(len(p) for p in pages) < max(3, len(pages)):
        print(f"  ! {pdf.name}: almost no text found - scanned PDF? Run OCR first.")
        return []
    pages = strip_boilerplate(pages)

    org = org_from_name(pdf.stem)
    title = (meta.get("title") or pdf.stem).strip()[:150]
    date = doc_date(meta)

    docs: list[Document] = []
    counter = 0
    for heading, page, text in segment(pages):
        for chunk in splitter.split_text(clean(text)):
            if len(chunk) < 80:
                continue
            counter += 1
            header = f"[{org} | {title}" + (f" | {heading[:100]}" if heading else "") + "]"
            grade = GRADE_RE.search(chunk)
            docs.append(
                Document(
                    page_content=f"{header}\n{chunk}",
                    metadata={
                        "chunk_id": f"{pdf.stem}-{counter:05d}",
                        "source": pdf.name,
                        "org": org,
                        "title": title,
                        "page": page,
                        "section": heading[:150],
                        "doc_date": date,
                        "evidence_grade": grade.group(0) if grade else "",
                    },
                )
            )
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=config.DATA_DIR)
    args = ap.parse_args()

    # skip PDFs whose bytes are identical to one already taken (copies like '- Copy.pdf');
    # originals are preferred over names containing 'copy'
    pdfs, skip_duplicate_pdfs = [], {}
    for _p in sorted(args.dir.glob("*.pdf"), key=lambda q: ("copy" in q.stem.lower(), q.name.lower())):
        _h = hashlib.sha256(_p.read_bytes()).hexdigest()
        if _h in skip_duplicate_pdfs:
            print(f"Skipping {_p.name}: identical to {skip_duplicate_pdfs[_h]}")
            continue
        skip_duplicate_pdfs[_h] = _p.name
        pdfs.append(_p)
    pdfs.sort()
    if not pdfs:
        print(f"No PDFs found in {args.dir}. Add guideline PDFs there and run again.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_docs: list[Document] = []
    for pdf in pdfs:
        docs = build_documents(pdf, splitter)
        print(f"  {pdf.name}: {len(docs)} chunks")
        all_docs.extend(docs)
    if not all_docs:
        print("Nothing to index.")
        return

    # fresh rebuild so removed PDFs don't linger
    if config.STORE_DIR.exists():
        shutil.rmtree(config.STORE_DIR)
    config.STORE_DIR.mkdir(parents=True)

    with config.CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(
                json.dumps(
                    {"id": d.metadata["chunk_id"], "text": d.page_content, "meta": d.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )

    from langchain_chroma import Chroma

    print("Embedding (first run downloads the embedding model)...")
    db = Chroma(
        collection_name=config.COLLECTION,
        embedding_function=config.get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )
    for i in range(0, len(all_docs), 128):
        batch = all_docs[i : i + 128]
        db.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
    print(f"Done: {len(all_docs)} chunks from {len(pdfs)} PDFs -> {config.STORE_DIR}")


if __name__ == "__main__":
    main()
