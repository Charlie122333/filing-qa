"""Extract page text from the filings, and check pages against FinanceBench's evidence."""
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from filing_qa.data import pdf_path

NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
WORD_RE = re.compile(r"[a-z]+")
MAX_MISSING_WORD_SHARE = 0.05


def content_tokens(text):
    """Reduce text to the parts that carry meaning: a set of numbers and a set of words.

    Dropped as formatting: whitespace, punctuation, $ signs, dashes, parentheses,
    case, Unicode variants such as ligatures, and commas inside numbers.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    numbers = {n.replace(",", "") for n in NUMBER_RE.findall(text)}
    words = set(WORD_RE.findall(text))
    return numbers, words


def compare_page(evidence_page, our_page):
    """Check that our extracted page contains the content of FinanceBench's evidence page."""
    ev_numbers, ev_words = content_tokens(evidence_page)
    our_numbers, our_words = content_tokens(our_page)

    # Single-digit numbers are mostly footnote markers and item numbers,
    # which extractors handle inconsistently, so only longer numbers must match.
    missing_numbers = sorted(n for n in ev_numbers - our_numbers if len(n) > 1)
    missing_words = ev_words - our_words
    missing_word_share = len(missing_words) / len(ev_words) if ev_words else 1.0

    passed = not missing_numbers and missing_word_share <= MAX_MISSING_WORD_SHARE
    return {
        "passed": passed,
        "missing_numbers": missing_numbers,
        "missing_word_share": round(missing_word_share, 3),
    }


# ---------- Evidence pages only (fast): for the broken-document check ----------

def evidence_pages(cfg, questions):
    """Extract only the pages FinanceBench cites as evidence.

    Returns (pages, n_pages, failures): pages has one row per evidence page
    (doc_name, page, text); n_pages maps each filing to its page count;
    failures lists PDFs that could not be read.
    """
    wanted = {}
    for evs in questions["evidence"]:
        for ev in evs:
            wanted.setdefault(ev["doc_name"], set()).add(ev["evidence_page_num"])

    rows, n_pages, failures = [], {}, []
    for doc_name, page_nums in sorted(wanted.items()):
        try:
            reader = PdfReader(pdf_path(cfg, doc_name))
            n_pages[doc_name] = len(reader.pages)
            for i in sorted(page_nums):
                if i < len(reader.pages):
                    text = reader.pages[i].extract_text() or ""
                    rows.append({"doc_name": doc_name, "page": i, "text": text})
        except Exception as e:
            failures.append({"doc_name": doc_name, "error": repr(e)})

    pages = pd.DataFrame(rows, columns=["doc_name", "page", "text"])
    return pages, n_pages, pd.DataFrame(failures, columns=["doc_name", "error"])


def check_evidence(questions, pages, n_pages):
    """Compare every evidence entry with our extracted text for its page. One row per entry."""
    text = {(r.doc_name, r.page): r.text for r in pages.itertuples()}

    rows = []
    for q in questions.itertuples():
        for ev in q.evidence:
            doc, page = ev["doc_name"], ev["evidence_page_num"]
            row = {"financebench_id": q.financebench_id, "doc_name": doc, "page": page}
            if doc not in n_pages:
                row.update(passed=False, reason="document not extracted")
            elif (doc, page) not in text:
                row.update(passed=False, reason=f"page beyond end ({n_pages[doc]} pages)")
            elif not ev.get("evidence_text_full_page"):
                row.update(passed=False, reason="no evidence text in dataset")
            else:
                result = compare_page(ev["evidence_text_full_page"], text[(doc, page)])
                row.update(result, reason="" if result["passed"] else "content mismatch")
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- Every page (slow): for the retrieval index ----------

def extract_filing(cfg, doc_name):
    """Extract every page of one filing to <pages_dir>/<doc_name>.parquet. Skips filings already done."""
    out = Path(cfg["paths"]["pages_dir"]) / f"{doc_name}.parquet"
    if out.exists():
        return "already done"
    reader = PdfReader(pdf_path(cfg, doc_name))
    rows = [
        {"doc_name": doc_name, "page": i, "text": page.extract_text() or ""}
        for i, page in enumerate(reader.pages)
    ]
    # Write to a temporary name, then rename, so an interrupted run
    # never leaves a half-written file that looks finished.
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.rename(out)
    return f"{len(rows)} pages"


def extract_all(cfg, doc_names, workers=None):
    """Extract every filing, several at once. Returns a DataFrame of failures."""
    Path(cfg["paths"]["pages_dir"]).mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count()
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract_filing, cfg, d): d for d in sorted(doc_names)}
        for k, fut in enumerate(as_completed(futures), start=1):
            doc_name = futures[fut]
            try:
                print(f"[{k}/{len(futures)}] {doc_name}: {fut.result()}", flush=True)
            except Exception as e:
                print(f"[{k}/{len(futures)}] {doc_name}: FAILED {e!r}", flush=True)
                failures.append({"doc_name": doc_name, "error": repr(e)})
    return pd.DataFrame(failures, columns=["doc_name", "error"])


def load_pages(cfg):
    """Load every extracted page into one DataFrame (doc_name, page, text)."""
    files = sorted(Path(cfg["paths"]["pages_dir"]).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)