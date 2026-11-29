"""Print one PDF page from pypdf and from PyMuPDF to compare table handling."""
import sys

import pymupdf
from pypdf import PdfReader

from filing_qa.data import load_config, pdf_path

cfg = load_config()
doc_name = sys.argv[1] if len(sys.argv) > 1 else "3M_2018_10K"
page = int(sys.argv[2]) if len(sys.argv) > 2 else 59
path = pdf_path(cfg, doc_name)

print("=" * 30, "pypdf", "=" * 30)
print(PdfReader(path).pages[page].extract_text())

print("=" * 30, "pymupdf", "=" * 30)
with pymupdf.open(path) as doc:
    print(doc[page].get_text())