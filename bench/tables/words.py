#!/usr/bin/env python3
"""Print every text line on a PDF page with its box, in PDF points.

Usage: words.py <arxiv_id> <page>

Page numbers are 1-based, as a reader counts them. The origin is the
bottom-left corner, as in the PDF itself; y grows upward.
"""

import sys
from pathlib import Path

import pypdfium2 as pdfium

import benchlib as lib


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    arxiv_id, page_number = argv[1], int(argv[2])
    pdf_path = lib.DATA / arxiv_id / "paper.pdf"
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page = pdf[page_number - 1]
        width, height = page.get_size()
        lines = lib.lines_on_page(lib.page_chars(page))
    finally:
        pdf.close()

    print(f"page {page_number} of {pdf_path.name}: {width:.1f} x {height:.1f} pt, origin bottom-left")
    print(f"{'x0':>7} {'y0':>7} {'x1':>7} {'y1':>7}  text")
    for line in lines:
        text = line.text.replace("\n", " ")
        print(f"{line.x0:7.1f} {line.y0:7.1f} {line.x1:7.1f} {line.y1:7.1f}  {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
