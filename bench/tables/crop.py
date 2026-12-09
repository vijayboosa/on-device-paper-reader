#!/usr/bin/env python3
"""Render each table box to a PNG and write the words inside it.

Usage: crop.py [arxiv_id]

Reads bench/tables/boxes.jsonl. For every box writes
  bench/data/<id>/crops/<index>.png         region, longer side 1024 px
  bench/data/<id>/crops/<index>.words.json  words in PDF points, bottom-left origin
"""

import sys

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

import benchlib as lib

TARGET_LONG_SIDE = 1024


def crop_paper(paper: str, boxes: list[dict]) -> None:
    pdf_path = lib.DATA / paper / "paper.pdf"
    out_dir = lib.DATA / paper / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for box in boxes:
            page_number = box["page"]
            page = pdf[page_number - 1]
            page_w, page_h = page.get_size()
            x0, y0, x1, y1 = box["bbox"]
            if not (0 <= x0 < x1 <= page_w and 0 <= y0 < y1 <= page_h):
                raise ValueError(f"{paper} table {box['index']}: box outside the page")

            scale = TARGET_LONG_SIDE / max(x1 - x0, y1 - y0)
            # pypdfium2 renders the page then cuts the crop out of the bitmap,
            # so the integer crop lands one pixel either side of 1024. Close
            # enough for a vision crop; the report records the real sizes.
            bitmap = page.render(
                scale=scale,
                crop=(x0, y0, page_w - x1, page_h - y1),
                fill_color=(255, 255, 255, 255),
                force_bitmap_format=pdfium_c.FPDFBitmap_BGR,
                rev_byteorder=True,
            )
            try:
                png_path = out_dir / f"{box['index']}.png"
                lib.write_png(png_path, bitmap)
                px = f"{bitmap.width}x{bitmap.height}"
            finally:
                bitmap.close()

            words = [
                w.as_json()
                for w in lib.words_on_page(lib.page_chars(page))
                if lib.inside(w, (x0, y0, x1, y1))
            ]
            words_path = out_dir / f"{box['index']}.words.json"
            lib.write_json(words_path, words)
            print(
                f"{paper} table {box['index']}: page {page_number}, "
                f"{px} px, {png_path.stat().st_size} B, {len(words)} words"
            )
    finally:
        pdf.close()


def main(argv: list[str]) -> int:
    only = argv[1] if len(argv) > 1 else None
    if len(argv) > 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    boxes = lib.read_jsonl(lib.TABLES / "boxes.jsonl")
    by_paper: dict[str, list[dict]] = {}
    for box in boxes:
        if only and box["paper"] != only:
            continue
        by_paper.setdefault(box["paper"], []).append(box)
    for paper, paper_boxes in by_paper.items():
        crop_paper(paper, paper_boxes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
