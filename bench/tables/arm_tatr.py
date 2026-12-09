#!/usr/bin/env python3
"""TATR v1.1 INT8 ONNX + PDF word snap arm for the table bench.

Usage: arm_tatr.py <paper_id> [--model path/to/tatr_v1.1_int8.onnx]

Runs a single-pass DETR table structure model (Xenova/table-transformer-structure-recognition-v1.1-all,
~30 MB INT8 ONNX) on each cropped table PNG, snaps every PDF word in <index>.words.json into the
predicted row/column/spanning-cell grid, and writes bench/data/<id>/pred/tatr/<index>.html.
"""

from __future__ import annotations

import html
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import benchlib as lib

DEFAULT_MODEL = lib.DATA / "models" / "tatr_v1.1_int8.onnx"

# TATR v1.1-all id2label:
CLS_TABLE = 0
CLS_COLUMN = 1
CLS_ROW = 2
CLS_COL_HEADER = 3
CLS_PROJ_ROW_HEADER = 4
CLS_SPANNING_CELL = 5

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


@dataclass
class DetBox:
    cls: int
    score: float
    x0: float  # normalized [0, 1] in original (unpadded) crop, top-left origin
    y0: float
    x1: float
    y1: float


def preprocess(img: Image.Image, max_size: int = 1000, pad_px: int = 40):
    """Pad crop with white border (TATR was trained with margins) and resize."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    padded = Image.new("RGB", (orig_w + 2 * pad_px, orig_h + 2 * pad_px), (255, 255, 255))
    padded.paste(rgb, (pad_px, pad_px))
    pw, ph = padded.size

    scale = max_size / max(pw, ph)
    new_w = max(1, int(round(pw * scale)))
    new_h = max(1, int(round(ph * scale)))
    resized = padded.resize((new_w, new_h), Image.Resampling.BILINEAR)

    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, H, W]
    arr = (arr - MEAN) / STD
    return arr.astype(np.float32), (orig_w, orig_h, pad_px, pw, ph)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def decode_detections(logits: np.ndarray, pred_boxes: np.ndarray, meta, thresh: float = 0.5) -> list[DetBox]:
    orig_w, orig_h, pad_px, pw, ph = meta
    probs = softmax(logits[0])  # [Q, 7]
    boxes = pred_boxes[0]       # [Q, 4] cx, cy, w, h in padded normalized coords

    dets: list[DetBox] = []
    for q in range(probs.shape[0]):
        cls = int(np.argmax(probs[q]))
        if cls == 6:
            continue
        score = float(probs[q, cls])
        if score < thresh:
            continue
        cx, cy, w, h = boxes[q]
        px0 = (cx - w / 2.0) * pw
        py0 = (cy - h / 2.0) * ph
        px1 = (cx + w / 2.0) * pw
        py1 = (cy + h / 2.0) * ph
        # Unpad back into original crop normalized [0, 1]
        x0 = max(0.0, min(1.0, (px0 - pad_px) / orig_w))
        y0 = max(0.0, min(1.0, (py0 - pad_px) / orig_h))
        x1 = max(0.0, min(1.0, (px1 - pad_px) / orig_w))
        y1 = max(0.0, min(1.0, (py1 - pad_px) / orig_h))
        if x1 > x0 and y1 > y0:
            dets.append(DetBox(cls=cls, score=score, x0=x0, y0=y0, x1=x1, y1=y1))
    return dets


def nms_1d(boxes: list[DetBox], axis: str, iou_thresh: float = 0.45) -> list[DetBox]:
    """Deduplicate overlapping row (y) or column (x) bands by 1D IoU."""
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[DetBox] = []
    for cand in ordered:
        c0, c1 = (cand.y0, cand.y1) if axis == "y" else (cand.x0, cand.x1)
        duplicate = False
        for k in kept:
            k0, k1 = (k.y0, k.y1) if axis == "y" else (k.x0, k.x1)
            inter = max(0.0, min(c1, k1) - max(c0, k0))
            min_len = max(1e-6, min(c1 - c0, k1 - k0))
            union = max(1e-6, (c1 - c0) + (k1 - k0) - inter)
            if inter / union > iou_thresh or inter / min_len > 0.7:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda b: (b.y0 + b.y1) / 2.0 if axis == "y" else (b.x0 + b.x1) / 2.0)
    return kept


def build_html_table(dets: list[DetBox], words: list[dict], crop_bbox: list[float]) -> str:
    """Snap PDF words into TATR row/col/spanning-cell grid and emit HTML <table>."""
    bx0, by0, bx1, by1 = crop_bbox
    bw = max(1e-6, bx1 - bx0)
    bh = max(1e-6, by1 - by0)

    # Convert PDF words (bottom-left origin) to normalized top-left [0, 1] crop coords
    norm_words = []
    for w in words:
        wx0 = (w["x0"] - bx0) / bw
        wx1 = (w["x1"] - bx0) / bw
        wy0 = (by1 - w["y1"]) / bh  # top in image coords
        wy1 = (by1 - w["y0"]) / bh  # bottom in image coords
        norm_words.append((w["text"], wx0, wy0, wx1, wy1))

    rows = nms_1d([d for d in dets if d.cls == CLS_ROW], axis="y")
    cols = nms_1d([d for d in dets if d.cls == CLS_COLUMN], axis="x")
    headers = [d for d in dets if d.cls == CLS_COL_HEADER]
    spans = [d for d in dets if d.cls in (CLS_SPANNING_CELL, CLS_PROJ_ROW_HEADER)]

    if not rows or not cols:
        return "<table></table>"

    n_rows, n_cols = len(rows), len(cols)

    # Determine header rows
    header_rows: set[int] = set()
    for r_idx, r in enumerate(rows):
        rh = max(1e-6, r.y1 - r.y0)
        for h in headers:
            inter = max(0.0, min(r.y1, h.y1) - max(r.y0, h.y0))
            if inter / rh >= 0.5:
                header_rows.add(r_idx)

    # Map spanning cells onto (r0..r1, c0..c1) grid ranges
    span_rects: list[tuple[int, int, int, int, float]] = []
    for sp in sorted(spans, key=lambda b: b.score, reverse=True):
        covered_r = [
            ri for ri, r in enumerate(rows)
            if max(0.0, min(sp.y1, r.y1) - max(sp.y0, r.y0)) / max(1e-6, r.y1 - r.y0) >= 0.5
        ]
        covered_c = [
            ci for ci, c in enumerate(cols)
            if max(0.0, min(sp.x1, c.x1) - max(sp.x0, c.x0)) / max(1e-6, c.x1 - c.x0) >= 0.5
        ]
        if not covered_r or not covered_c:
            continue
        r0, r1 = min(covered_r), max(covered_r)
        c0, c1 = min(covered_c), max(covered_c)
        if r0 == r1 and c0 == c1:
            continue
        span_rects.append((r0, c0, r1, c1, sp.score))

    # Resolve non-overlapping spans
    anchor_of: dict[tuple[int, int], tuple[int, int]] = {}
    span_shape: dict[tuple[int, int], tuple[int, int]] = {}  # (r0, c0) -> (rowspan, colspan)
    for r0, c0, r1, c1, _ in span_rects:
        cells = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        if any(cell in anchor_of for cell in cells):
            continue
        for cell in cells:
            anchor_of[cell] = (r0, c0)
        span_shape[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1)

    # Compute exact bounding box for each logical cell (anchor)
    cell_boxes: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    for r in range(n_rows):
        for c in range(n_cols):
            anchor = anchor_of.get((r, c), (r, c))
            if anchor in cell_boxes:
                continue
            rs, cs = span_shape.get(anchor, (1, 1))
            ar, ac = anchor
            cx0 = cols[ac].x0
            cx1 = cols[ac + cs - 1].x1
            cy0 = rows[ar].y0
            cy1 = rows[ar + rs - 1].y1
            cell_boxes[anchor] = (cx0, cy0, cx1, cy1)

    # Snap every PDF word to best cell (max intersection-over-word-area, fallback nearest center)
    cell_words: dict[tuple[int, int], list[tuple[str, float, float, float, float]]] = {
        anchor: [] for anchor in cell_boxes
    }
    for w in norm_words:
        _, wx0, wy0, wx1, wy1 = w
        w_area = max(1e-9, (wx1 - wx0) * (wy1 - wy0))
        wcx, wcy = (wx0 + wx1) / 2.0, (wy0 + wy1) / 2.0
        best_anchor = None
        best_overlap = 0.0
        for anchor, (cx0, cy0, cx1, cy1) in cell_boxes.items():
            ix = max(0.0, min(wx1, cx1) - max(wx0, cx0))
            iy = max(0.0, min(wy1, cy1) - max(wy0, cy0))
            overlap = (ix * iy) / w_area
            if overlap > best_overlap:
                best_overlap = overlap
                best_anchor = anchor
        if best_anchor is None or best_overlap < 0.05:
            # Nearest cell center fallback
            best_dist = float("inf")
            for anchor, (cx0, cy0, cx1, cy1) in cell_boxes.items():
                dx = max(cx0 - wcx, 0.0, wcx - cx1)
                dy = max(cy0 - wcy, 0.0, wcy - cy1)
                dist = dx * dx + dy * dy
                if dist < best_dist:
                    best_dist = dist
                    best_anchor = anchor
        if best_anchor is not None:
            cell_words[best_anchor].append(w)

    # Join words within each cell in reading order (line-grouped top-down, left-right)
    def join_cell(items: list[tuple[str, float, float, float, float]]) -> str:
        if not items:
            return ""
        heights = sorted(max(1e-4, w[4] - w[2]) for w in items)
        tol = 0.6 * heights[len(heights) // 2]
        lines: list[list[tuple[str, float, float, float, float]]] = []
        for item in sorted(items, key=lambda w: ((w[2] + w[4]) / 2.0, w[1])):
            cy = (item[2] + item[4]) / 2.0
            placed = False
            for line in lines:
                lcy = sum((x[2] + x[4]) / 2.0 for x in line) / len(line)
                if abs(cy - lcy) <= tol:
                    line.append(item)
                    placed = True
                    break
            if not placed:
                lines.append([item])
        lines.sort(key=lambda ln: sum((x[2] + x[4]) / 2.0 for x in ln) / len(ln))
        parts = []
        for line in lines:
            line.sort(key=lambda w: w[1])
            parts.append(" ".join(w[0] for w in line))
        return " ".join(parts)

    # Render HTML <table>
    out = ["<table>"]
    for r in range(n_rows):
        out.append("  <tr>")
        tag = "th" if r in header_rows else "td"
        for c in range(n_cols):
            anchor = anchor_of.get((r, c), (r, c))
            if anchor != (r, c):
                continue
            rs, cs = span_shape.get(anchor, (1, 1))
            attrs = ""
            if cs > 1:
                attrs += f' colspan="{cs}"'
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            text = html.escape(join_cell(cell_words[anchor]))
            out.append(f"    <{tag}{attrs}>{text}</{tag}>")
        out.append("  </tr>")
    out.append("</table>")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    paper = argv[1]
    model_path = Path(argv[3]) if len(argv) >= 4 and argv[2] == "--model" else DEFAULT_MODEL
    if not model_path.exists():
        print(f"Model missing: {model_path}", file=sys.stderr)
        return 1

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    t_load = time.perf_counter()
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load) * 1000.0
    print(f"Loaded {model_path.name} in {load_ms:.1f} ms")

    boxes = {
        rec["index"]: rec["bbox"]
        for rec in lib.read_jsonl(lib.TABLES / "boxes.jsonl")
        if rec["paper"] == paper
    }
    crops = lib.DATA / paper / "crops"
    out_dir = lib.DATA / paper / "pred" / "tatr"
    out_dir.mkdir(parents=True, exist_ok=True)

    for index, bbox in sorted(boxes.items()):
        png_path = crops / f"{index}.png"
        words_path = crops / f"{index}.words.json"
        img = Image.open(png_path)
        words = lib.read_json(words_path)

        t0 = time.perf_counter()
        inp, meta = preprocess(img)
        logits, pred_boxes = session.run(None, {"pixel_values": inp})
        dets = decode_detections(logits, pred_boxes, meta, thresh=0.5)
        html_table = build_html_table(dets, words, bbox)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        n_rows = len(nms_1d([d for d in dets if d.cls == CLS_ROW], "y"))
        n_cols = len(nms_1d([d for d in dets if d.cls == CLS_COLUMN], "x"))
        n_spans = sum(1 for d in dets if d.cls in (CLS_SPANNING_CELL, CLS_PROJ_ROW_HEADER))
        (out_dir / f"{index}.html").write_text(html_table, encoding="utf-8")
        print(f"  table {index}: {n_rows}x{n_cols} ({n_spans} spans) in {elapsed_ms:.1f} ms")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
