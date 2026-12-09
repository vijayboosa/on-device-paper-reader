#!/usr/bin/env python3
"""Multi-paper table extraction ablation: geometric rules vs. TATR v1.1 INT8 + PDF word snap.

Reuses bench/tables modules directly so all metrics follow score.py's exact definitions.
Outputs results to bench/eval/results/table_ablation.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "bench" / "tables"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_OUT = RESULTS_DIR / "eval_out"
sys.path.insert(0, str(TABLES_DIR))

import onnxruntime as ort
import pypdfium2 as pdfium
from PIL import Image

import arm_rules
import arm_tatr
import benchlib as lib
import crop
import score

PAPERS = ["1706.03762", "1512.03385", "1810.04805"]


def _truth_tokens(record: dict) -> Counter:
    c: Counter = Counter()
    for text in score.cell_texts(record["rows"]):
        norm = lib.normalize(text)
        for tok in norm.split():
            if len(tok) >= 2:
                c[tok] += 1
        for num in lib.numbers(text):
            c[num] += 2  # weight numbers higher for precise table disambiguation
    return c


def _crop_tokens(words: list[dict]) -> Counter:
    c: Counter = Counter()
    for w in words:
        norm = lib.normalize(w["text"])
        for tok in norm.split():
            if len(tok) >= 2:
                c[tok] += 1
        for num in lib.numbers(w["text"]):
            c[num] += 2
    return c


def match_truth_to_detected_boxes(paper: str) -> list[tuple[dict, dict, float]]:
    """Returns list of (truth_record, box_dict, token_overlap_recall) for a paper."""
    truth_records = [r for r in lib.read_jsonl(lib.DATA / paper / "truth.jsonl") if not r.get("skipped") and r.get("rows")]

    # Use pre-verified ground-truth boxes.jsonl when available for this paper
    known_boxes = {
        b["index"]: b for b in lib.read_jsonl(TABLES_DIR / "boxes.jsonl") if b["paper"] == paper
    }
    if len(known_boxes) == len(truth_records) and known_boxes:
        return [(t, known_boxes[t["index"]], 1.0) for t in truth_records]

    det_path = EVAL_OUT / paper / "detected_tables.jsonl"
    if not det_path.is_file():
        return []
    dets = lib.read_jsonl(det_path)
    if not dets:
        return []

    pdf = pdfium.PdfDocument(lib.DATA / paper / "paper.pdf")
    try:
        det_word_tokens: list[Counter] = []
        for d in dets:
            page = pdf[d["page"] - 1]
            bbox = tuple(d["bbox"])
            words = [w.as_json() for w in lib.words_on_page(lib.page_chars(page)) if lib.inside(w, bbox)]
            det_word_tokens.append(_crop_tokens(words))
    finally:
        pdf.close()

    matched: list[tuple[dict, dict, float]] = []
    used_det: set[int] = set()
    for t in truth_records:
        t_tok = _truth_tokens(t)
        total_w = max(1, sum(t_tok.values()))
        best_idx = -1
        best_score = -1.0
        for idx, d_tok in enumerate(det_word_tokens):
            if idx in used_det:
                continue
            overlap = sum((t_tok & d_tok).values()) / total_w
            if overlap > best_score:
                best_score = overlap
                best_idx = idx
        if best_idx >= 0 and best_score >= 0.45:
            used_det.add(best_idx)
            det = dets[best_idx]
            box = {
                "paper": paper,
                "index": t["index"],
                "page": det["page"],
                "bbox": det["bbox"],
                "by": "eval01_detector",
                "overlap": round(best_score, 3),
            }
            matched.append((t, box, best_score))
        else:
            print(f"  [WARN] {paper} truth table {t['index']} had no high-overlap crop (best={best_score:.3f}); skipped")
    return matched


def main() -> int:
    model_path = arm_tatr.DEFAULT_MODEL
    if not model_path.is_file():
        print(f"Error: TATR model missing at {model_path}", file=sys.stderr)
        return 1

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    report: dict = {"papers": {}, "aggregate": {}}
    all_rules: list[dict] = []
    all_tatr: list[dict] = []

    for paper in PAPERS:
        pairs = match_truth_to_detected_boxes(paper)
        if not pairs:
            continue
        boxes = [b for _, b, _ in pairs]
        crop.crop_paper(paper, boxes)

        crops_dir = lib.DATA / paper / "crops"
        paper_rows = []
        for truth_rec, box, overlap in pairs:
            idx = truth_rec["index"]
            words = lib.read_json(crops_dir / f"{idx}.words.json")
            img = Image.open(crops_dir / f"{idx}.png")
            truth_grid = score.expand_spans(truth_rec["rows"])
            t_cells = score.cell_texts(truth_rec["rows"])

            # Arm 1: Geometric rules
            t0 = time.perf_counter()
            r_grid = arm_rules.grid(words)
            r_ms = (time.perf_counter() - t0) * 1000.0
            r_metrics = score.metrics(truth_grid, r_grid, words, truth_cells=t_cells)
            r_metrics["ms"] = round(r_ms, 2)

            # Arm 2: TATR v1.1 INT8 + PDF word snap
            t1 = time.perf_counter()
            inp, meta = arm_tatr.preprocess(img)
            logits, pred_boxes = session.run(None, {"pixel_values": inp})
            dets = arm_tatr.decode_detections(logits, pred_boxes, meta, thresh=0.5)
            html_str = arm_tatr.build_html_table(dets, words, box["bbox"])
            t_ms = (time.perf_counter() - t1) * 1000.0
            t_grid, t_pred_cells = score.parse_html_table(html_str)
            t_metrics = score.metrics(truth_grid, t_grid, words, truth_cells=t_cells, pred_cells=t_pred_cells)
            t_metrics["ms"] = round(t_ms, 2)

            all_rules.append(r_metrics)
            all_tatr.append(t_metrics)
            paper_rows.append({
                "table_index": idx,
                "page": box["page"],
                "overlap": round(overlap, 3),
                "truth_shape": [len(truth_grid), len(truth_grid[0]) if truth_grid else 0],
                "rules": r_metrics,
                "tatr": t_metrics,
            })

        def avg_arm(rows: list[dict], arm: str) -> dict:
            n = len(rows)
            return {
                "tables": n,
                "shape_match": round(sum(r[arm]["shape"] for r in rows) / n, 3),
                "cell_acc": round(sum(r[arm]["cell_acc"] for r in rows) / n, 3),
                "num_recall": round(sum(r[arm]["num_recall"] for r in rows) / n, 3),
                "num_invented": int(sum(r[arm]["num_invented"] for r in rows)),
                "avg_ms": round(sum(r[arm]["ms"] for r in rows) / n, 1),
            }

        report["papers"][paper] = {
            "tables": paper_rows,
            "rules_mean": avg_arm(paper_rows, "rules"),
            "tatr_mean": avg_arm(paper_rows, "tatr"),
        }

    def agg(items: list[dict]) -> dict:
        n = len(items)
        return {
            "tables": n,
            "shape_match": round(sum(x["shape"] for x in items) / n, 3) if n else 0.0,
            "cell_acc": round(sum(x["cell_acc"] for x in items) / n, 3) if n else 0.0,
            "num_recall": round(sum(x["num_recall"] for x in items) / n, 3) if n else 0.0,
            "num_invented": int(sum(x["num_invented"] for x in items)),
            "avg_ms": round(sum(x["ms"] for x in items) / n, 1) if n else 0.0,
        }

    report["aggregate"] = {
        "rules": agg(all_rules),
        "tatr": agg(all_tatr),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "table_ablation.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== MULTI-PAPER TABLE EXTRACTION ABLATION ===")
    print(json.dumps({"papers": {k: {"rules": v["rules_mean"], "tatr": v["tatr_mean"]} for k, v in report["papers"].items()}, "aggregate": report["aggregate"]}, indent=2))
    print(f"\nSaved full results to {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
