#!/usr/bin/env python3
"""Rules-only cell grid from word geometry. No model.

Usage: arm_rules.py <arxiv_id>

For every box in boxes.jsonl reads bench/data/<id>/crops/<index>.words.json
and writes bench/data/<id>/pred/rules/<index>.json as {"rows": [[cell, ...]]}.

Rows are words whose vertical centres are within half the median word height.
Columns are the merged x-ranges of all words: any ranges that overlap become
one column. No spans; this arm is the floor.
"""

import sys

import benchlib as lib


def merge_x_ranges(words: list[dict]) -> list[tuple[float, float]]:
    ranges = sorted((w["x0"], w["x1"]) for w in words)
    merged: list[list[float]] = []
    for x0, x1 in ranges:
        if merged and x0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    return [(lo, hi) for lo, hi in merged]


def rows_for(words: list[dict]) -> list[list[dict]]:
    if not words:
        return []
    height = sorted(w["y1"] - w["y0"] for w in words)[len(words) // 2]
    rows = lib.cluster_by_center(
        words, 0.5 * height, key=lambda w: (w["y0"] + w["y1"]) / 2
    )
    return [sorted(row, key=lambda w: w["x0"]) for row in rows]


def grid(words: list[dict]) -> list[list[str]]:
    columns = merge_x_ranges(words)
    out = []
    for row in rows_for(words):
        cells: list[list[str]] = [[] for _ in columns]
        for word in row:
            cx = (word["x0"] + word["x1"]) / 2
            for i, (lo, hi) in enumerate(columns):
                if lo <= cx <= hi:
                    cells[i].append(word["text"])
                    break
        out.append([" ".join(cell) for cell in cells])
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    paper = argv[1]
    boxes = [b for b in lib.read_jsonl(lib.TABLES / "boxes.jsonl") if b["paper"] == paper]
    crops = lib.DATA / paper / "crops"
    pred = lib.DATA / paper / "pred" / "rules"
    for box in boxes:
        words = lib.read_json(crops / f"{box['index']}.words.json")
        rows = grid(words)
        lib.write_json(pred / f"{box['index']}.json", {"rows": rows})
        print(f"{paper} table {box['index']}: {len(rows)} rows x {len(rows[0]) if rows else 0} cols")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
