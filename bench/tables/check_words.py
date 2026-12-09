#!/usr/bin/env python3
"""Check that every truth number token exists in its crop's words.

Usage: check_words.py <arxiv_id>

For each scored table, prints the truth number tokens (cell texts, one per
source cell, normalized) that are missing from that crop's words.json, as a
multiset. Silent and exit 0 when every table is complete; exit 1 otherwise.

A missing token is a word-builder problem: either the crop really does not
show that number, or benchlib cut it up. Investigate before trusting a score.
"""

import sys

import benchlib as lib
import score


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    paper = argv[1]
    truth_path = lib.DATA / paper / "truth.jsonl"
    crops = lib.DATA / paper / "crops"
    missing_total = 0
    for record in lib.read_jsonl(truth_path):
        index = record["index"]
        if record["skipped"]:
            continue
        words_path = crops / f"{index}.words.json"
        if not words_path.exists():
            print(f"table {index}: no {words_path}; run crop.py first", file=sys.stderr)
            return 2
        words = lib.read_json(words_path)
        truth_numbers = score.numbers_from(score.cell_texts(record["rows"]))
        crop_numbers = score.numbers_from(word["text"] for word in words)
        missing = truth_numbers - crop_numbers
        if not missing:
            continue
        tokens = sorted(missing.elements())
        missing_total += len(tokens)
        print(f"table {index}: missing {len(tokens)}: {', '.join(tokens)}")
    return 1 if missing_total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
