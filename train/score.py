#!/usr/bin/env python3
"""Score one reply against the single row in score.jsonl.

Usage: python3 train/score.py <reply-file>

The first line of the reply must equal the case's section. The remaining lines
must contain the case's must_include string. Exit 0 on a pass and 1 on a fail.
Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CASE_PATH = Path(__file__).resolve().with_name("score.jsonl")


def load_case(path: Path = CASE_PATH) -> dict:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 1:
        raise SystemExit(f"{path} must contain exactly one score row")
    return rows[0]


def check(reply: str, case: dict) -> tuple[bool, str]:
    lines = reply.splitlines()
    if not lines:
        return False, "reply is empty"
    if lines[0] != case["section"]:
        return False, f"first line is {lines[0]!r}, expected {case['section']!r}"
    rest = "\n".join(lines[1:])
    if case["must_include"] not in rest:
        return False, f"the reply does not contain {case['must_include']!r}"
    return True, "pass"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: score.py <reply-file>", file=sys.stderr)
        return 2

    case = load_case()
    reply = Path(args[0]).read_text(encoding="utf-8")
    passed, reason = check(reply, case)
    print(("PASS: " if passed else "FAIL: ") + reason)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
