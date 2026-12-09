#!/usr/bin/env python3
"""Build a ground-truth cell grid for every LaTeX table in an arXiv source.

Usage: latex_tables.py <arxiv_id>

Reads bench/data/<id>/src/, writes bench/data/<id>/truth.jsonl, one JSON
object per table environment in source order:

  {"index": 1, "rows": [[cell, ...], ...], "skipped": null}

A cell is {"text": str, "colspan": n?, "rowspan": n?}. A position covered by a
span is {"text": "", "span_of": [row, col]} pointing at the cell that covers
it. A table whose source contains a macro we cannot resolve is not guessed at:
it is written with "rows": [] and "skipped": "<reason>".

Row and column indexes in span_of are zero-based positions in that table.
"""

import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "data"

# Macros whose contents are text, not layout: unwrap and keep the body.
UNWRAP = ("textbf", "textit", "emph", "mathbf", "mathrm", "text")

# Citations and cross-references: drop the command and its argument. They are
# printed as markers supplied by the bibliography, not by the cell.
DROP_CALL = re.compile(r"\\(?:cite|citep|citet|ref|label)\s*(?:\[[^\]]*\]\s*)*\{[^{}]*\}")

# Commands that draw rules or add spacing. They carry no cell text, so they are
# dropped before rows and cells are split. The brief lists most of these; the
# rest of the rule/spacing family is completed here so a \rule does not hide
# the real reason a table is skipped.
LAYOUT = (
    r"\\cmidrule\s*(?:\([^)]*\))?\s*\{[^}]*\}",
    r"\\cline\s*\{[^}]*\}",
    r"\\specialrule\s*\{[^}]*\}\s*\{[^}]*\}\s*\{[^}]*\}",
    r"\\rule\s*(?:\[[^\]]*\])?\s*\{[^}]*\}\s*\{[^}]*\}",
    r"\\addlinespace\s*(?:\[[^\]]*\])?",
    r"\\vspace\s*\*?\s*\{[^}]*\}",
    r"\\hspace\s*\*?\s*\{[^}]*\}",
    r"\\(?:toprule|midrule|bottomrule|hline)\s*(?:\[[^\]]*\])?",
)

# Declarations that change font and print nothing themselves.
# LEAD: \boldmath is not in the brief's list but is the same kind of switch;
# without it the BLEU table of 1706.03762 skips on a font declaration.
FONT_SWITCHES = (
    "bf",
    "it",
    "rm",
    "sc",
    "small",
    "footnotesize",
    "scriptsize",
    "tiny",
    "boldmath",
)

CHAR_MAP = {
    r"\%": "%",
    r"\&": "&",
    r"\_": "_",
    r"\#": "#",
    r"\$": "$",
    r"\pm": "\u00b1",
    r"\times": "\u00d7",
    r"\mu": "\u03bc",
    r"\cdot": "\u00b7",
    r"\approx": "\u2248",
    r"\sim": "~",
    r"\leq": "\u2264",
    r"\geq": "\u2265",
    r"\ldots": "\u2026",
    r"\dots": "\u2026",
    r"\infty": "\u221e",
}

# Greek letters. Variant forms keep their own Unicode letter where one exists,
# so \epsilon (lunate) and \varepsilon do not collapse to the same glyph.
GREEK = {
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "epsilon": "\u03f5",
    "varepsilon": "\u03b5",
    "zeta": "\u03b6",
    "eta": "\u03b7",
    "theta": "\u03b8",
    "vartheta": "\u03d1",
    "iota": "\u03b9",
    "kappa": "\u03ba",
    "varkappa": "\u03f0",
    "lambda": "\u03bb",
    "mu": "\u03bc",
    "nu": "\u03bd",
    "xi": "\u03be",
    "omicron": "\u03bf",
    "pi": "\u03c0",
    "varpi": "\u03d6",
    "rho": "\u03c1",
    "varrho": "\u03f1",
    "sigma": "\u03c3",
    "varsigma": "\u03c2",
    "tau": "\u03c4",
    "upsilon": "\u03c5",
    "phi": "\u03d5",
    "varphi": "\u03c6",
    "chi": "\u03c7",
    "psi": "\u03c8",
    "omega": "\u03c9",
    "Gamma": "\u0393",
    "Delta": "\u0394",
    "Theta": "\u0398",
    "Lambda": "\u039b",
    "Xi": "\u039e",
    "Pi": "\u03a0",
    "Sigma": "\u03a3",
    "Upsilon": "\u03a5",
    "Phi": "\u03a6",
    "Psi": "\u03a8",
    "Omega": "\u03a9",
}
CHAR_MAP.update({"\\" + name: letter for name, letter in GREEK.items()})

# A literal \{ or \} must survive the brace strip that follows font switches.
BRACE_OPEN = "\x00open"
BRACE_CLOSE = "\x00close"


class LatexError(ValueError):
    pass


def strip_comments(text: str) -> str:
    """Drop % to end of line, but not \\%."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == "%":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _skip_optional(s: str, i: int) -> int:
    """Index after [] groups and whitespace at i (i itself when there are none)."""
    while True:
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s) and s[i] == "[":
            depth = 0
            while i < len(s):
                if s[i] == "[":
                    depth += 1
                elif s[i] == "]":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            else:
                raise LatexError("unbalanced optional argument")
            continue
        return i


def read_group(s: str, i: int) -> tuple[str, int]:
    """Read one [...]*-prefixed {...} group at or after i. Returns (body, end)."""
    i = _skip_optional(s, i)
    if i >= len(s) or s[i] != "{":
        raise LatexError(f"expected '{{' at {i}: {s[i:i + 20]!r}")
    depth = 0
    start = i + 1
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    raise LatexError("unbalanced braces")


def _command_at(s: str, i: int, name: str) -> bool:
    if not s.startswith("\\" + name, i):
        return False
    end = i + 1 + len(name)
    return end >= len(s) or not s[end].isalpha()


def unwrap_inline(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        unwrapped = False
        for name in UNWRAP:
            if not _command_at(s, i, name):
                continue
            try:
                body, end = read_group(s, i + 1 + len(name))
            except LatexError:
                continue
            out.append(unwrap_inline(body))
            i = end
            unwrapped = True
            break
        if not unwrapped:
            out.append(s[i])
            i += 1
    return "".join(out)


def unwrap_scripts(s: str) -> str:
    """Keep ^{..} and _{..} contents, drop the marker and the braces.

    A bare marker (d_k, 10^20) is dropped too, keeping the next character, so
    the two spellings of a subscript agree.
    """
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in "^_" and i + 1 < len(s):
            if s[i + 1] == "{":
                try:
                    body, end = read_group(s, i + 1)
                except LatexError:
                    out.append(ch)
                    i += 1
                    continue
                out.append(unwrap_scripts(body))
                i = end
                continue
            i += 1  # keep the character after the marker
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_font_switches(s: str) -> str:
    changed = True
    while changed:
        changed = False
        for name in FONT_SWITCHES:
            marker = "\\" + name
            idx = s.find(marker)
            while idx != -1:
                if _command_at(s, idx, name):
                    s = s[:idx] + s[idx + len(marker) :]
                    changed = True
                    break
                idx = s.find(marker, idx + 1)
    return s


def user_macros(preamble: str) -> dict[str, str]:
    """No-argument \\newcommand and \\def bodies, in definition order."""
    defs: dict[str, str] = {}
    pos = 0
    pattern = re.compile(r"\\(?:newcommand\*?|def)\s*")
    while True:
        m = pattern.search(preamble, pos)
        if m is None:
            return defs
        pos = m.end()
        try:
            if m.group(0).startswith("\\def"):
                name_match = re.match(r"\s*\\([A-Za-z]+)\s*", preamble[pos:])
                if name_match is None:
                    continue
                name = name_match.group(1)
                body, pos = read_group(preamble, pos + name_match.end())
            else:
                name_group, pos = read_group(preamble, pos)
                name = name_group.strip()
                if not name.startswith("\\"):
                    continue
                name = name[1:]
                # An argument count means it is not a no-argument macro.
                look = pos
                while look < len(preamble) and preamble[look].isspace():
                    look += 1
                if look < len(preamble) and preamble[look] == "[":
                    continue
                body, pos = read_group(preamble, pos)
        except LatexError:
            continue
        if re.fullmatch(r"[A-Za-z]+", name):
            defs[name] = body
    return defs


def expand_user_macros(text: str, defs: dict[str, str]) -> str:
    for name, body in defs.items():
        text = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda _m, b=body: b, text)
    return text


def clean_cell(raw: str) -> tuple[str, str | None]:
    """Return (text, unknown macro). Macro is like '\\\\cdot' when unresolved."""
    text = DROP_CALL.sub("", raw)
    text = unwrap_inline(text)
    text = strip_font_switches(text)
    text = text.replace(r"\{", BRACE_OPEN).replace(r"\}", BRACE_CLOSE)
    # LaTeX ~ is a tie (a space), so it goes before \sim is mapped to "~".
    text = text.replace("~", " ")
    for src, dst in CHAR_MAP.items():
        text = text.replace(src, dst)
    text = text.replace("--", "\u2013").replace("$", "")
    # Look for unresolved macros before ^{..}/_{..} are unpacked, or a macro
    # directly followed by a script would be reported with the script glued on.
    macro = re.search(r"\\(?:[A-Za-z]+|.)", text)
    if macro:
        return text, macro.group(0)
    text = unwrap_scripts(text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace(BRACE_OPEN, "{").replace(BRACE_CLOSE, "}")
    return re.sub(r"\s+", " ", text).strip(), None


def drop_layout(text: str) -> str:
    for pattern in LAYOUT:
        text = re.sub(pattern, " ", text)
    return text


def split_rows(body: str) -> list[str]:
    return re.split(r"\\\\\s*(?:\[[^\]]*\])?", body)


def split_cells(row: str) -> list[str]:
    return re.split(r"(?<!\\)&", row)


def split_spans(cell: str) -> tuple[str, int, int]:
    """Replace \\multicolumn{n}{..}{x} / \\multirow{n}{..}{x} with x.

    Returns (text, colspan, rowspan).
    """
    colspan = rowspan = 1
    out = []
    i = 0
    while i < len(cell):
        if _command_at(cell, i, "multicolumn"):
            n, j = read_group(cell, i + len("\\multicolumn"))
            _, j = read_group(cell, j)  # alignment
            body, j = read_group(cell, j)
            colspan = int(n)
            out.append(body)
            i = j
        elif _command_at(cell, i, "multirow"):
            n, j = read_group(cell, i + len("\\multirow"))
            _, j = read_group(cell, j)  # width
            body, j = read_group(cell, j)
            rowspan = int(n)
            out.append(body)
            i = j
        else:
            out.append(cell[i])
            i += 1
    return "".join(out), colspan, rowspan


def build_grid(tabular_body: str) -> tuple[list[list[dict]], str | None]:
    body = drop_layout(tabular_body)
    placed: dict[tuple[int, int], dict] = {}
    taken: set[tuple[int, int]] = set()
    n_rows = 0
    for row in split_rows(body):
        if not row.strip():
            continue
        cells = split_cells(row)
        if len(cells) == 1 and not cells[0].strip():
            continue
        r = n_rows
        n_rows += 1
        c = 0
        for raw in cells:
            text, colspan, rowspan, macro = _cell(raw.strip())
            if macro:
                return [], f"unknown macro {macro}"
            if (r, c) in taken:
                # An explicit empty cell under a \multirow: the span owns the
                # position. Keep the placeholder, advance past the span.
                c += colspan
                continue
            placed[(r, c)] = {"text": text}
            if colspan > 1:
                placed[(r, c)]["colspan"] = colspan
            if rowspan > 1:
                placed[(r, c)]["rowspan"] = rowspan
            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr or dc:
                        taken.add((r + dr, c + dc))
                        placed[(r + dr, c + dc)] = {"text": "", "span_of": [r, c]}
            c += colspan
    if not placed:
        return [], "empty tabular"
    width = max(c for _, c in placed) + 1
    rows = [[placed.get((r, c), {"text": ""}) for c in range(width)] for r in range(n_rows)]
    return rows, None


def _cell(raw: str) -> tuple[str, int, int, str | None]:
    spanned, colspan, rowspan = split_spans(raw)
    text, macro = clean_cell(spanned)
    return text, colspan, rowspan, macro


def find_env(text: str, names: tuple[str, ...], start: int):
    """Find the first \\begin{name} at/after start. Returns (name, body, end)."""
    best = None
    for name in names:
        m = re.compile(r"\\begin\{" + re.escape(name) + r"\}").search(text, start)
        if m and (best is None or m.start() < best[0].start()):
            best = (m, name)
    if best is None:
        return None
    m, name = best
    end = re.compile(r"\\end\{" + re.escape(name) + r"\}").search(text, m.end())
    if end is None:
        raise LatexError(f"unclosed {name}")
    return name, text[m.end() : end.start()], end.end()


def tabular_body(table_body: str) -> str | None:
    found = find_env(table_body, ("tabular", "tabular*", "tabularx"), 0)
    if found is None:
        return None
    _, body, _ = found
    i = _skip_optional(body, 0)
    if i < len(body) and body[i] == "{":
        _, i = read_group(body, i)  # column spec
        j = _skip_optional(body, i)
        if j < len(body) and body[j] == "{":
            _, i = read_group(body, j)  # width of tabular*/tabularx
    return body[i:]


def table_environments(text: str):
    pattern = re.compile(r"\\begin\{(table\*?)\}")
    pos = 0
    while True:
        m = pattern.search(text, pos)
        if m is None:
            return
        end = re.compile(r"\\end\{" + re.escape(m.group(1)) + r"\}").search(text, m.end())
        if end is None:
            raise LatexError(f"unclosed {m.group(1)}")
        yield text[m.end() : end.start()]
        pos = end.end()


def main_tex(root: Path) -> Path:
    candidates = sorted(root.rglob("*.tex"))
    with_doc = [p for p in candidates if "\\documentclass" in p.read_text(errors="ignore")]
    if not with_doc:
        raise LatexError(f"no .tex with \\documentclass under {root}")
    for p in with_doc:
        if "\\begin{document}" in p.read_text(errors="ignore"):
            return p
    return with_doc[0]


def expand_inputs(path: Path, root: Path, seen: tuple[Path, ...] = ()) -> str:
    text = strip_comments(path.read_text(errors="ignore"))
    if path in seen:
        return text
    out = []
    pos = 0
    for m in re.finditer(r"\\(?:input|include)\{([^}]*)\}", text):
        out.append(text[pos : m.start()])
        name = m.group(1).strip()
        target = None
        for base in (path.parent, root):
            for suffix in ("", ".tex"):
                cand = base / (name + suffix)
                if cand.is_file():
                    target = cand
                    break
            if target:
                break
        if target:
            out.append(expand_inputs(target, root, seen + (path,)))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def parse_tables(source: str) -> list[dict]:
    """Parse every table environment in one LaTeX document, in source order."""
    preamble_end = source.find("\\begin{document}")
    preamble = strip_comments(source[:preamble_end] if preamble_end != -1 else source)
    text = expand_user_macros(strip_comments(source), user_macros(preamble))
    records = []
    for index, body in enumerate(table_environments(text), start=1):
        tab = tabular_body(body)
        if tab is None:
            records.append({"index": index, "rows": [], "skipped": "no tabular"})
            continue
        rows, reason = build_grid(tab)
        records.append({"index": index, "rows": rows, "skipped": reason})
    return records


def build_truth(arxiv_id: str) -> list[dict]:
    root = SRC / arxiv_id / "src"
    main = main_tex(root)
    return parse_tables(expand_inputs(main, root))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    arxiv_id = argv[1]
    records = build_truth(arxiv_id)
    out = SRC / arxiv_id / "truth.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for rec in records:
        if rec["skipped"]:
            print(f"table {rec['index']}: skipped ({rec['skipped']})")
        else:
            print(f"table {rec['index']}: {len(rec['rows'])} rows x {len(rec['rows'][0])} cols")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
