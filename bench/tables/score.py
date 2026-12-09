#!/usr/bin/env python3
"""Score one arm's table predictions against the LaTeX ground truth.

Usage: score.py <arxiv_id> <arm>

Reads bench/data/<id>/truth.jsonl and the arm's predictions from
bench/data/<id>/pred/<arm>/<index>.json | .md | .html, then prints one row per
table and a mean row.

Metrics:
  shape        1 when row and column counts both match, else 0
  cell_acc     share of truth cells whose text equals the predicted cell at the
               same position. Spans are expanded first: every position a
               \\multicolumn or \\multirow covers takes the covering cell's text
  num_recall   share of truth number tokens found in the prediction (multisets)
  num_invented predicted number tokens that do not occur in the crop's words

Both number metrics count a cell's text once, however many grid positions a
colspan or rowspan covers. Only cell_acc uses the expanded grid.
"""

import collections
import html.parser
import json
import re
import sys
from pathlib import Path

import benchlib as lib

CELL_SEP = "\x01"


def expand_spans(rows: list[list[dict]]) -> list[list[str]]:
    grid = [[cell["text"] for cell in row] for row in rows]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if "span_of" in cell:
                ar, ac = cell["span_of"]
                grid[r][c] = rows[ar][ac]["text"]
    return grid


def parse_markdown(text: str) -> list[list[str]]:
    """First markdown table in the text, separator line removed."""
    block: list[str] = []
    best: list[str] = []
    for line in text.splitlines() + [""]:
        if "|" in line and line.strip():
            block.append(line.strip())
            continue
        if len(block) > len(best):
            best = block
        block = []
    rows = []
    for line in best:
        line = line.replace(r"\|", CELL_SEP)
        if re.fullmatch(r"\|?[\s:|-]+\|?", line) and "-" in line:
            continue
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        cells = [cell.replace(CELL_SEP, "|").strip() for cell in line.split("|")]
        rows.append(cells)
    return rows


class _TableParser(html.parser.HTMLParser):
    """First table in the HTML, with colspan/rowspan placed and expanded."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.cells: list[tuple[int, int, int, int, str]] = []
        self._occupied: set[tuple[int, int]] = set()
        self._row = -1
        self._col = 0
        self._cell: list[str] | None = None
        self._span = (1, 1)
        self.done = False

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "table" and self._row >= 0:
            self.done = True
        elif tag == "tr":
            self._row += 1
            self._col = 0
        elif tag in ("td", "th"):
            if self._row < 0:
                self._row = 0
            self._cell = []
            attrs = dict(attrs)
            self._span = (int(attrs.get("colspan") or 1), int(attrs.get("rowspan") or 1))

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if self.done:
            return
        if tag in ("td", "th") and self._cell is not None:
            colspan, rowspan = self._span
            col = self._col
            while (self._row, col) in self._occupied:
                col += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    self._occupied.add((self._row + dr, col + dc))
            self.cells.append((self._row, col, colspan, rowspan, "".join(self._cell).strip()))
            self._col = col + colspan
            self._cell = None
        elif tag == "table":
            self.done = True

    def grid(self) -> list[list[str]]:
        if not self.cells:
            return []
        n_rows = max(r + rs for r, _, _, rs, _ in self.cells)
        n_cols = max(c + cs for _, c, cs, _, _ in self.cells)
        grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
        for r, c, colspan, rowspan, text in self.cells:
            for dr in range(rowspan):
                for dc in range(colspan):
                    grid[r + dr][c + dc] = text
        return grid


def parse_html(text: str) -> list[list[str]]:
    """First table in the HTML, spans expanded for cell comparison."""
    return parse_html_table(text)[0]


def parse_html_table(text: str) -> tuple[list[list[str]], list[str]]:
    """First table as (expanded grid, cells as authored).

    The grid repeats a spanning cell's text over every position it covers, the
    same way the truth expands spans. The cell list keeps each <td> once, so a
    merged cell cannot inflate a number count.
    """
    parser = _TableParser()
    parser.feed(text)
    return parser.grid(), [text for _, _, _, _, text in parser.cells]


def load_prediction(path: Path) -> tuple[list[list[str]], list[str]] | None:
    for suffix, parse in ((".json", None), (".md", parse_markdown), (".html", parse_html_table)):
        candidate = path.with_suffix(suffix)
        if not candidate.exists():
            continue
        text = candidate.read_text(encoding="utf-8")
        if parse is None:
            payload = json.loads(text)
            rows = payload["rows"] if isinstance(payload, dict) else payload
            return rows, [cell for row in rows for cell in row]
        if suffix == ".md":
            rows = parse_markdown(text)
            return rows, [cell for row in rows for cell in row]
        return parse_html_table(text)
    return None


def rectangular(rows: list[list[str]]) -> list[list[str]]:
    width = max((len(row) for row in rows), default=0)
    return [row + [""] * (width - len(row)) for row in rows]


def cell_texts(rows: list[list[dict]]) -> list[str]:
    """Truth cell texts, once each: positions covered by a span are skipped."""
    return [cell["text"] for row in rows for cell in row if "span_of" not in cell]


def numbers_from(cells) -> collections.Counter:
    counter = collections.Counter()
    for cell in cells:
        counter.update(lib.numbers(cell))
    return counter


def metrics(
    truth: list[list[str]],
    pred: list[list[str]],
    words: list[dict],
    truth_cells=None,
    pred_cells=None,
) -> dict:
    """Score one table.

    truth/pred are the rectangular grids cell_acc compares. truth_cells and
    pred_cells are the texts as authored, used for the number metrics so a
    merged cell is counted once, not once per position it covers. They default
    to the grid cells.
    """
    truth = [[lib.normalize(c) for c in row] for row in truth]
    pred = [[lib.normalize(c) for c in row] for row in rectangular(pred)] if pred else []
    t_rows, t_cols = len(truth), max((len(r) for r in truth), default=0)
    p_rows, p_cols = len(pred), max((len(r) for r in pred), default=0)

    matched = 0
    for r in range(t_rows):
        for c in range(t_cols):
            if r < p_rows and c < len(pred[r]) and pred[r][c] == truth[r][c]:
                matched += 1
    cell_acc = matched / (t_rows * t_cols) if t_rows and t_cols else 0.0

    if truth_cells is None:
        truth_cells = [cell for row in truth for cell in row]
    if pred_cells is None:
        pred_cells = [cell for row in pred for cell in row]
    truth_numbers = numbers_from(truth_cells)
    pred_numbers = numbers_from(pred_cells)
    total_truth = sum(truth_numbers.values())
    num_recall = (
        sum((truth_numbers & pred_numbers).values()) / total_truth if total_truth else 1.0
    )
    crop_numbers = numbers_from(word["text"] for word in words)
    num_invented = sum((pred_numbers - crop_numbers).values())

    return {
        "shape": 1.0 if (t_rows, t_cols) == (p_rows, p_cols) else 0.0,
        "cell_acc": cell_acc,
        "num_recall": num_recall,
        "num_invented": float(num_invented),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    paper, arm = argv[1], argv[2]
    truth_path = lib.DATA / paper / "truth.jsonl"
    pred_dir = lib.DATA / paper / "pred" / arm
    crops = lib.DATA / paper / "crops"

    totals = collections.defaultdict(float)
    scored = 0
    print(f"{'table':>5}  {'shape':>5}  {'cell_acc':>8}  {'num_recall':>10}  {'num_invented':>12}")
    for record in lib.read_jsonl(truth_path):
        index = record["index"]
        if record["skipped"]:
            print(f"{index:>5}  skipped: {record['skipped']}")
            continue
        pred = load_prediction(pred_dir / str(index))
        words_path = crops / f"{index}.words.json"
        if not words_path.exists():
            raise FileNotFoundError(f"{words_path} missing; run crop.py first")
        words = lib.read_json(words_path)
        if pred is None:
            print(f"{index:>5}  no prediction in {pred_dir}")
            pred = ([], [])
        pred_rows, pred_cells = pred
        m = metrics(
            expand_spans(record["rows"]),
            pred_rows,
            words,
            truth_cells=cell_texts(record["rows"]),
            pred_cells=pred_cells,
        )
        print(
            f"{index:>5}  {m['shape']:5.2f}  {m['cell_acc']:8.3f}  "
            f"{m['num_recall']:10.3f}  {int(m['num_invented']):12d}"
        )
        for key, value in m.items():
            totals[key] += value
        scored += 1

    if scored:
        print(
            f"{'mean':>5}  {totals['shape'] / scored:5.2f}  "
            f"{totals['cell_acc'] / scored:8.3f}  "
            f"{totals['num_recall'] / scored:10.3f}  "
            f"{totals['num_invented'] / scored:12.1f}"
        )
    else:
        print("mean: no scored tables")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
