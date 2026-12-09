"""Shared helpers for the table bench.

Everything here is standard library plus pypdfium2. The PDF helpers work in
PDF canvas units ("points", 1/72 in) with the origin at the bottom-left, as
PDFium reports them.
"""

import json
import re
import struct
import unicodedata
import zlib
from dataclasses import dataclass
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
DATA = BENCH / "data"
TABLES = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Char:
    index: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def is_space(self) -> bool:
        return self.text.isspace()

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def as_json(self) -> dict:
        return {"text": self.text, "x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}


def page_chars(page) -> list[Char]:
    """Every character on the page, in PDFium's char order."""
    textpage = page.get_textpage()
    chars = []
    try:
        for i in range(textpage.count_chars()):
            try:
                text = textpage.get_text_range(i, 1)
            except IndexError:
                continue
            if not text:
                continue
            x0, y0, x1, y1 = (round(v, 3) for v in textpage.get_charbox(i))
            chars.append(Char(i, text, x0, y0, x1, y1))
    finally:
        textpage.close()
    return chars


def median_height(chars: list[Char]) -> float:
    heights = sorted(c.y1 - c.y0 for c in chars if not c.is_space)
    if not heights:
        return 0.0
    return heights[len(heights) // 2]


def cluster_by_center(items, tolerance: float, key=lambda item: item.cy):
    """Group items by descending vertical centre, within tolerance of the mean."""
    groups: list[list] = []
    for item in sorted(items, key=lambda item: -key(item)):
        if groups:
            last = groups[-1]
            mean = sum(key(c) for c in last) / len(last)
            if abs(key(item) - mean) <= tolerance:
                last.append(item)
                continue
        groups.append([item])
    return groups


def cluster_lines(chars: list[Char]) -> list[list[Char]]:
    """Group characters into text lines by their bottom edge.

    y0 is the baseline for a glyph without a descender, about 2 pt lower for
    one with a descender, about 3.5 pt higher for a superscript and lower for a
    subscript. A tolerance just under one line pitch keeps all of those on
    their own line and still separates two lines of one table cell.

    Box-overlap grouping cannot do this: a tall parenthesis or a vertically
    centred \\multirow label in one cell overlaps a short period belonging to
    the row above, and the two lines fuse. That split 5.00 into 5 + 00 and
    merged the two-line header params / x10^6 into one word.
    """
    tolerance = 0.9 * median_height(chars)
    groups: list[list[Char]] = []
    means: list[float] = []
    for ch in sorted(chars, key=lambda c: (-c.y0, c.x0)):
        best = None
        for idx in range(max(0, len(groups) - 3), len(groups)):
            delta = abs(ch.y0 - means[idx])
            if delta <= tolerance and (best is None or delta < best[1]):
                best = (idx, delta)
        if best is None:
            groups.append([ch])
            means.append(ch.y0)
            continue
        idx = best[0]
        groups[idx].append(ch)
        means[idx] += (ch.y0 - means[idx]) / len(groups[idx])
    return groups


def _split_line(line: list[Char], gap_limit: float) -> list[Word]:
    words = []
    run: list[Char] = []
    for ch in sorted(line, key=lambda c: c.x0):
        if ch.is_space:
            split = True
        else:
            split = bool(run) and ch.x0 - run[-1].x1 > gap_limit
        if split and run:
            words.append(_join(run))
            run = []
        if not ch.is_space:
            run.append(ch)
    if run:
        words.append(_join(run))
    return words


def _merge_adjacent(words: list[Word], vertical: float, gap_limit: float) -> list[Word]:
    """Join a raised or lowered run to the word it sits against.

    Line grouping cannot always keep a superscript with its base: in the header
    of 1706.03762's third table, a vertically centred multirow label sits
    between them and pulls the raised "6" onto its own line. Two words that are
    within gap_limit horizontally and ``vertical`` vertically are one token —
    on a single line they would already be one word.
    """
    merged: list[Word] = []
    for word in sorted(words, key=lambda w: w.x0):
        target = None
        for candidate in reversed(merged[-6:]):
            if abs(candidate.y0 - word.y0) > vertical:
                continue
            gap = max(candidate.x0 - word.x1, word.x0 - candidate.x1, 0.0)
            if gap <= gap_limit:
                target = candidate
                break
        if target is None:
            merged.append(word)
            continue
        left, right = sorted((target, word), key=lambda w: w.x0)
        merged[merged.index(target)] = Word(
            text=left.text + right.text,
            x0=left.x0,
            y0=min(target.y0, word.y0),
            x1=max(target.x1, word.x1),
            y1=max(target.y1, word.y1),
        )
    return merged


def words_on_page(chars: list[Char]) -> list[Word]:
    """Words in reading order (lines top-down, words left-right).

    A word is a run of characters with no whitespace between them on one line.
    Whitespace glyphs in these PDFs carry a zero-height box on the baseline,
    so they are attached to the line whose vertical span contains them rather
    than grouped like the visible glyphs.

    Some table bodies carry no space glyphs at all, only position, so a run is
    also broken where the gap exceeds half the median glyph height. That is
    the same threshold the row grouping uses, and it sits in the empty band
    between letter kerning (<1.5 pt here) and an interword space (>=3 pt).
    """
    gap_limit = 0.5 * median_height(chars)
    lines = cluster_lines([c for c in chars if not c.is_space])
    for space in (c for c in chars if c.is_space):
        best_line, best_gap = None, None
        for line in lines:
            y0 = min(c.y0 for c in line)
            y1 = max(c.y1 for c in line)
            if y0 - 1.0 <= space.cy <= y1 + 1.0:
                gap = abs((y0 + y1) / 2 - space.cy)
                if best_gap is None or gap < best_gap:
                    best_line, best_gap = line, gap
        if best_line is not None:
            best_line.append(space)

    words = []
    for line in lines:
        words.extend(_split_line(line, gap_limit))
    return _merge_adjacent(words, 0.9 * median_height(chars), gap_limit)


def _join(run: list[Char]) -> Word:
    return Word(
        text="".join(c.text for c in run),
        x0=min(c.x0 for c in run),
        y0=min(c.y0 for c in run),
        x1=max(c.x1 for c in run),
        y1=max(c.y1 for c in run),
    )


def lines_on_page(chars: list[Char]) -> list[Word]:
    """One box per text line, for picking crop boxes by hand."""
    gap_limit = 0.5 * median_height(chars)
    lines = []
    for line in cluster_lines([c for c in chars if not c.is_space]):
        pieces = _split_line(line, gap_limit)
        if not pieces:
            continue
        lines.append(
            Word(
                text=" ".join(p.text for p in pieces),
                x0=min(p.x0 for p in pieces),
                y0=min(p.y0 for p in pieces),
                x1=max(p.x1 for p in pieces),
                y1=max(p.y1 for p in pieces),
            )
        )
    return lines


def inside(word: Word, bbox, slack: float = 0.0) -> bool:
    x0, y0, x1, y1 = bbox
    return (
        x0 - slack <= word.cx <= x1 + slack
        and y0 - slack <= word.cy <= y1 + slack
    )


def normalize(text: str) -> str:
    """NFKC, minus sign to ASCII, drop TeX markers, collapse whitespace.

    NFKC already turns 10⁶ into 106; dropping ^ _ { } makes 10^6 and 10^{6}
    the same token as well, and U+2212 becomes '-' so a LaTeX -0.5 and a PDF
    minus 0.5 compare equal.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2212", "-")
    for marker in "^_{}":
        text = text.replace(marker, "")
    return re.sub(r"\s+", " ", text).strip()


NUMBER_RE = re.compile(r"[-+\u2212]?\d+(?:[.,]\d+)*%?")


def numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(normalize(text))


def write_png(path: Path, bitmap) -> None:
    """Write a PDFium bitmap as an 8-bit RGB PNG.

    The bitmap must be BGR with rev_byteorder=True, i.e. RGB bytes, so this
    needs nothing beyond zlib and struct. Each scanline gets a 0 filter byte.
    """
    width, height, stride = bitmap.width, bitmap.height, bitmap.stride
    buf = bytes(bitmap.buffer)
    if stride < width * 3 or len(buf) < stride * height:
        raise ValueError(f"unexpected bitmap layout: {width}x{height} stride {stride}")
    raw = b"".join(
        b"\x00" + buf[y * stride : y * stride + width * 3] for y in range(height)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
