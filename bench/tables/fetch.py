#!/usr/bin/env python3
"""Download a paper's PDF and its arXiv e-print source.

Usage: fetch.py <arxiv_id> [...]

Writes:
  bench/data/<id>/paper.pdf      the PDF, as served by arxiv.org/pdf/<id>
  bench/data/<id>/src.eprint.gz  the raw e-print, kept so a rerun costs no download
  bench/data/<id>/src/           the unpacked source tree

The e-print is a gzipped tar for most papers and a single gzipped .tex for
some older ones; both are handled.
"""

import gzip
import io
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
USER_AGENT = "table-bench/0.1"
DELAY_S = 3.0


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _extract(raw: bytes, dest: Path) -> None:
    if tarfile.is_tarfile(io.BytesIO(raw)):
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            members = []
            for m in tar.getmembers():
                name = m.name
                # arXiv tarballs sometimes carry ./ or an absolute-looking prefix.
                while name.startswith("./"):
                    name = name[2:]
                if not name or name.startswith("/") or ".." in Path(name).parts:
                    continue
                m.name = name
                members.append(m)
            tar.extractall(dest, members=members, filter="data")
    else:
        dest.mkdir(parents=True, exist_ok=True)
        # A single .tex: the e-print does not carry its filename, so name it
        # after the directory (the arXiv id).
        (dest / f"{dest.parent.name}.tex").write_bytes(raw)


def fetch_one(arxiv_id: str) -> None:
    out = DATA / arxiv_id
    out.mkdir(parents=True, exist_ok=True)

    pdf = out / "paper.pdf"
    if pdf.exists():
        print(f"{arxiv_id}: paper.pdf exists, skipped")
    else:
        print(f"{arxiv_id}: GET https://arxiv.org/pdf/{arxiv_id}")
        pdf.write_bytes(_get(f"https://arxiv.org/pdf/{arxiv_id}"))
        print(f"{arxiv_id}: wrote {pdf} ({pdf.stat().st_size} bytes)")
        time.sleep(DELAY_S)

    src_dir = out / "src"
    eprint = out / "src.eprint.gz"
    if src_dir.is_dir() and any(src_dir.iterdir()):
        print(f"{arxiv_id}: src/ exists, skipped")
        return
    if not eprint.exists():
        print(f"{arxiv_id}: GET https://arxiv.org/e-print/{arxiv_id}")
        eprint.write_bytes(_get(f"https://arxiv.org/e-print/{arxiv_id}"))
        time.sleep(DELAY_S)
    raw = gzip.decompress(eprint.read_bytes())
    _extract(raw, src_dir)
    print(f"{arxiv_id}: unpacked {len(list(src_dir.rglob('*')))} entries into {src_dir}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    for arxiv_id in argv[1:]:
        fetch_one(arxiv_id)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
