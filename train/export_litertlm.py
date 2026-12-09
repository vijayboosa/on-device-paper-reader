#!/usr/bin/env python3
"""Print the LiteRT-LM export command for a merged model.

Guide: https://developers.google.com/edge/litert/conversion/pytorch/genai

The command is printed, not executed. <merged> and <dir> come from the
arguments; nothing is downloaded.
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", required=True, help="Path to the merged model directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for the .litertlm file")
    args = parser.parse_args(argv)

    print(
        "litert-torch export_hf \\\n"
        f"  --model={args.merged} \\\n"
        f"  --output_dir={args.output_dir} \\\n"
        "  --externalize_embedder \\\n"
        "  --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
