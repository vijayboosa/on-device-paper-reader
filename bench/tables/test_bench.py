#!/usr/bin/env python3
"""Unit tests for the table bench. No network, no PDF.

Run from the repository root:
  bench/.venv/bin/python -m unittest bench/tables/test_bench.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import latex_tables  # noqa: E402
import score  # noqa: E402
import benchlib as lib  # noqa: E402

FIXTURE = r"""
\documentclass{article}
\newcommand{\dmodel}{d_{\text{model}}}
\begin{document}
Body text before the tables.

\begin{table}[t]
\caption{First table.}
\begin{tabular}{lcc}
\toprule
Model & \multicolumn{2}{c}{BLEU $\epsilon_{ls}$} \\
\cmidrule{2-3}
\multirow{2}{*}{base} & EN-DE & EN-FR \\
 & $27.3 \pm 0.1$ & $\dmodel$ 38.1 \\
\bottomrule
\end{tabular}
\end{table}

% \begin{table}
% \begin{tabular}{lc} removed & by comment \\ \end{tabular}
% \end{table}

\begin{table}
\begin{tabular}{lc}
\toprule
A & \unknownmacro{x} \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"""


class LatexTablesTest(unittest.TestCase):
    def setUp(self):
        self.records = latex_tables.parse_tables(FIXTURE)

    def test_one_record_per_live_table(self):
        self.assertEqual(len(self.records), 2)
        self.assertEqual([r["index"] for r in self.records], [1, 2])

    def test_booktabs_multicolumn_multirow(self):
        table = self.records[0]
        self.assertIsNone(table["skipped"])
        self.assertEqual(len(table["rows"]), 3)
        self.assertEqual([len(row) for row in table["rows"]], [3, 3, 3])
        self.assertEqual(table["rows"][0][0]["text"], "Model")
        self.assertEqual(table["rows"][0][1], {"text": "BLEU \u03f5ls", "colspan": 2})
        self.assertEqual(table["rows"][0][2], {"text": "", "span_of": [0, 1]})
        self.assertEqual(table["rows"][1][0], {"text": "base", "rowspan": 2})
        self.assertEqual(table["rows"][1][1]["text"], "EN-DE")
        self.assertEqual(table["rows"][2][0], {"text": "", "span_of": [1, 0]})

    def test_pm_and_user_macro(self):
        row = self.records[0]["rows"][2]
        self.assertEqual(row[1]["text"], "27.3 \u00b1 0.1")
        self.assertEqual(row[2]["text"], "dmodel 38.1")

    def test_unknown_macro_skips_table(self):
        self.assertEqual(self.records[1]["skipped"], "unknown macro \\unknownmacro")
        self.assertEqual(self.records[1]["rows"], [])


class ScoreTest(unittest.TestCase):
    TRUTH = [["A", "1"], ["B", "2"]]
    WORDS = [{"text": "1"}, {"text": "2"}]

    def test_exact_match(self):
        m = score.metrics(self.TRUTH, [["A", "1"], ["B", "2"]], self.WORDS)
        self.assertEqual(m["shape"], 1.0)
        self.assertEqual(m["cell_acc"], 1.0)
        self.assertEqual(m["num_recall"], 1.0)
        self.assertEqual(m["num_invented"], 0.0)

    def test_swapped_number_costs_cell_and_invents_one(self):
        m = score.metrics(self.TRUTH, [["A", "3"], ["B", "2"]], self.WORDS)
        self.assertLess(m["cell_acc"], 1.0)
        self.assertEqual(m["cell_acc"], 0.75)
        self.assertEqual(m["num_invented"], 1.0)
        self.assertEqual(m["num_recall"], 0.5)

    def test_spans_expand_to_the_covering_cell(self):
        rows = [
            [{"text": "H", "colspan": 2}, {"text": "", "span_of": [0, 0]}],
            [{"text": "a"}, {"text": "b"}],
        ]
        self.assertEqual(score.expand_spans(rows), [["H", "H"], ["a", "b"]])


class ParserTest(unittest.TestCase):
    def test_markdown_two_by_two(self):
        text = "intro\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nend\n"
        self.assertEqual(score.parse_markdown(text), [["a", "b"], ["1", "2"]])

    def test_html_two_by_two(self):
        text = "<table><tr><td>a</td><td>b</td></tr><tr><td>1</td><td>2</td></tr></table>"
        self.assertEqual(score.parse_html(text), [["a", "b"], ["1", "2"]])

    def test_html_colspan_repeats_the_covering_cell(self):
        text = (
            "<table><tr><td colspan='2'>H</td></tr>"
            "<tr><td>a</td><td>b</td></tr></table>"
        )
        self.assertEqual(score.parse_html(text), [["H", "H"], ["a", "b"]])

    def test_merged_cell_counts_its_numbers_once(self):
        truth = [
            [{"text": "100K", "colspan": 2}, {"text": "", "span_of": [0, 0]}],
            [{"text": "1"}, {"text": "2"}],
        ]
        html = (
            "<table><tr><td colspan='2'>100K</td></tr>"
            "<tr><td>1</td><td>2</td></tr></table>"
        )
        grid, cells = score.parse_html_table(html)
        m = score.metrics(
            score.expand_spans(truth),
            grid,
            [{"text": "100K"}, {"text": "1"}, {"text": "2"}],
            truth_cells=score.cell_texts(truth),
            pred_cells=cells,
        )
        self.assertEqual(m["cell_acc"], 1.0)
        self.assertEqual(m["num_invented"], 0.0)
        self.assertEqual(m["num_recall"], 1.0)

    def test_normalize_minus_and_scripts(self):
        self.assertEqual(lib.normalize("\u22120.5"), "-0.5")
        self.assertEqual(lib.numbers("\u00d710^{6}"), lib.numbers("\u00d7106"))


if __name__ == "__main__":
    unittest.main()
