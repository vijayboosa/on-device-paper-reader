#!/usr/bin/env python3
"""Standard-library unit test for train/score.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from score import check, load_case

PHONE_REPLY = """Abstract
On the WMT 2014 English-to-German translation task, the model achieved 28.4 BLEU, which improved over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, the model established a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs."""


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.case = load_case()

    def test_phone_reply_passes(self):
        passed, _ = check(PHONE_REPLY, self.case)
        self.assertTrue(passed)

    def test_same_reply_without_number_fails(self):
        passed, _ = check(PHONE_REPLY.replace("41.8", ""), self.case)
        self.assertFalse(passed)


if __name__ == "__main__":
    unittest.main()
