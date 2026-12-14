"""MAX_MINUTES is the clock that saves state before the timeout kills me.

train.py checks the clock after every step and pauses, saving state.pt,
once MAX_MINUTES have passed, well inside `timeout 1200`; the next wake
resumes. But it read the knob with a bare float(): MAX_MINUTES=nan (or
inf) made every out_of_time comparison false, so the run never paused,
the timeout killed it with nothing saved, and every wake resumed the
same state and died the same way. Zero or negative paused after the
first step of every wake. A budget that is not a positive finite number
of minutes is refused before the model is built, naming MAX_MINUTES.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EMBRYO = REPO / "brain" / "skills" / "own-model" / "embryo"
sys.path.insert(0, str(EMBRYO))

import clean  # noqa: E402


class MaxMinutes(unittest.TestCase):
    def test_a_positive_budget_is_read_as_minutes(self):
        self.assertEqual(clean.run_minutes("18"), 18.0)
        self.assertEqual(clean.run_minutes("0.5"), 0.5)
        self.assertEqual(clean.run_minutes("19.5"), 19.5)

    def test_a_budget_that_never_pauses_is_refused(self):
        for raw in ("nan", "inf", "-inf", "1e999", "20", "25", "1e308"):
            self.assertIsNone(clean.run_minutes(raw), raw)

    def test_a_budget_that_pauses_at_once_is_refused(self):
        for raw in ("0", "-5", "", "soon"):
            self.assertIsNone(clean.run_minutes(raw), raw)

    def test_train_refuses_before_the_model_is_built(self):
        source = (EMBRYO / "train.py").read_text()
        self.assertIn("run_minutes(os.environ.get(\"MAX_MINUTES\"", source)
        self.assertIn("MAX_MINUTES", source.split("AutoModelForCausalLM.from_pretrained")[0])
        self.assertLess(source.index("run_minutes("),
                        source.index("AutoModelForCausalLM.from_pretrained"))


if __name__ == "__main__":
    unittest.main()
