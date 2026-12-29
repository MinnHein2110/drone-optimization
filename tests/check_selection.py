"""Regression checks for retaining and selecting the best feasible layout."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# the starting cubes hold their weight at every angle, but not with the 30% spare that is the default since version 3.6
JOB = {"hover_check": {"weight_margin": 1.0}}
_config = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
with _config:
    json.dump(JOB, _config)
with patch.dict(os.environ, DRONE_OPT_CONFIG=_config.name):
    import opt
os.unlink(_config.name)


class SelectionChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.spin = opt.CURATED_8[0]

    def evaluate(self, layouts):
        path = self.directory / "saved.json"
        path.write_text(json.dumps([{"spin": self.spin.tolist(), "raw_x": x.tolist()} for x in layouts]))
        with patch.dict(opt.CFG["output"], prefix=str(self.directory / "test")), contextlib.redirect_stdout(io.StringIO()):
            opt.evaluate_saved(path)
        return json.loads((self.directory / "test_eval_results.json").read_text())

    def test_search_keeps_feasible_seed_before_jitter(self):
        # A symmetric cube passes this tight centre-of-mass check. Jitter breaks the symmetry.
        config = {
            **JOB,
            "geometry": {"com_tolerance": 1e-5},
            "penalties": {"constraint_tolerance": 1e-5},
            "rotors": {"num_spins": 1},
            "search": {"seed": 0, "runs": 1, "workers": 1, "popsize": 2, "maxiter": 1, "polish": False},
        }
        (self.directory / "config.json").write_text(json.dumps(config))
        subprocess.run([sys.executable, str(ROOT / "opt.py"), "--config", "config.json"],
                       cwd=self.directory, check=True, stdout=subprocess.DEVNULL)
        result, = json.loads((self.directory / "drone_opt_results.json").read_text())
        self.assertTrue(result["feasible"])
        self.assertTrue(result["is_overall_best"])
        baseline = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[0])
        self.assertGreaterEqual(result["net_score"], opt.analyze_configuration(baseline, self.spin)["net_score"] - 1e-12)

    def test_evaluate_ranks_by_new_score_preserving_order_and_first_tie(self):
        high = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[0])
        low = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[2])
        invalid = high.copy()
        invalid[3::5] = 0.0
        layouts = [invalid, low, high, high]
        records = self.evaluate(layouts)
        self.assertEqual([r["raw_x"] for r in records], [x.tolist() for x in layouts])
        self.assertEqual([r["feasible"] for r in records], [False, True, True, True])
        self.assertGreater(records[2]["net_score"], records[1]["net_score"])
        self.assertEqual([r["is_overall_best"] for r in records], [False, False, True, False])

    def test_evaluate_no_feasible_winner(self):
        invalid = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[0])
        invalid[3::5] = 0.0
        record, = self.evaluate([invalid])
        self.assertFalse(record["feasible"])
        self.assertFalse(record["is_overall_best"])

    def test_tighter_bounds_reject_old_layout_and_constrain_new_seed(self):
        original = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[0])
        table = opt.rotor_table(len(self.spin))
        with patch.object(table, "r_min", np.full_like(table.r_min, 0.24)):
            bounded = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[0])
            self.assertTrue((bounded[::5] >= table.r_min).all())
            old, new = self.evaluate([original, bounded])
            self.assertFalse(old["feasible"])
            self.assertTrue(new["is_overall_best"])
        with patch.object(table, "tilt_hi", table.tilt_hi / 2):
            record, = self.evaluate([original])
            self.assertFalse(record["feasible"])
            self.assertFalse(record["is_overall_best"])

    def test_spin_keeps_a_snapshot_through_refinement(self):
        selection = opt._SpinResult(self.spin)
        x = opt.seed_guess(self.spin, *opt.SEED_CONFIGS[0])
        original = x.copy()
        selection.consider(x, opt.analyze_configuration(x, self.spin))
        x[3::5] = 0.0
        selection.consider(x, opt.analyze_configuration(x, self.spin))
        self.assertTrue(selection.best["feasible"])
        np.testing.assert_array_equal(selection.best["res"].x, original)


if __name__ == "__main__":
    unittest.main()
