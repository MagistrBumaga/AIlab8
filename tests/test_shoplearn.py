import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lab08_core import InventoryEnv, ShopParams, run_q_learning
from shoplearn.__main__ import main
from shoplearn.learners import epsilon_greedy, q_update


class ShopTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.file = self.folder / "state.npz"

    def cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, "-m", "shoplearn", *map(str, args)],
            capture_output=True, text=True,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr.strip())
            self.assertNotIn("Traceback", result.stderr)
        return result.stdout

    def train(self, days, path, *settings):
        return self.cli("train", "--fee", 200, "--seed", 7, "--days", days,
                        "--out", path, *settings)

    def test_resume_matches_uninterrupted(self):
        full = self.folder / "full.npz"
        settings = ("--alpha", 0.3, "--half-life", 15, "--epsilon", 0.4)
        self.train(125, full, *settings)
        for split in (17, 100):
            with self.subTest(split=split):
                self.train(split, self.file, *settings)
                self.train(125 - split, self.file, "--resume", self.file)
                with np.load(full) as expected, np.load(self.file) as actual:
                    for key in ("q", "visits"):
                        self.assertEqual(actual[key].tobytes(), expected[key].tobytes())
                    self.assertEqual(json.loads(actual["meta"].item()),
                                     json.loads(expected["meta"].item()))

    def test_resume_only_steps_new_days(self):
        self.train(100, self.file)
        args = ["shoplearn", "train", "--fee", "200", "--seed", "7", "--days", "3",
                "--resume", str(self.file), "--out", str(self.file)]
        with patch.object(sys, "argv", args), patch.object(
            InventoryEnv, "step", autospec=True, side_effect=InventoryEnv.step
        ) as step:
            main()
        self.assertEqual(step.call_count, 3)

    def test_matches_instructor_loop(self):
        self.train(125, self.file)
        tables = []

        def record(q, *args):
            q_update(q, *args)
            if not tables:
                tables.append(q)

        run_q_learning(ShopParams(order_fixed_cost=200), 0.95, 125, 7,
                       epsilon_greedy, record)
        with np.load(self.file) as actual:
            self.assertEqual(actual["q"].tobytes(), tables[0].tobytes())

    def test_evaluate(self):
        self.train(120, self.file)
        report = json.loads(self.cli("evaluate", self.file))
        with np.load(self.file) as checkpoint:
            q = checkpoint["q"]
            digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes())
            self.assertEqual(report["q_sha256"], digest.hexdigest())
            self.assertEqual(report["policy"], q.argmax(axis=1).tolist())
        self.assertEqual((report["days_trained"], report["fee"], report["seed"]),
                         (120, 200, 7))
        self.assertAlmostEqual(report["regret"], report["optimum"] - report["score"])

    def test_compare(self):
        report = json.loads(self.cli("compare", "--fee", 200, "--days", 50, "--n-seeds", 2))
        routes = {row["route"]: row["runs"] for row in report["routes"]}
        self.assertEqual(routes, {"order-up-to sweep": 2, "value iteration": 1, "Q-learning": 2})

    def test_bad_checkpoint(self):
        self.cli("evaluate", self.file, success=False)
        self.train(5, self.file)
        with np.load(self.file) as archive:
            q, visits = archive["q"], archive["visits"]
            meta = json.loads(archive["meta"].item())
        meta["version"] = 987
        np.savez(self.file, q=q, visits=visits, meta=json.dumps(meta))
        self.cli("evaluate", self.file, success=False)
        self.file.write_bytes(self.file.read_bytes()[:50])
        target = self.folder / "unused.npz"
        self.cli("train", "--resume", self.file, "--fee", 200, "--seed", 7,
                 "--days", 1, "--out", target, success=False)
        self.assertFalse(target.exists())

    def test_mismatch_preserves_checkpoint(self):
        self.train(5, self.file)
        before = self.file.read_bytes()
        for fee, seed, extra in [(11, 7, []), (200, 8, []), (200, 7, ["--epsilon", "0"])]:
            with self.subTest(fee=fee, seed=seed, extra=extra):
                self.cli("train", "--resume", self.file, "--fee", fee, "--seed", seed,
                         "--days", 1, "--out", self.file, *extra, success=False)
                self.assertEqual(self.file.read_bytes(), before)

    def test_invalid_arguments(self):
        self.cli("train", "--days", 5, success=False)
        self.cli("train", "--fee", 200, "--seed", 7, "--days", 0, "--out",
                 self.file, success=False)
        self.assertFalse(self.file.exists())
        self.cli("compare", "--fee", 200, "--days", 5, "--n-seeds", 1, success=False)
