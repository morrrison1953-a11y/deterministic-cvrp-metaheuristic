# -*- coding: utf-8 -*-
"""Automated test suite for the deterministic CVRP metaheuristic solver."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import solver  # noqa: E402


class TestDeterministicCvrpSolver(unittest.TestCase):
    def setUp(self) -> None:
        self.data = json.loads(
            (ROOT_DIR / "samples" / "synthetic-cvrp-25.json").read_text(encoding="utf-8")
        )

    def test_exact_verify_and_capacity_guard(self) -> None:
        dist = solver.build_dist_matrix(self.data["coords"])
        tour = list(range(1, len(self.data["coords"])))
        routes = solver.split_giant_tour(
            tour, self.data["demand"], int(self.data["capacity"]), dist, depot=0
        )
        v = solver.exact_verify_routes(self.data, routes)
        self.assertTrue(v["valid"])
        self.assertLessEqual(v["max_load"], int(self.data["capacity"]))
        self.assertTrue(v["rounding_exact_match"])

        # Violating capacity by merging two heavy routes must raise ValueError
        overloaded = [routes[0] + routes[1] + routes[2]] + routes[3:]
        if sum(self.data["demand"][n] for n in overloaded[0]) > int(self.data["capacity"]):
            with self.assertRaises(ValueError):
                solver.exact_verify_routes(self.data, overloaded)

        # Missing customer must raise ValueError
        with self.assertRaises(ValueError):
            solver.exact_verify_routes(self.data, [routes[0][:-1]] + routes[1:])

    def test_vnd_and_deterministic_single_worker_run(self) -> None:
        r1, v1 = solver.solve_cvrp_parallel(
            self.data, time_budget_sec=0.4, workers=1, base_seed=12345
        )
        r2, v2 = solver.solve_cvrp_parallel(
            self.data, time_budget_sec=0.4, workers=1, base_seed=12345
        )
        self.assertTrue(v1["valid"])
        self.assertLessEqual(v1["max_load"], int(self.data["capacity"]))
        self.assertLessEqual(v1["length_python_round"], float(self.data["baseline_length"]))
        self.assertEqual(v1["length_python_round"], v1["length_decimal_half_up"])
        self.assertEqual(r1, r2)
        self.assertEqual(v1["length_python_round"], v2["length_python_round"])

    def test_cli_output_json_and_synthetic_generator(self) -> None:
        inst = solver.generate_synthetic_instance(num_customers=20, capacity=45, seed=99)
        self.assertEqual(len(inst["coords"]), 21)
        self.assertGreater(inst["baseline_length"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "solved.json"
            rc = solver.main(["--seconds", "0.2", "--workers", "1", "--output", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(saved["verification"]["valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
