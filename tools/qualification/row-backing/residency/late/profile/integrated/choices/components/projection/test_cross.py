# SPDX-License-Identifier: MIT
"""Offline negative controls for the Q4 projection observer."""
import json
from pathlib import Path
import unittest

from cross_review import SAMPLES, check_path, compare, jobs, signature
from factor import generate, once


def fixture():
    results, rows, witnesses = {}, {}, {}
    for i, key in enumerate(SAMPLES):
        half = key in ("gate", "wide")
        scores = [[0]*10 + ["0"*64] for _ in range(63)]
        scores[-1][10] = str(i+1)*64
        results[key] = dict(cut=["x", "ids", "weights", half, i], weights=[0.1]*10,
                            scores=scores, ordered=240*half)
        rows[key] = dict(input=[0], ids=[1], hashes=["weights"], middle=half, down=i)
        witnesses[key] = signature(scores)
    return results, rows, witnesses


class Crossover(unittest.TestCase):
    def test_commands(self):
        plan = jobs(Path("/run/test"), "/model")
        self.assertEqual(len(plan), 5)
        for job in plan[1:]:
            self.assertEqual(job["env"]["G01_FACTOR"], job["name"])
            self.assertEqual(job["env"]["G01_EXPERT_SAMPLE"], SAMPLES[job["name"]])
            self.assertNotIn("--mtp", job["argv"])
            self.assertIn("/run/test/tokens.json", job["argv"])

    def test_pins(self):
        with self.assertRaises(ValueError):
            generate(b"wrong host")
        for text in ("", "twice twice"):
            with self.assertRaises(ValueError):
                once(text, "twice", "a")

    def test_crossed_middle_and_inputs(self):
        compare(*fixture())
        for index in range(5):
            data, rows, pins = fixture()
            data["down"]["cut"][index] = data["base"]["cut"][4] if index == 4 else "changed"
            with self.assertRaises(ValueError):
                compare(data, rows, pins)
        for key in ("input", "ids", "hashes", "middle"):
            data, rows, pins = fixture()
            rows["gate"][key] = "changed"
            with self.assertRaises(ValueError):
                compare(data, rows, pins)

    def test_scores(self):
        for arm, index in (("wide", 48), ("base", 62), ("down", 27), ("gate", 0)):
            data, rows, pins = fixture()
            data[arm]["scores"][index][10] = "a"*64
            with self.assertRaises(ValueError):
                compare(data, rows, pins)

    def test_layer_and_submission(self):
        paths = ["G01_PATH "+json.dumps([prefix, layer, 1, 0, 1])
                 for prefix in range(8192, 18432, 2048) for layer in range(48)]
        paths.append("G01_CUT " + ("f"*64+" ")*5 + " ".join(["0x1p-4"]*10))
        result = dict(dispatch=[[0]*13 for _ in range(9)])
        self.assertEqual(check_path("gate", paths, result)["layers"], 240)
        for bad in (paths[1:], paths[:-1], paths+[paths[-1]], paths[::-1],
                    paths[:-1]+[paths[-1].replace("0x1p-4", "nan")]):
            with self.assertRaises(ValueError):
                check_path("gate", bad, result)
        result["dispatch"][-1][9] = 96
        with self.assertRaises(ValueError):
            check_path("gate", paths, result)
