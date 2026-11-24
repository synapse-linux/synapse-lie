# SPDX-License-Identifier: MIT
"""CPU-only refusal controls for the tile schema; no fabricated GPU PASS."""
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


tile = module("tile_reader", "review-hc-deferred-tile.py")
old_test = module("retained_surface_tests", "test-hc-deferred-surface-review.py")


class TileReader(unittest.TestCase):
    def graph(self, arm=0, g=0, i=0):
        row = old_test.Reader().graph(arm, g, i)
        row["grid"] = [16, 80 if arm else 40, 1]
        p = row["spans"]
        row["arguments"] = [p[0], p[1], p[5], 2048, 10240, 320,
                            p[2], p[6], 0, p[3], p[4]]
        return row

    def graphs(self):
        return [self.graph(0, 0, 0), self.graph(1, 0, 1),
                *[self.graph(0, 1, i) for i in range(3)],
                *[self.graph(1, 2, i) for i in range(3)]]

    def test_all_eleven_arguments_and_geometry(self):
        for arm, g, i in [(0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 2, 2)]:
            row = self.graph(arm, g, i)
            self.assertEqual(tile.graph_record(row), (g, i, arm))
            for a in range(11):
                bad = copy.deepcopy(row)
                bad["arguments"][a] ^= 1
                with self.assertRaises(ValueError):
                    tile.graph_record(bad)
            for field, value in [("grid", [16, 40 if arm else 80, 1]),
                                 ("grid", [16, 80 if arm else 40, True]),
                                 ("block", [256, 1, 1]), ("dynamic_lds", False),
                                 ("dynamic_lds", 16), ("arm", 1-arm),
                                 ("graph", 3), ("node", 8),
                                 ("arguments", row["arguments"][:7])]:
                bad = copy.deepcopy(row)
                bad[field] = value
                with self.assertRaises(ValueError):
                    tile.graph_record(bad)

    def test_original_surface_candidate_is_refused(self):
        legacy = old_test.Reader().graph(1, 0, 1)
        old_test.m.graph_record(legacy)
        with self.assertRaises(ValueError):
            tile.graph_record(legacy)
        with self.assertRaises(ValueError):
            old_test.m.graph_record(self.graph(1, 0, 1))

    def test_addresses_and_argument_types(self):
        for arm in (0, 1):
            row = self.graph(arm, 0, arm)
            for index in range(7):
                for value in (0, 3, 2**64, True, row["spans"][(index+1) % 7]):
                    bad = copy.deepcopy(row)
                    bad["spans"][index] = value
                    with self.assertRaises(ValueError):
                        tile.graph_record(bad)
            bad = copy.deepcopy(row)
            bad["arguments"][8] = False
            with self.assertRaises(ValueError):
                tile.graph_record(bad)

    def test_full_graph_join_and_88_arguments(self):
        rows = self.graphs()
        tile.graph_join(rows)
        self.assertEqual(sum(len(r["arguments"]) for r in rows), 88)
        for bad in (rows[:-1], rows+rows[-1:], list(reversed(rows))):
            with self.assertRaises(ValueError):
                tile.graph_join(bad)
        bad = copy.deepcopy(rows)
        bad[5]["spans"][0] += 2**28
        bad[5]["arguments"][0] += 2**28
        tile.graph_record(bad[5])
        with self.assertRaises(ValueError):
            tile.graph_join(bad)
        bad = copy.deepcopy(rows)
        for index, argument in [(5, 2), (6, 7)]:
            bad[1]["spans"][index] = bad[0]["spans"][index]
            bad[1]["arguments"][argument] = bad[1]["spans"][index]
        tile.graph_record(bad[1])
        with self.assertRaises(ValueError):
            tile.graph_join(bad)

    def test_wrong_archive_magic_fails_before_numerical_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fixture").write_bytes(b"CPU refusal fixture only")
            plan = {"schema": "synapse-lie.hc-deferred-tile128-component.v1",
                    "numerical_contract": {"operator": "hc-deferred-tile128",
                        "fixture_binary_sha256": hashlib.sha256((root / "fixture").read_bytes()).hexdigest()}}
            (root / "plan.json").write_text(json.dumps(plan))
            digest = hashlib.sha256((root / "plan.json").read_bytes()).hexdigest()
            with gzip.open(root / "arrays.bin.gz", "wb") as stream:
                stream.write(b"LIEHDS01")
            with self.assertRaisesRegex(ValueError, "Wrong full-array schema"):
                tile.check(root, digest)

    def test_actual_missing_gpu_arrays_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-B", str(Path(__file__).with_name(
                "review-hc-deferred-tile.py")), directory, "0"*64]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIs(json.loads(Path(directory, "independent-review.json").read_text())["passed"], False)


if __name__ == "__main__":
    unittest.main()
