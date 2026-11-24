# SPDX-License-Identifier: MIT
"""No attachment, GPU or model access. Mutate the independent wire oracle."""
import copy
import importlib.util
import json
import random
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("decomp", Path(__file__).with_name("decompression-decode.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Decode(unittest.TestCase):
    def setUp(self):
        self.config = dict(inode=7, device=9, begin=100, end=200, cookie=11, root_id=257)
        self.event = dict(version=2, size=96, start_ns=100, end_ns=200, cpu_ns=20,
                          offset=80, bytes=40, inode=7, cookie=11, device=9,
                          tid=3, tgid=0, result=0, compression=3, reserved=0, root_id=257)
        self.lifecycle = [dict(ready=True, attach_mode="LINK", clock="CLOCK_MONOTONIC", uid=1000, gid=1000),
                          dict(exit_code=0, links_closed=True, frames_drained=True, reason="requested",
                               samples=1, selected=1, completed=1, bytes=104, end_ns=300,
                               **{k: 0 for k in ("lost", "map_errors", "read_errors",
                                   "clock_errors", "nested_errors", "switch_errors")})]

    def payload(self, events=None):
        return b"LIEZSTD2" + b"".join(module.WIRE.pack(*(e[f] for f in module.FIELDS))
                                     for e in (events or [self.event]))

    def test_exact_partition_and_kernel_worker(self):
        result = module.decode(self.payload(), self.config, self.lifecycle)
        self.assertEqual(result["callback_cpu_sum_ns"], 20)
        self.assertEqual(result["callback_off_cpu_sum_ns"], 80)
        self.assertFalse(result["physical_storage_bytes_measured"])

    def test_foreign_abi_and_interval_defects(self):
        defects = dict(version=1, size=0, reserved=1, compression=2, tid=0, root_id=258,
                       inode=8, device=8, cookie=12, start_ns=201, cpu_ns=101,
                       bytes=0, offset=2**64-1)
        for field, value in defects.items():
            e = dict(self.event, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.decode(self.payload([e]), self.config, self.lifecycle)
        for e in (dict(self.event, bytes=20), dict(self.event, offset=200)):
            with self.assertRaises(ValueError):
                module.decode(self.payload([e]), self.config, self.lifecycle)

    def test_partial_and_empty_records(self):
        for payload in (b"", b"LIEZSTD2", b"LIEZSTD1" + self.payload()[8:], self.payload()[:-1]):
            with self.assertRaises(ValueError):
                module.decode(payload, self.config, self.lifecycle)

    def test_capture_failures_are_not_pass(self):
        for field, value in dict(exit_code=1, links_closed=False, frames_drained=False, reason="inflight_timeout",
                                lost=1, map_errors=1, read_errors=1, clock_errors=1,
                                nested_errors=1, switch_errors=1, samples=0, selected=2,
                                completed=0, bytes=8, end_ns=199).items():
            lifecycle = copy.deepcopy(self.lifecycle)
            lifecycle[-1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.decode(self.payload(), self.config, lifecycle)
        for field, value in dict(ready=False, attach_mode="LEGACY", clock="REALTIME", uid=0, gid=0).items():
            lifecycle = copy.deepcopy(self.lifecycle)
            lifecycle[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.decode(self.payload(), self.config, lifecycle)

    def test_parallel_sums_not_critical_path(self):
        events = [self.event, dict(self.event, tid=4)]
        lifecycle = copy.deepcopy(self.lifecycle)
        lifecycle[-1].update(samples=2, selected=2, completed=2, bytes=200)
        result = module.decode(self.payload(events), self.config, lifecycle)
        self.assertEqual(result["callback_wall_sum_ns"], 200)
        with self.assertRaises(ValueError):
            module.decode(self.payload([self.event, self.event]), self.config, lifecycle)

    def test_seeded_interval_partitions(self):
        rng = random.Random(239)
        for _ in range(128):
            start = rng.randrange(1, 1000)
            wall = rng.randrange(1, 10000)
            cpu = rng.randrange(wall + 1)
            e = dict(self.event, start_ns=start, end_ns=start+wall, cpu_ns=cpu)
            lifecycle = copy.deepcopy(self.lifecycle)
            lifecycle[-1]["end_ns"] = start + wall + 1
            result = module.decode(self.payload([e]), self.config, lifecycle)
            self.assertEqual(result["callback_wall_sum_ns"], cpu + result["callback_off_cpu_sum_ns"])


if __name__ == "__main__":
    unittest.main()
