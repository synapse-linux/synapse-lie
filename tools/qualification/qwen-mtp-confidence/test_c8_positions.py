# SPDX-License-Identifier: MIT
"""Offline negative checks for the C8 time ledger and the GDN comparison."""
from copy import deepcopy
import unittest

from c8_gdn import control_symbols, summarize
from c8_positions import ledger, split
from gdn_pair.compose import compose
from phase_cost import parse
from test_phase_cost import event


def interval(symbols, wall):
    launches = {k: dict(calls=n, sum_ns=1) for k, n in symbols.items()}
    return dict(submitted_kernels=launches, submitted_kernels_outside_range=0,
                timed_kernels_without_same_range_submission=0, gpu_kernel_union_ns=len(launches),
                submitted_kernel_union_ns=len(launches), gpu_active_union_ns=len(launches), wall_ns=wall)


def sample():
    target = interval({"Q2DownRowsKernel": 96, "GdnKernel": 36}, 4)
    finish = interval({"a::RestoreGdnStateKernel()": 144, "__amd_rocclr_copyBuffer": 148}, 3)
    finish["hip_sync_calls"] = 12
    cycle = {"lie.c8.target": target, "lie.c8.complete": finish, "lie.c8.decode": interval({}, 9)}
    return [deepcopy(cycle) for _ in range(16)], [dict(users=8, completed=8, target_rows=16,
                                                   accepted=4, rejected=4, replayed=0) for _ in range(16)]


def fixture():
    rows = [dict(trials=4, steps=16, raw=6291456, state=402653184,
                 flush=25165824, guard=128, bit_fault=True)]
    for i in range(28):
        pending = int(i % 4 in (1, 2))
        rows.append(dict(index=i, pending=pending, layers=36, ms=10-pending))
    return rows+[dict(final_state=226492416)]


class TestPositions(unittest.TestCase):
    def test_denominator(self):
        cycles, events = sample()
        cost = split(cycles, 16, events)
        self.assertEqual((cost["emitted"], cost["positions"], cost["wall_ns"]), (192, 256, 144))
        self.assertEqual(sum(cost["costs_ns"].values()), 144)
        self.assertEqual(ledger(parse([event()]))["emitted"], 12)

    def test_host_accounting(self):
        for change in (dict(restore=10), dict(elapsed=91), dict(replayed=1),
                       dict(accepted=3), dict(target_rows=15)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ledger(parse([event(**change)]))

    def test_wrong_rejection_or_width(self):
        for change in (dict(rejected=5, accepted=3), dict(users=7), dict(replayed=1)):
            cycles, events = sample()
            events[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                split(cycles, 16, events)

    def test_unmatched_intervals(self):
        for stage, key, value in (("complete", "hip_sync_calls", 11), ("decode", "wall_ns", 6),
                                  ("target", "gpu_kernel_union_ns", 1),
                                  ("target", "submitted_kernels_outside_range", 1)):
            cycles, events = sample()
            cycles[0]["lie.c8."+stage][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                split(cycles, 16, events)
        launches = cycles[0]["lie.c8.target"]
        launches["submitted_kernels_outside_range"] = 0
        table = launches["submitted_kernels"]
        table["Unknown"] = table.pop("GdnKernel")
        with self.assertRaisesRegex(ValueError, "unknown kernel"):
            split(cycles, 16, events)


class TestDeferredPair(unittest.TestCase):
    def test_gate(self):
        rows = fixture()
        rows[1]["ms"] = 99999
        result = summarize(rows)
        self.assertEqual(result["chain"]["control_ms"], 10)
        self.assertEqual(result["chain"]["wins"], 12)
        self.assertTrue(result["gate"]["passed"])
        for i in range(7, 29, 4):
            rows[i]["ms"] = 11
        self.assertFalse(summarize(rows)["gate"]["passed"])

    def test_corruption(self):
        for index, key, value in ((0, "bit_fault", False), (0, "flush", 0), (0, "guard", 0),
                                  (-1, "final_state", 0), (26, "pending", 0),
                                  (13, "ms", float("nan")), (4, "layers", 1)):
            rows = fixture()
            rows[index][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(rows)
        with self.assertRaises(ValueError):
            compose(b"changed")

    def test_symbol_mismatch(self):
        control = {"9GdnKernelILb1": dict(code="a"), "RestoreGdnStateKernel": dict(code="b")}
        isa = dict(control=control, profile=deepcopy(control), fixture=dict(control, DeferredPairKernel={}))
        control_symbols(isa)
        isa["profile"]["9GdnKernelILb1"]["code"] = "changed"
        with self.assertRaises(ValueError):
            control_symbols(isa)
