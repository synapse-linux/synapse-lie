# SPDX-License-Identifier: MIT
"""Offline negative cases for the synthetic GPU witness. No HIP device involved."""
import unittest

import hc_tail_gate as gate


def dispatch(index, symbol, x, y):
    return dict(Kind="KERNEL_DISPATCH", Dispatch_Id=index, Start_Timestamp=2*index,
                End_Timestamp=2*index+1, Workgroup_Size_X=128, Workgroup_Size_Y=1,
                Workgroup_Size_Z=1, Grid_Size_X=x, Grid_Size_Y=y, Grid_Size_Z=1,
                Kernel_Name="void lie::qwen_hip::small::(anonymous namespace)::"+symbol+"()")


class HcTailTest(unittest.TestCase):
    def setUp(self):
        self.rows = list(gate.cases())
        self.trace = []
        for case in self.rows:
            for launch in gate.projections(case):
                self.trace.append(dispatch(len(self.trace)+1, *launch))
        self.rows.append(dict(synthetic=True, model_inference=False, complete=True,
                              cases=148, reports=192, failures=0, detector_verified=True,
                              retired=True, performance_assessed=False))

    def test_tally(self):
        result = gate.verify(self.rows, reversed(self.trace))
        # Two direct routes, each with 94 tails (11 widths × 8 patterns/directions
        # plus six unaligned 2047s). Graphs replay 44 groups and 32 tails.
        self.assertEqual((result["packed_dispatches"], result["projection_dispatches"],
                          result["graph_replays"]), (164, 2*(148+94)+44+32, 44))
        for m in (320, 10240):
            for width in range(8, 17):
                observed = [c["replay"] for c in self.rows[:-1] if c["m"] == m
                            and c["rows"] == width and not c["alignment"]]
                self.assertEqual(observed, [0, 0, 1, 2, 0, 0])

    def test_groups_and_tail(self):
        case = dict(m=320, k=10240, rows=14, alignment=0, replay=1)
        packed = "HcF16Batch8PackedKernel<320u, 10240u, true>"
        generic = "SmallGemmKernel<(lie::qwen_hip::small::WeightType)1, "
        self.assertEqual(list(gate.projections(case)),
                         [(packed, 10240, 1), (generic+"6u, false>", 10240, 1)])
        case.update(rows=2047, alignment=1, replay=0)
        self.assertEqual(list(gate.projections(case)),
                         [(generic+"8u, true>", 10240, 255), (generic+"7u, false>", 10240, 1)]*2)

    def test_reject_false_pass(self):
        for index, key, value in [(0, "guards_intact", False), (1, "nonfinite", 1),
                                  (2, "different_bits", 1), (3, "different_bits", False),
                                  (-1, "detector_verified", False), (-1, "retired", False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = self.rows.copy()
                bad[index] = dict(bad[index], **{key: value})
                gate.verify(bad, self.trace)

    def test_missing_replay_or_dispatch(self):
        index = next(i for i, c in enumerate(self.rows) if c["replay"] and c["rows"] == 10)
        with self.assertRaises(ValueError):
            gate.verify(self.rows[:index]+self.rows[index+1:], self.trace)
        for trace in (self.trace[1:], self.trace[:-1], self.trace+[self.trace[-1]]):
            with self.assertRaises(ValueError):
                gate.verify(self.rows, trace)

    def test_wrong_path_even_when_outputs_match(self):
        index = next(i for i, row in enumerate(self.trace) if "Packed" in row["Kernel_Name"])
        for change in (dict(Kernel_Name=self.trace[index-1]["Kernel_Name"]),
                       dict(Grid_Size_Y=2), dict(Workgroup_Size_X=64),
                       dict(End_Timestamp=0), dict(Kind="COPY")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bad = self.trace.copy()
                bad[index] = dict(bad[index], **change)
                gate.verify(self.rows, bad)
