# SPDX-License-Identifier: MIT
import unittest

from c1_ssm import chains
from c1_ssm_model import CHANGES, check_routes, synthetic


def row(kernel, x, y, z=1, threads=256):
    r = dict(Kernel_Name=kernel, Start_Timestamp=2, End_Timestamp=5)
    for prefix, dims in (("Grid", (x, y, z)), ("Workgroup", (threads, 1, 1))):
        for axis, value in zip("XYZ", dims):
            r[f"{prefix}_Size_{axis}"] = value
    return r


def fixture(packed):
    records = []
    ordinary = "DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true>"
    for i in range(36):
        panel = packed and i >= 2
        if i < 2:
            records.extend([row("HcDownFixedSurfaceKernel", 1, 1), row(ordinary, 1, 1),
                            row("HcMixEpilogueVec4Kernel", 1, 1)])
        else:
            records.extend([row("HcMoeHalfResidualResume", 1, 1), row("HcDownFixedSurfaceKernel", 1, 1),
                            row(CHANGES[0][panel], 8192, 40, threads=512)])
        records.extend([row(CHANGES[1][panel], 4096, 64), row("SsmConvBoundaryKernel", 10240, 64, 3),
                        row(CHANGES[2][1] if panel else ordinary, 8192, 2), row("HistoryShiftKernel", 1, 1)])
    return records


class Ssm(unittest.TestCase):
    def test_only_deferred_groups_change(self):
        for packed in (True, False):
            rows = fixture(packed)
            total = chains(rows, "q2-ar", packed)
            self.assertEqual(total["first_two"]["sum"], 2 * 4 * 3)
            self.assertEqual(total["deferred"]["sum"], 34 * 4 * 3)
            with self.assertRaises(ValueError):
                chains(rows, "q2-mtp", packed)
            with self.assertRaises(ValueError):
                chains(rows, "q2-ar", not packed)
            for i, key, wrong in ((3, "Kernel_Name", CHANGES[1][1]),
                                  (16, "Workgroup_Size_X", 256),
                                  (7*35+5, "Kernel_Name", "OtherKernel")):
                with self.assertRaises(ValueError):
                    chains(rows[:i] + [{**rows[i], key: wrong}] + rows[i+1:], "q2-ar", packed)

    def test_unrelated_change_is_rejected(self):
        a, b = [[(pair[arm], (1,)) for pair in CHANGES]*34 + [("same", (1,))] for arm in (0, 1)]
        check_routes(a, b)
        for other in (b[:-1], b[:-1] + [("same", (2,))], b[:-1] + [("drift", (1,))], a):
            with self.assertRaises(ValueError):
                check_routes(a, other)

    def test_negative_control_order_and_pair_direction(self):
        header = dict(panel=5242880, untouched_f32=5242880, qkv=33554432, qkv_written=16515072,
                      convolved=20971520, alpha=196608, guard=128, one_bit_detected=True)
        rows = [header]
        for i in range(56):
            packed = int(i % 4 in (1, 2))
            rows.append(dict(index=i, packed=packed, mixer_ms=1, chain_ms=10-packed if i >= 8 else 50))
        self.assertEqual(synthetic(rows)["chain"]["wins"], 24)
        for i, field, wrong in ((0, "one_bit_detected", False), (0, "qkv_written", 0),
                                (1, "index", 5), (10, "packed", 0), (11, "chain_ms", float("inf"))):
            with self.assertRaises(ValueError):
                synthetic(rows[:i] + [{**rows[i], field: wrong}] + rows[i+1:])
