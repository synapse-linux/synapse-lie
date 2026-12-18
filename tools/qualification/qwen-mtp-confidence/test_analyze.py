# SPDX-License-Identifier: MIT
"""CPU log fixtures only."""
import unittest

from analyze import analyze, CUTOFF, filtered_layout
from compare import pass_widths
from plain_q4 import paired_rates, plain_groups
from q4_gate import recorded_trials, selected
from q4_profile import descriptor, moe_family, partition
from report import frozen_layout
from target_widths import summarize, target_windows


def score(i, local, physical, bits):
    return f"G01_CONFIDENCE 2 {i} 8192 99328 {local} {physical} {bits}"


def event(i, token, keep, group=1, n=2):
    return (f"G01_DRAFT {group} {n} {i} {2*i} {i} 8192 2 {keep} 100 {token} "
            f"{token if keep == 2 else 123} 1 1 1 1 0 0 0 1 0 1 2 3")


class TestTargetWindows(unittest.TestCase):
    def test_paired_orders_and_control_variation(self):
        trials = {"q4-mtp-"+s: dict(pp=p, tg=t, per_user=[8])
                  for s, p, t in zip("abcd", (1000, 1002, 1001, 1005), (70, 72, 73, 71))}
        self.assertTrue(paired_rates(trials)["follow_up"])
        trials["q4-mtp-b"]["tg"] = 71
        self.assertFalse(paired_rates(trials)["tg"]["passed"])
        trials["q4-mtp-b"]["tg"] = 72
        trials["q4-mtp-c"]["pp"] = 999
        self.assertFalse(paired_rates(trials)["follow_up"])
        trials["q4-mtp-d"]["per_user"] = [9]
        with self.assertRaises(ValueError):
            paired_rates(trials)

    def test_plain_dispatch_coverage(self):
        witness = "LIE_QWEN_Q4_PLAIN sessions=8 layers=48"
        row = "G01_DRAFT 1 8 0 0 0 8192 1"
        groups = [(1, 8, 0), (2, 8, 1)]
        self.assertEqual(plain_groups([witness, row], True, groups), {1: 8})
        self.assertEqual(plain_groups([row], False, groups), {})
        for bad in ([witness, witness, row], [witness], [row],
                    [witness.replace("48", "47"), row], [witness.replace("8 ", "7 "), row],
                    [witness, row[:-1]+"2"], [witness, row.replace("1 8", "2 8")]):
            with self.assertRaises(ValueError):
                plain_groups(bad, True, groups)
        with self.assertRaises(ValueError):
            plain_groups([witness, row], False, groups)

    @staticmethod
    def trace(n, gid, start, end):
        events = [event(i, 4, 1 + i % 2, gid, n).rsplit(" ", 3)[0]
                  + f" {start} {end} {end+i}" for i in range(n)]
        return events + [f"LIE_QWEN_MTP_BATCH_WITNESS sessions={n} target_rows={2*n}"]

    def test_one_interval_per_full_call(self):
        # Four active users with eight positions are not an eight-user control.
        lines = (self.trace(4, 1, 1, 51) + self.trace(8, 2, 60, 75)
                 + self.trace(8, 3, 83, 106))
        windows = target_windows(lines)
        self.assertEqual([w["group"] for w in windows], [2, 3])
        self.assertEqual(summarize(windows), {
            "16": dict(calls=2, median_ns=19, min_ns=15, max_ns=23,
                       median_absolute_deviation_ns=4, proposed=16, accepted=8)})

    def test_clock_and_commit_faults(self):
        rows = self.trace(8, 1, 10, 20)
        for field, altered in ((-3, 11), (-2, 22), (-1, 18), (5, 0), (17, 1)):
            bad = rows.copy()
            tokens = bad[3].split()
            tokens[field] = str(altered)
            bad[3] = " ".join(tokens)
            with self.assertRaises(ValueError):
                target_windows(bad)
        for start, end in ((28, 28), (26, 30), (32, 30)):
            with self.assertRaises(ValueError):
                target_windows(rows + self.trace(8, 2, start, end))


class TestConfidence(unittest.TestCase):
    def setUp(self):
        self.lines = [score(0, 4, 4, CUTOFF-1), score(1, 98304, 100000, CUTOFF),
                      event(0, 4, 1), event(1, 100000, 2)]

    def test_strict_threshold_and_scalar(self):
        data = analyze("\n".join(self.lines + [event(0, 4, 2, 2, 1)]))
        self.assertEqual(data["table_lookups"], 1)
        self.assertEqual(data["below_rejected"], 1)
        self.assertEqual(data["below_accepted"], 0)
        self.assertEqual(data["unscored_accepted"], 1)
        self.assertEqual(data["bins"][3]["accepted"], 1)
        self.lines[1] = score(1, 98304, 100000, CUTOFF-1)
        data = analyze("\n".join(self.lines))
        self.assertEqual(data["groups"]["all_below"], 1)
        self.assertEqual(data["below_accepted"], 1)

    def test_eight_position_boundary(self):
        sizes = (8, 5, 5, 4)
        lines = []
        for g, n in enumerate(sizes, start=1):
            low = 2 if g == 2 else 1
            lines.extend(score(i, i, i, CUTOFF - int(i < low)) for i in range(n))
            lines.extend(event(i, i, 1, g, n) for i in range(n))
        layout = frozen_layout(lines, {"full_groups": 1})
        self.assertEqual(layout["full_widths"], {"16": 1})
        self.assertEqual(layout["full_widths_after_cut"], {"15": 1})
        self.assertEqual(layout["all_groups_over_eight"], 3)
        self.assertEqual(layout["all_groups_moved_to_eight_or_fewer"], 1)

    def test_bad_rows(self):
        for bad in ["", score(0, 5, 4, CUTOFF), score(0, 4, 5, CUTOFF),
                    score(0, 4, 4, 0), score(0, 4, 4, 0x7FC00000),
                    score(1, 4, 4, CUTOFF), score(0, 99328, 4, CUTOFF),
                    self.lines[0].replace("8192", "8193")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze("\n".join([bad] + self.lines[1:]))
        with self.assertRaises(ValueError):
            analyze("\n".join(self.lines + self.lines[:2]))



class TestVectorPasses(unittest.TestCase):
    def test_partition_boundary_and_witness(self):
        events = []
        for gid, width in enumerate((8, 9, 16), 1):
            pos = 0
            for i in range(8):
                length = 1 + (i < width - 8)
                events.append(f"G01_DRAFT {gid} 8 {i} {pos} {i} 8192 {length}")
                pos += length
            events.append(f"LIE_QWEN_MTP_BATCH_WITNESS sessions=8 target_rows={width}")
        result = pass_widths(events)
        self.assertEqual(result["partitions_at_eight"], 5)
        self.assertEqual(result["vector_positions"], 33)
        for trial in (events[:-1], events + events[-1:],
                      events[:-1] + [events[-1].replace("16", "15")]):
            with self.assertRaises(ValueError):
                pass_widths(trial)


class TestAppliedFilter(unittest.TestCase):
    def setUp(self):
        # The request index and resolved user are deliberately different.
        self.trace = [(1, 1, 8195, 1, 1, 100, -1, 0), (1, 0, 8192, 2, 2, 100, 4, 0)]
        self.ids = [[100, 4], [1, 5, 2, 100, 13]]
        self.lines = [f"LIE_QWEN_MTP_FILTER 2 0 0 8195 13 {CUTOFF-1} 0",
                      f"LIE_QWEN_MTP_FILTER 2 1 1 8192 4 {CUTOFF} 1",
                      event(0, -1, 1), event(1, 4, 2)]

    def test_dropped_hit_and_exact_cutoff(self):
        result = filtered_layout(self.lines, self.trace, self.ids)
        self.assertEqual(result["counts"], dict(kept=1, dropped=1, kept_hit=1, dropped_hit=1))
        self.assertEqual(result["mixed_groups"], 1)
        self.assertEqual(result["unscored_offers"], 0)

    def test_reject_incomplete_or_corrupt_decisions(self):
        for i in range(1, 8):
            bad = self.lines.copy()
            fields = bad[1].split()
            fields[i] = str(int(fields[i])-1)
            bad[1] = " ".join(fields)
            with self.assertRaises(ValueError, msg=f"field {i}"):
                filtered_layout(bad, self.trace, self.ids)
        for lines in (self.lines[1:], self.lines + self.lines[:1],
                      self.lines[:1] + self.lines[2:3] + self.lines[1:2] + self.lines[3:]):
            with self.assertRaises(ValueError):
                filtered_layout(lines, self.trace, self.ids)

    def test_final_anchor_does_not_need_a_score(self):
        trace = [self.trace[1], (1, 1, 8319, 1, 1, 13, -1, 0)]
        result = filtered_layout(self.lines[2:], trace, self.ids)
        self.assertEqual(result["unscored_offers"], 1)
        self.assertEqual(result["counts"], {})


class WideQ4(unittest.TestCase):
    def test_equal_slot_mask_and_overflow(self):
        # Ten duplicate slots per position share one entry. Position
        # nine starts a new group. The driver can append in either order.
        line = "G01_Q4_GROUPS 9 2 " + "7 " * 90
        self.assertEqual(descriptor(line + "80:1 0:8"), (9, {1: 1, 8: 1}))
        for invalid in ("80:1 0:7", "80:1 80:1", "70:1 0:8", "0:8"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                descriptor(line + invalid)

    def test_negative_slot_and_bad_expert(self):
        line = "G01_Q4_GROUPS 9 3 -1 " + "7 " * 89 + "80:1 0:0 1:8"
        self.assertEqual(descriptor(line), (9, {0: 1, 1: 1, 8: 1}))
        for invalid in ("512", "-2"):
            with self.assertRaises(ValueError):
                descriptor(line.replace("-1", invalid))

    def test_extra_call_is_accounted_for_separately(self):
        body = [(16, {})] * 48
        extra = [(9, {})]
        self.assertEqual(partition(extra + body, 16), (extra, body))
        self.assertEqual(partition(body, 16), ([], body))
        for invalid in (body[1:], body + extra, extra + body[1:], extra * 2 + body, body * 2):
            with self.assertRaises(ValueError):
                partition(invalid, 16)
        with self.assertRaises(ValueError):
            partition(extra * 49, 9)

    def test_dispatch_width_and_grid(self):
        kernel = "moe_vector::mul_mat_vec_moe_batch<false>"
        args = (kernel, (20480, 32, 1), (64, 1, 1))
        self.assertEqual(moe_family(16, *args), "gate_shared")
        for flag, group in (("false", "gate_shared"), ("true", "gate_single")):
            split = f"moe_vector::mul_mat_vec_moe_batch<{flag}, false>"
            self.assertEqual(moe_family(16, split, *args[1:]), group)
        with self.assertRaises(ValueError):
            moe_family(16, "moe_vector::mul_mat_vec_moe_batch<false, true>", *args[1:])
        with self.assertRaises(ValueError):
            moe_family(8, *args)
        with self.assertRaises(ValueError):
            moe_family(16, kernel, (20480, 80, 1), args[-1])


class GateComparison(unittest.TestCase):
    def test_orders_are_independent(self):
        rows = [f"timing captured {i} 30 {31 if i%2 else 28}" for i in range(16)]
        summary = recorded_trials(rows, "captured")
        self.assertEqual(summary["wins"], 8)
        self.assertLess(summary["paired_pct"], 0)
        self.assertFalse(summary["lower_in_both_orders"])
        self.assertTrue(recorded_trials([r.replace(" 31", " 29") for r in rows],
                                        "captured")["lower_in_both_orders"])

    def test_bad_event_samples(self):
        rows = [f"timing captured {i} 30 29" for i in range(16)]
        for bad in (rows[:-1], rows[::-1], rows + rows, ["timing captured 0 nan 1"] + rows[1:],
                    ["timing pairs 0 30 29"] + rows[1:], ["timing captured 0 30 0"] + rows[1:]):
            with self.assertRaises(ValueError):
                recorded_trials(bad, "captured")

    def test_host_selection_and_storage(self):
        storage = "LIE_QWEN_ROW_STORAGE selected=1 reused=1 bytes=102400491520 copy_ns=0 verify_ns=0"
        marker = "G01_GATE width=16 k=2560 m=640 used=10 stride=80 single_pass=1"
        selected([storage, marker], "1")
        for bad in ([storage], [storage, marker, marker], [storage, marker, "G01_Q4_GROUPS 16"],
                    [storage, marker, marker[:-1]+"0"], [storage, marker, "G01_INVALID target fallback"],
                    [storage, marker[:-1]+"0"], [storage.replace("reused=1", "reused=0"), marker]):
            with self.assertRaises(ValueError):
                selected(bad, "1")


if __name__ == "__main__":
    unittest.main()
