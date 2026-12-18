# SPDX-License-Identifier: MIT
"""Counterexamples for the incremental cost and width measurements."""
import unittest

from c8_width_cost import ledger, summary, timeline
from c8_width_probe import costs, corrected_reviewer


def fixture():
    # Eight staggered users, each emitting one token on 128 consecutive calls.
    lines = []
    times = [0]*8
    for i in range(135):
        duration = 10+i
        fields = []
        for j in range(8):
            if j <= i < j+128:
                fields.extend((j+1, 8192+i-j+1, 1, 0))
                times[j] += duration
        lines.append(f"G01_COST {i+1} {duration}")
        lines.append(f"G01_HTTP trace {i+1} 4 0 {len(fields)//4} "+" ".join(map(str, fields)))
    jobs = [dict(user=i, decode_ns=dt, decode_calls=128, output_tokens=128)
            for i, dt in enumerate(times)]
    ns = sum(range(10, 145))
    sample = dict(decode_service=dict(duration_ns=ns, calls=135, tokens=1024),
                  decode_batches=133, decode_single_calls=2, decode_batch_rows=1022,
                  diagnostics=dict(valid=True, decode_ns=ns))
    return lines, jobs, sample


class WidthCost(unittest.TestCase):
    def test_strict_separation(self):
        source = '''events = trace(lines, 128 if mode == "ar" else 135)
costs(lines, jobs, row["decode_service"])'''
        lines, jobs, sample = fixture()
        lines.append("G01_FOREIGN 1")
        observed = []
        exec(corrected_reviewer(source), dict(trace=lambda rows, _: observed.extend(rows),
             lines=lines, mode="ar", costs=costs, jobs=jobs, row=sample))
        self.assertEqual(observed, [s for s in lines if not s.startswith("G01_COST ")])
        self.assertIn("G01_FOREIGN 1", observed)
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            corrected_reviewer(source.splitlines()[0])

    def test_accounting(self):
        lines, jobs, sample = fixture()
        trace = timeline(lines)
        stages = costs(lines, jobs, sample["decode_service"])
        self.assertEqual([len(s) for s in stages.values()], [7, 121, 7])
        self.assertEqual([v["tokens"] for v in trace["stages"].values()], [28, 968, 28])
        trial = ledger(jobs, sample, trace)
        data = summary([trial, trial])
        self.assertAlmostEqual(data["mean_rows"], 1024/135)
        self.assertAlmostEqual(data["service_ms"], data["selected_ms"]+data["unselected_ms"])
        self.assertAlmostEqual(data["service_ms"], sum(range(10, 145))/1e6)

    def test_hold_prompt_order(self):
        lines, _, _ = fixture()
        lines[1] = "G01_HTTP trace 1 4 0 1 2 8193 1 0"
        with self.assertRaisesRegex(ValueError, "hole"):
            timeline(lines)

    def test_lost_sample(self):
        lines, jobs, sample = fixture()
        for first in ("G01_COST 2 10", "G01_COST 1 0", "G01_COST 1 9"):
            with self.assertRaises(ValueError):
                costs([first, *lines[1:]], jobs, sample["decode_service"])

    def test_permutation_preserves_shared_time(self):
        lines, jobs, sample = fixture()
        lines[0], lines[2] = "G01_COST 1 11", "G01_COST 2 10"
        with self.assertRaisesRegex(ValueError, "row clocks"):
            costs(lines, jobs, sample["decode_service"])

    def test_duration_counted_once(self):
        lines, jobs, sample = fixture()
        sample["decode_service"]["duration_ns"] = sum(j["decode_ns"] for j in jobs)
        with self.assertRaisesRegex(ValueError, "clocks"):
            ledger(jobs, sample, timeline(lines))

    def test_singles_counted(self):
        lines, jobs, sample = fixture()
        sample["decode_single_calls"] = 0
        with self.assertRaisesRegex(ValueError, "batch accounting"):
            ledger(jobs, sample, timeline(lines))
