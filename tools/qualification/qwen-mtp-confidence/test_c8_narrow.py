# SPDX-License-Identifier: MIT
"""Counterexamples for the C8 width qualification, independent of GPU receipts."""
import unittest

from c8_narrow import commands, FLAG, ORDER
from c8_narrow_result import split
from c8_width_result import verify_transition


def synthetic(narrow):
    # Only the transition validator consumes this fragment. It is not a full
    # inference trace and cannot satisfy the independent review.
    lines = []
    tail = ["11222222", "12121122", "21222112", "222122-2", "12-122-2",
            "21-212-1", "11-211-1", "1--212-2", "2--111-2", "1---21-2",
            "----11-2", "----21--"]
    for i in range(1, 100):
        if i < 82:
            emitted = "1" * min(i, 8)
        elif i <= 93:
            emitted = tail[i-82]
        else:
            emitted = "----1---"
        short = {84: 7, 88: 2, 90: 4, 91: 1, 93: 6}.get(i)
        users = [(j, c) for j, c in enumerate(emitted, 1) if c != "-"]
        n = len(users)
        start = "".join(f" {j} {8319 if j == short else 8192} {1 if j == short else 2} 0" for j, _ in users)
        end = "".join(f" {j} 8320 {count} 0" for j, count in users)
        lines.append(f"G01_HTTP trace {i*2} 3 0 {n}"+start)
        if n > 1:
            rows = 2*n-int(bool(short))
            lines.append(f"LIE_QWEN_MTP_BATCH_WITNESS sessions={n} target_rows={rows}")
            if not short and (n == 8 or narrow):
                lines.append(f"LIE_QWEN_GDN_PAIR sessions={n} positions={rows}")
        lines.append(f"G01_HTTP trace {i*2+1} 4 0 {n}"+end)
    return lines


class Narrow(unittest.TestCase):
    def test_same_control(self):
        def step(name):
            return dict(name=name, env={}, argv=["/old/probe", "--output", f"/old/{name}.jsonl"])
        base = dict(label="old", work=[step(n) for n in ("preflight-probe", "q2-ar-0-probe", "q2-mtp-0-probe")])
        jobs = commands(base, "/new/probe", "new")
        self.assertEqual([j["name"] for j in jobs[1:]], list(ORDER))
        self.assertEqual([j["env"][FLAG] for j in jobs[1:]], list("0110"))
        self.assertTrue(all(j["argv"][-1] == f"/new/{j['name']}.jsonl" for j in jobs[1:]))
        self.assertTrue(all(not j["env"] for j in base["work"]))

    def test_dispatch(self):
        for narrow in (False, True):
            lines = synthetic(narrow)
            self.assertEqual(len(verify_transition(lines, narrow)), 87 if narrow else 76)
            with self.assertRaises(ValueError):
                verify_transition(lines, not narrow)

    def test_mixed_and_dropped(self):
        lines = synthetic(True)
        i = lines.index("LIE_QWEN_MTP_BATCH_WITNESS sessions=6 target_rows=11")
        j = lines.index("LIE_QWEN_GDN_PAIR sessions=7 positions=14")
        for changed in [lines[:i]+["LIE_QWEN_GDN_PAIR sessions=6 positions=12"]+lines[i:],
                        lines[:j]+lines[j+1:], lines[:j]+lines[j-1:],
                        [s.replace("3 8320 2 0", "3 8320 1 0") for s in lines]]:
            with self.assertRaises(ValueError):
                verify_transition(changed, True)

    def test_partition(self):
        rows = [[1, 1, i] for i in range(1, 100)]
        costs = dict(start=rows[:7], full=rows[7:84], tail=rows[84:])
        result = split(costs)
        self.assertEqual(result["falling"], dict(calls=5, tokens=5, ns=85+86+87+89+92))
        self.assertEqual(sum(r["ns"] for r in result.values()), sum(range(1, 100)))
        costs["tail"].pop()
        with self.assertRaises(ValueError):
            split(costs)
