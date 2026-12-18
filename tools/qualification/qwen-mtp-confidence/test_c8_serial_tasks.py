# SPDX-License-Identifier: MIT
"""Counterexamples for stop-aware accounting and token-based grading."""
import unittest

from c8_serial_tasks import reconcile
from c8_serial_task_result import BYTES, decode
from gdn_quality import score
from test_c8_serial import events


def terminal():
    trace = []
    for line in events():
        if line.startswith("G01_HTTP") and line.split()[3] == "13" and line.split()[6] == "8":
            trace.append(line)
            break
        trace.append(line)
    rows = " ".join(f"{i} {8200-i} {{size}} 0" for i in range(1, 9))
    trace.append("G01_HTTP trace 200 3 0 8 "+rows.format(size=2))
    trace.append("G01_HTTP trace 201 4 0 8 "+rows.format(size=0))
    jobs = [dict(output_tokens=8-i, decode_calls=9-i, finish="stop") for i in range(1, 9)]
    return trace, jobs


class StopAware(unittest.TestCase):
    def test_stop_only(self):
        self.assertEqual(reconcile(*terminal()), [1]*8)

    def test_length_is_not_stop(self):
        lines, jobs = terminal()
        jobs[0]["finish"] = "length"
        with self.assertRaisesRegex(ValueError, "terminal accounting"):
            reconcile(lines, jobs)

    def test_decode_after_stop(self):
        lines, jobs = terminal()
        with self.assertRaisesRegex(ValueError, "initial position"):
            reconcile(lines+[lines[-2]], jobs)

    def test_unmatched_credit(self):
        lines, jobs = terminal()
        with self.assertRaisesRegex(ValueError, "incomplete decode"):
            reconcile(lines[:-1], jobs)

    def test_lost_token(self):
        lines, jobs = terminal()
        jobs[1]["output_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "terminal accounting"):
            reconcile(lines, jobs)

    def test_no_missing_initial_row(self):
        lines, jobs = terminal()
        lines[-2] = "G01_HTTP trace 200 3 0 1 1 8199 2 0"
        with self.assertRaisesRegex(ValueError, "missing initial decoder"):
            reconcile(lines, jobs)

    def test_byte_pieces(self):
        inverse = {b: ch for ch, b in BYTES.items()}
        vocab = [inverse[b] for b in range(256)]
        text = decode(vocab, list('[1, "è"]\n'.encode()))
        self.assertEqual(score(text, [1, "è"]), "pass")
        self.assertEqual(score(text, [True, "è"]), "value")
        self.assertEqual(score(text+"!", [1, "è"]), "format")
        with self.assertRaisesRegex(ValueError, "invalid token"):
            decode(vocab, [-1])
        with self.assertRaises(UnicodeDecodeError):
            decode(vocab, [195])
