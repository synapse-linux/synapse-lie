# SPDX-License-Identifier: MIT
"""CPU-only trace oracle checks. No execution of generated tool calls."""
import unittest

import c8_q4_http as audit


def sample(enabled):
    events = []
    serial = 0

    def event(kind, job, pos=0, size=0):
        nonlocal serial
        serial += 1
        events.append(f"G01_HTTP trace {serial} {kind} 0 1 {job} {pos} {size} 0")

    for job, length in enumerate(audit.TOKENS, start=1):
        event(audit.ADMIT, job)
        event(audit.ACQUIRE, job)
        for pos, size in ((0, 2048), (2048, length-2048)):
            event(audit.PP_BEGIN, job, pos, size)
            events.append(f"G01_HTTP begin {pos+size}")
            if enabled and not pos:
                events.extend(["G01_HTTP admitted", "G01_HTTP triple"]*12)
            events.append("G01_HTTP end 0")
            event(audit.PP_END, job, pos+size, size)
        event(audit.RELEASE, job, length)
        event(audit.TG_BEGIN, job, length, 1)
        event(audit.TG_END, job, length+1, 1)
        events.append(f"G01_HTTP id {job} 87")
        event(audit.RETIRED, job, length+1)
    return events


class TraceTest(unittest.TestCase):
    def test_both_arms(self):
        for enabled in (False, True):
            cell = audit.trace(sample(enabled), enabled)
            self.assertEqual(cell["triples"], 132 if enabled else 0)
            self.assertEqual(cell["ids"], [[87]]*11)

    def test_decode_between_chunks(self):
        rows = sample(False)
        index = next(i for i, line in enumerate(rows) if line.startswith("G01_HTTP trace 5 "))
        rows[index] = "G01_HTTP trace 5 3 0 1 1 2048 1 0"
        with self.assertRaisesRegex(ValueError, "during exclusive"):
            audit.trace(rows, False)

    def test_route_leak_and_gaps(self):
        rows = sample(True)
        with self.assertRaisesRegex(ValueError, "outside first chunk"):
            audit.trace(rows, False)
        rows.insert(rows.index("G01_HTTP begin 3051")+1, "G01_HTTP triple")
        with self.assertRaisesRegex(ValueError, "outside first chunk"):
            audit.trace(rows, True)
        with self.assertRaisesRegex(ValueError, "trace gap"):
            audit.trace(sample(True)[1:], True)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            audit.trace(sample(True)[:-1], True)

    def test_increment_is_not_a_complete_provider_prefix(self):
        rows = sample(False)
        rows[rows.index("G01_HTTP begin 3051")] = "G01_HTTP begin 1003"
        with self.assertRaisesRegex(ValueError, "unexpected provider prefill"):
            audit.trace(rows, False)

    def test_peer_cannot_advance_or_acquire_between_chunks(self):
        for kind, reason in ((audit.PP_BEGIN, "wrong cold chunk"),
                             (audit.ACQUIRE, "cold FIFO or overlap")):
            rows = sample(False)
            index = next(i for i, line in enumerate(rows) if line.startswith("G01_HTTP trace 5 "))
            rows[index] = f"G01_HTTP trace 5 {kind} 0 1 2 0 2048 0"
            with self.assertRaisesRegex(ValueError, reason):
                audit.trace(rows, False)

    def test_reject_early_release(self):
        rows = sample(False)
        index = next(i for i, line in enumerate(rows) if line.startswith("G01_HTTP trace 5 "))
        rows[index] = f"G01_HTTP trace 5 {audit.RELEASE} 0 1 1 2048 0 0"
        with self.assertRaisesRegex(ValueError, "early release"):
            audit.trace(rows, False)


if __name__ == "__main__":
    unittest.main()
