# SPDX-License-Identifier: MIT
"""CPU trace controls for the HTTP cold-prefill audit."""
import json
import unittest

from seed_peers.serving import trace


def events():
    return [('admitted', 1), ('cold_acquired', 1), ('prefill_begin', 1), ('prefill_end', 1),
            ('cold_released', 1), ('decode_begin', 1), ('admitted', 2), ('decode_end', 1),
            ('cold_acquired', 2), ('prefill_begin', 2), ('prefill_end', 2), ('prefill_begin', 2),
            ('prefill_end', 2), ('cold_released', 2), ('retired', 2), ('decode_begin', 1),
            ('decode_end', 1), ('retired', 1)]


def records(sequence, lost=0):
    positions = {}
    for index, (kind, job) in enumerate(sequence, 1):
        start = positions.get(job, 0)
        if kind == 'prefill_end':
            positions[job] = start + 512
        yield json.dumps(dict(serial=index, clock_valid=1, ns=index, kind=kind,
                              rows=[[job, start, 512, 0]], status=0))
    yield json.dumps(dict(finished=True, mode=2, records=len(sequence), dropped=lost, pending=0, exact=1))


class Serving(unittest.TestCase):
    def test_disconnect_after_successful_prefill_requires_the_affected_decoder(self):
        rows = [json.loads(row) for row in records(events())]
        rows[-2]["status"] = 4
        lines = list(map(json.dumps, rows))
        trace(lines, decode_cancel=1)
        for victim in (None, 2, 3):
            with self.assertRaises(AssertionError):
                trace(lines, decode_cancel=victim)

    def test_in_flight_batch_finishes_before_exclusive(self):
        jobs, starts, _, releases, _, decodes = trace(records(events()))
        self.assertEqual(jobs, [1, 2])
        self.assertEqual(len(starts[2]), 2)
        self.assertGreater(decodes[-1][0], releases[2]['serial'])

    def test_no_interleaving_between_chunks(self):
        for kind in ('decode_begin', 'prefill_begin', 'cold_acquired', 'prefill_reused'):
            sequence = events()
            sequence.insert(11, (kind, 1))
            with self.subTest(kind=kind), self.assertRaises(AssertionError):
                trace(records(sequence))

    def test_exclusive_waits_for_dispatch_return(self):
        sequence = events()
        sequence[7], sequence[8] = sequence[8], sequence[7]
        with self.assertRaises(AssertionError):
            trace(records(sequence))

    def test_incomplete_or_lossy_is_inconclusive(self):
        for sequence, lost in [(events()[:-1], 0), (events(), 1)]:
            with self.assertRaises(AssertionError):
                trace(records(sequence, lost))


if __name__ == '__main__':
    unittest.main()
