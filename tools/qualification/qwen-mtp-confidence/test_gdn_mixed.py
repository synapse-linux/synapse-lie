# SPDX-License-Identifier: MIT
import unittest

from gdn_mixed import disconnect_proof
from gdn_serving import in_flight


class Mixed(unittest.TestCase):
    def setUp(self):
        self.victim = dict(sent_ns=20, closed_ns=21, frames=list(range(10, 18)))
        self.events = [
            dict(kind="decode_end", ns=16, serial=11, rows=[[i] for i in range(8)]),
            dict(kind="retired", ns=24, serial=12, status=4, rows=[[7]]),
            dict(kind="decode_begin", ns=25, serial=13, rows=[[i] for i in range(7)]),
            dict(kind="decode_end", ns=35, serial=14, rows=[[i, 1, 1, 0] for i in range(7)]),
        ]
        self.log = [f"G01_GDN {i} 15 finish {i} 0 1 2 1 0 1" for i in range(1, 9)]
        self.log.extend(f"G01_GDN {i+8} 28 flush {i} 1 0 48 0 0 1" for i in range(1, 8))

    def test_rejects_missing_pending_bank_or_missing_flush(self):
        self.assertEqual(disconnect_proof(self.events, self.log, self.victim, 7, True)["applied_on_return"], 7)
        for i in range(len(self.log)):
            with self.subTest(i=i), self.assertRaises(AssertionError):
                disconnect_proof(self.events, self.log[:i] + self.log[i+1:], self.victim, 7, True)

    def test_rejects_early_retirement_or_replaced_peer(self):
        with self.assertRaises(AssertionError):
            disconnect_proof(self.events, self.log, dict(self.victim, sent_ns=26, closed_ns=28), 7, True)
        self.events[2]["rows"][0][0] = 8
        with self.assertRaises(AssertionError):
            disconnect_proof(self.events, self.log, self.victim, 7, True)

    def test_disconnect_overlaps_final_wide_dispatch(self):
        begin = dict(kind="decode_begin", ns=19, serial=10, rows=[[i] for i in range(8)])
        end = dict(kind="decode_end", ns=23, serial=11,
                   rows=[[i, 1, 1, 0] for i in range(7)] + [[7, 1, 0, 4]])
        events = [begin, end, self.events[1]]
        self.assertEqual(in_flight(events, self.victim)["cancelled_job"], 7)
        with self.assertRaises(ValueError):
            in_flight(events, dict(self.victim, closed_ns=24))
        end["rows"][-1][2] = 1
        with self.assertRaises(ValueError):
            in_flight(events, self.victim)
