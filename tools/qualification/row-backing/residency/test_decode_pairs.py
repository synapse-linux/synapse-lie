# SPDX-License-Identifier: MIT
"""Paired reader diagnostics must compare the same decode work."""
import unittest
from copy import deepcopy


def calls():
    return [dict(position=2048+i, emitted=1, reserved=1, drafted=0, accepted=0,
                 service=20, offsets={i}, long_cold=0,
                 ticket=dict(exposed=1, cold_reads=0, cold=0)) for i in range(128)]


class PairedReads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import after discovery. The walk helpers have a second test_replay.
        from decode_pairs import compare
        cls.compare = staticmethod(compare)

    def test_strict_call_identity(self):
        a = calls()
        for key in ("position", "emitted", "reserved", "drafted", "accepted"):
            with self.subTest(key=key):
                b = deepcopy(a)
                b[2][key] += 1
                with self.assertRaisesRegex(ValueError, "different decode path"):
                    self.compare(a, b, 2048)
        with self.assertRaisesRegex(ValueError, "different decode path"):
            self.compare(a, a[:-1], 2048)

    def test_refuse_split_through_accepted_pair(self):
        a = calls()
        a[63].update(emitted=2, reserved=2, drafted=1, accepted=1)
        del a[64]
        with self.assertRaisesRegex(ValueError, "straddled split"):
            self.compare(a, a, 2048)

    def test_report_changed_offsets_and_charge_wait_once(self):
        a, b = calls(), calls()
        b[64]["offsets"] = {90, 91}
        b[64]["ticket"].update(exposed=12, cold_reads=2, cold=10)
        b[64]["long_cold"] = 9
        pair = self.compare(a, b, 2048)
        self.assertEqual(pair["offset_mismatches"], [2112])
        first, second = pair["halves"]
        self.assertEqual(first["a"], first["b"])
        self.assertEqual(second["a"]["touched_calls"], 0)
        self.assertEqual(second["b"], dict(service_ns=1280, wait_ns=75, reads=65,
                                           cold_reads=2, cold_ns=10, long_cold_ns=9,
                                           touched_calls=1))
