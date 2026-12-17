# SPDX-License-Identifier: MIT
import json
import unittest

from generate import generate
from review import WITNESS, compose


def rows(arm):
    for i in range(10):
        yield "G01_ACQUIRE []"
        panel = 36 if i < 4 or arm in ("panel", "both") else 0
        residual = 47 if i < 4 or arm in ("hc", "both") else 0
        yield "G01_LATE " + json.dumps([i*2048, int(i >= 4), panel, residual])
        yield "G01_CLOSE []"


class Dispatch(unittest.TestCase):
    def test_pins(self):
        for fn in (generate, compose):
            with self.assertRaises(ValueError):
                fn(b"modified source")

    def test_witness(self):
        scope = {"json": json}
        exec(WITNESS, scope)
        dispatch = scope["dispatch"]
        for arm in ("base", "panel", "hc", "both"):
            self.assertEqual(len(dispatch(rows(arm), arm)), 10)
        seq = list(rows("base"))
        for bad in (seq[3:], seq*2, seq[3:]+seq[:3], list(rows("hc")), list(rows("panel")),
                    seq[:1]+["G01_LATE [0,0,49,47]"]+seq[2:]):
            with self.assertRaises(AssertionError):
                dispatch(bad, "base")
