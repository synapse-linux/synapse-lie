# SPDX-License-Identifier: MIT
"""Check the exact standalone reviewer used for the C1 diagnostic."""
from pathlib import Path
import runpy
import unittest


here = Path(__file__).resolve().parent
script = runpy.run_path(str(here/"review.py"))["compose"]()
scope = {"__name__": "fixture"}
exec(compile(script, "review.py", "exec"), scope)
lifetimes = scope["lifetimes"]


def fixture(mode, sized):
    rows = []
    layers = 12 + int(mode == "mtp")
    logical = layers * (2048*262273 + 512*524288)
    for n in range(2048, 20481, 2048):
        stride = 32768 if sized and n >= 12288 else 16384
        size = layers * 2560 * stride
        count = 1 + int(not sized and n >= 12288)
        rows.append(f"G01_ACQUIRE [{n},128,{stride},{n-32},{n-5},0]")
        if count == 2:
            prev = 12288 if n <= 14336 else 0
            end = n+1 if n == 12288 else n if n == 14336 else n-2048
            rows.append(f"G01_GROW previous={prev} end={end} segments=2 added={size} "
                        f"start={n} stop={n+47}")
        rows.append(f"G01_CONTEXT arrays={layers*3} logical={logical} first={size} "
                    f"high={n+128} segments={count}")
        rows.append(f"G01_CLOSE [{n+501},{n+524},0,0]")
    return rows


class LifecycleReview(unittest.TestCase):
    def test_equal_high_water_and_cost_accounting(self):
        for mode in ("ar", "mtp"):
            fixed, sized = [lifetimes(fixture(mode, hint), mode, hint) for hint in (False, True)]
            self.assertEqual(len(fixed), 10)
            for x, y in zip(fixed, sized, strict=True):
                self.assertEqual(x["mapped"], y["mapped"])
                self.assertEqual((x["acquire_ns"], y["close_ns"]), (27, 23))
                self.assertIsNone(y["growth"])
                self.assertEqual(y["stride"], 32768 if x["growth"] else 16384)

    def test_missing_stale_or_retained(self):
        for sized in (False, True):
            rows = fixture("ar", sized)
            for bad in (rows[:-1], rows + rows[-1:], rows[::-1], fixture("ar", not sized),
                        [r.replace(",0,0]", ",0,1]") for r in rows],
                        [r.replace(",128,", ",129,") for r in rows],
                        [r.replace(",2016,", ",2043,") for r in rows],
                        [r.replace("high=2176", "high=2177") for r in rows]):
                with self.assertRaises((AssertionError, IndexError)):
                    lifetimes(bad, "ar", sized)

    def test_growth_cannot_precede_creation(self):
        rows = [r.replace("start=12288", "start=12220") for r in fixture("mtp", False)]
        with self.assertRaises(AssertionError):
            lifetimes(rows, "mtp", False)
