# SPDX-License-Identifier: MIT
"""Receipt checks only. These events do not execute an inference."""
import unittest

from segments_review import sessions


def records(mode):
    layers = 13 if mode == "mtp" else 12
    size = layers * 2560 * 16384
    logical = layers * (2048 * 262273 + 512 * 524288)
    lines = []
    for depth in range(2048, 20481, 2048):
        if depth >= 12288:
            prev = 12288 if depth <= 14336 else 0
            end = depth - 2048
            if depth == 12288:
                end = depth + (3 if mode == "mtp" else 1)
            elif depth == 14336:
                end = depth
            lines.append(f"G01_GROW previous={prev} end={end} segments=2 added={size} "
                         f"start={depth} stop={depth+47}")
        lines.append(f"G01_CONTEXT arrays={layers*3} logical={logical} first={size} "
                     f"high={depth+128} segments={1+(depth>=12288)}")
    return lines


class GrowthReview(unittest.TestCase):
    def test_depths_and_phases(self):
        for mode in ("ar", "mtp"):
            result = sessions(records(mode), mode, True)
            self.assertEqual(len(result), 10)
            self.assertEqual([r["growth"]["phase"] for r in result if r["growth"]],
                             ["decode", "prefill", "restore", "restore", "restore"])
            self.assertEqual(result[-1]["growth"]["end"], 18432)
            self.assertEqual(result[-1]["mapped"], result[0]["mapped"]*2)
            self.assertEqual(sessions([], mode, False), [])

    def test_missing_extra_fabricated_and_unexpected(self):
        lines = records("ar")
        for changed in (lines[1:], lines + lines[-1:], lines[::-1], records("mtp"),
                        lines[:5] + lines[6:], lines[:-2] + [lines[-2].replace("18432", "16384"), lines[-1]],
                        [r.replace("segments=2", "segments=3") for r in lines],
                        [r.replace("added=503316480", "added=9666846720") for r in lines],
                        [r.replace("end=12289", "end=12288") for r in lines]):
            with self.assertRaises((AssertionError, IndexError)):
                sessions(changed, "ar", True)
        with self.assertRaises(AssertionError):
            sessions(lines, "ar", False)
