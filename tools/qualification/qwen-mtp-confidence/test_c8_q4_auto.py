# SPDX-License-Identifier: MIT
"""Offline controls for the private C8 automatic selection observer."""
import unittest
from pathlib import Path

import c8_q4_auto as auto


class Automatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = auto.reviewer()

    def test_control_only_forces_off(self):
        dest = Path("/fixture/run")
        model = "/fixture/ds4-launcher/models/gguf/q4.gguf"
        steps = self.review.commands(dest, model)
        self.assertEqual([s["name"] for s in steps[1:]], list(auto.ORDER))
        for mode in ("ar", "mtp"):
            off, on = [next(s for s in steps if s["name"] == f"{mode}-{key}-a")
                       for key in ("off", "auto")]
            self.assertNotIn(self.review.SWITCH, on["env"])
            self.assertEqual(off["env"], {**on["env"], self.review.SWITCH: "0"})
            self.assertEqual([s.replace(off["name"], on["name"]) for s in off["argv"]], on["argv"])
            self.assertEqual("--mtp" in on["argv"], mode == "mtp")

    def test_all_owners(self):
        probe = self.review.observations
        yes = "G01_C8_AUTO [2048,12,12,12]\n"
        no = "G01_C8_AUTO [2048,0,0,0]\n"
        self.assertEqual(probe(yes*8, "mtp-auto-a"), [12]*8)
        self.assertEqual(probe(no*8, "ar-off-a"), [0]*8)
        for last in ("", no, yes*2, yes.replace("12]", "11]"), yes.replace("2048", "1024")):
            with self.assertRaises(ValueError):
                probe(yes*7+last, "ar-auto-a")
        with self.assertRaises(ValueError):
            probe(yes*8, "mtp-off-a")

    def test_tokens_and_drafts(self):
        trials = {name: dict(outputs=list(range(8)), counts=[int(name.startswith("mtp"))])
                  for name in auto.ORDER}
        self.review.compare(trials)
        for key in ("counts", "outputs"):
            row = {**trials["mtp-auto-a"], key: [99]}
            with self.assertRaises(ValueError):
                self.review.compare({**trials, "mtp-auto-a": row})
        trials.pop("ar-auto-a")
        with self.assertRaises(ValueError):
            self.review.compare(trials)


if __name__ == "__main__":
    unittest.main()
