# SPDX-License-Identifier: MIT
"""Counterexamples for the 32K prefill extension."""
from copy import deepcopy
from unittest import TestCase

from c1_q2_boundary import submissions
from c1_q2_routes32 import compare, DEPTHS, ORDER


def lines(arm):
    for depth in DEPTHS:
        active = depth <= 12288 or arm != "control"
        panels = 36 if active else 0
        counts = "0 46 46" if active and (depth > 2048 or arm == "ar") else "46 0 0"
        yield f"G01_CHUNK {depth} 0 {panels} {counts}"
        if depth < 8192:
            continue
        sections = 128 if arm == "ar" else 135
        for i in range(sections):
            yield f"G01_PART {i} 3 {i} 4 1 4 16 {'1'*64}"
        yield f"G01_HC {counts} {sections} 248320 {'2'*64}"


class ExtendedRoutes(TestCase):
    def setUp(self):
        self.probes = {k: submissions(list(lines(k)), "ar" if k == "ar" else "both", frontiers=DEPTHS)
                       for k in ORDER}
        self.prior = {k: deepcopy(dict(calls=self.probes[a]["calls"][:6], state=self.probes[a]["state"][:3]))
                      for k, a in (("ar", "ar"), ("both", "control"))}

    def test_require_every_route_from_14k_to_32k(self):
        self.assertTrue(all(compare(self.probes, self.prior).values()))
        for arm in ORDER:
            for i in range(6, 16):
                self.probes[arm]["calls"][i][0] += 1
                self.assertFalse(compare(self.probes, self.prior)[arm])
                self.probes[arm]["calls"][i][0] -= 1

    def test_check_logits_and_predictor_state_at_each_boundary(self):
        for arm, field, key in (("extended", "state_sha256", "mtp_state"),
                                ("ar", "logits", "logits"), ("control", "logits", "logits")):
            for row in self.probes[arm]["state"]:
                old, row[field] = row[field], "x"
                self.assertFalse(compare(self.probes, self.prior)[key])
                row[field] = old

    def test_do_not_silently_change_the_short_route(self):
        self.probes["extended"]["calls"][0] = [36, 0, 46, 46]
        self.assertFalse(compare(self.probes, self.prior)["through_12k"])

    def test_truncation_cannot_pass(self):
        self.probes["ar"]["state"].pop()
        with self.assertRaises(ValueError):
            compare(self.probes, self.prior)
        trace = list(lines("ar"))
        last = next(i for i, line in enumerate(trace) if line.startswith("G01_CHUNK 32768 "))
        for stop in (last, len(trace) - 1):
            with self.subTest(stop=stop), self.assertRaises(ValueError):
                submissions(trace[:stop], "ar", frontiers=DEPTHS)
        # A caller requesting the original 12K window must reject a longer probe.
        with self.assertRaises(ValueError):
            submissions(trace, "ar")
