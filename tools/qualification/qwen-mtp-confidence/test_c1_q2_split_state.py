# SPDX-License-Identifier: MIT
"""Counterexamples for independent first and late Q2 dispatch selection."""
from copy import deepcopy
from unittest import TestCase

from c1_q2_split_state import DEPTHS, FIRST, LATE, ORDER, check_switches, compare


def fixture(arm):
    # Derive the admitted calls per arm independently of the reader.
    panel = [36, 0, 46, 46]
    calls = [panel] * 16
    if arm in ("control", "first"):
        calls[6:] = [[0, 46, 0, 0]] * 10
    if arm in ("control", "late"):
        calls[0] = [36, 46, 0, 0]
    state = [dict(logits=str(n), sections=128 if arm == "ar" else 135,
                  calls=c[1:], state_sha256=("ar" if arm == "ar" else "mtp") + str(n))
             for n, c in zip(DEPTHS, calls, strict=True)]
    return dict(calls=calls, state=state)


class SplitState(TestCase):
    def setUp(self):
        self.probes = {arm: fixture(arm) for arm in ORDER}
        self.cold = {k: dict(calls=v["calls"][:2], state=v["state"][:2])
                     for k, v in deepcopy(self.probes).items() if k in ("ar", "control", "first")}
        self.late = {("extended" if k == "late" else k): dict(calls=v["calls"], state=v["state"][3:])
                     for k, v in deepcopy(self.probes).items() if k in ("ar", "control", "late")}

    def verdict(self):
        return compare(self.probes, self.cold, self.late)

    def test_exact_profiles(self):
        self.assertTrue(all(self.verdict().values()))
        for arm, keys in zip(ORDER, [(FIRST, LATE), (), (FIRST,), (LATE,), (FIRST, LATE)], strict=True):
            flags = dict.fromkeys(keys, "1")
            check_switches(arm, flags, {})
            for key in (FIRST, LATE, "G01_TRIAL32_HC"):
                with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                    check_switches(arm, {**flags, key: "0"}, {})

    def test_one_unexpected_frontier(self):
        for arm in ORDER:
            probe = self.probes[arm]
            for i, calls in enumerate(probe["calls"]):
                with self.subTest(arm=arm, depth=DEPTHS[i]):
                    probe["calls"][i] = [36-calls[0], *calls[1:]]
                    self.assertFalse(self.verdict()["routes"])
                    probe["calls"][i] = calls

    def test_uncaptured_intermediate_state(self):
        # The old probes skipped 6K. The new comparison must cover it.
        sample = self.probes["both"]["state"][2]
        sample["state_sha256"] = "wrong"
        self.assertFalse(self.verdict()["mtp_state"])
        self.assertTrue(self.verdict()["logits"])
        sample["logits"] = "wrong"
        self.assertFalse(self.verdict()["logits"])

    def test_shared_drift_against_private_probes(self):
        for arm in ORDER[1:]:
            self.probes[arm]["state"][0]["state_sha256"] = "shared"
            self.probes[arm]["state"][-1]["state_sha256"] = "shared"
        checks = self.verdict()
        self.assertTrue(checks["mtp_state"])
        self.assertFalse(checks["previous_first"])
        self.assertFalse(checks["previous_late"])

    def test_wrong_section_count(self):
        self.probes["control"]["state"][1]["sections"] = 128
        with self.assertRaises(ValueError):
            self.verdict()

    def test_missing_arm_or_boundary(self):
        arm = self.probes.pop("late")
        with self.assertRaises(ValueError):
            self.verdict()
        self.probes["late"] = arm
        arm["state"].pop()
        with self.assertRaises(ValueError):
            self.verdict()
