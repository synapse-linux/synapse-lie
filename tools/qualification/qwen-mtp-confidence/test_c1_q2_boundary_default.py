# SPDX-License-Identifier: MIT
"""Exercise automatic continuation versus explicit opt-outs without a GPU."""
from copy import deepcopy
from unittest import TestCase

from c1_q2_boundary import PROBES
from c1_q2_boundary_default import ORDER, check_controls, switches
from c1_q2_integrated import FLAGS


class DefaultTest(TestCase):
    def test_exact_environment(self):
        panel, hc = FLAGS+"PANEL16", FLAGS+"HC"
        # AR and MTP default have no environment switches.
        valid = ({}, {panel: "0", hc: "0"}, {hc: "0"}, {panel: "0"}, {})
        for arm, expected in zip(ORDER, valid, strict=True):
            switches(expected, arm)
            for env in (*valid, {panel: "1"}, {hc: "1"}, {**expected, "G01_OVERRIDE": "1"}):
                if env != expected:
                    with self.assertRaises(ValueError):
                        switches(env, arm)

    def test_never_compare_automatic_against_the_old_control(self):
        old = {key: dict(calls=[i], state=[str(i)]) for i, key in enumerate(PROBES)}
        new = deepcopy(old)
        self.assertTrue(all(check_controls(new, old).values()))
        new["both"]["calls"][0] += 1
        self.assertFalse(check_controls(new, old)["default"])
        self.assertTrue(check_controls(new, old)["control"])
        new["auto"]["state"][0] = "different"
        self.assertFalse(check_controls(new, old)["control"])
        del new["hc"]
        with self.assertRaises(ValueError):
            check_controls(new, old)
