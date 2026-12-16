# SPDX-License-Identifier: MIT
from copy import deepcopy
import unittest

from c1_ssm_auto import verify_images, verify_launches, verify_work
from c1_ssm_walk import ARMS, ORDERS, panel


class AutomaticSelection(unittest.TestCase):
    def test_constant_drift_and_client_mismatch(self):
        proof = dict(hip="same", binaries={k: dict(hip="same") for k in ("bench", "server")},
                     audit=dict(images=47, identical_allocated={".text": 47, ".rodata": 47}))
        verify_images(proof)
        for section in (".text", ".rodata"):
            altered = deepcopy(proof)
            altered["audit"]["identical_allocated"][section] -= 1
            with self.subTest(section=section), self.assertRaises(ValueError):
                verify_images(altered)
        proof["binaries"]["server"]["hip"] = "other"
        with self.assertRaises(ValueError):
            verify_images(proof)

    def test_equal_arms_without_release_overrides(self):
        old = "/trial/old/bench"
        prior = dict(label="old", assets={"bench": dict(path=old)}, work=[
            dict(name="preflight-bench", argv=[old, "--build-info"], env={"mask": "1"}),
            dict(name="timing-q2-ar-base-a", argv=[old, "--ctx-max", "8192"], env={"fused": "1"}),
            dict(name="trace-q2-ar-joint", argv=["prof", "--", old], env={panel.SWITCH: "1"})])
        assets = {k: dict(path="/trial/new/"+k) for k in ARMS}
        work = [dict(name="preflight-"+k, argv=[assets[k]["path"], "--build-info"], env={"mask": "1"})
                for k in ARMS]
        work.append(dict(name="timing-q2-ar-base-a", argv=["/trial/new/base", "--ctx-max", "8192"],
                         env={"fused": "1"}))
        work.append(dict(name="trace-q2-ar-joint", argv=["prof", "--", "/trial/new/joint"], env={"fused": "1"}))
        plan = dict(label="new", assets=assets, work=work)
        verify_work(plan, prior)
        for i, key, value in [(0, "env", {}), (2, "argv", [old, "--ctx-max", "8192"]),
                              (3, "env", {"fused": "1", panel.SWITCH: "1"})]:
            changed = deepcopy(plan)
            changed["work"][i][key] = value
            with self.subTest(case=i), self.assertRaises(ValueError):
                verify_work(changed, prior)

    def test_launch_equivalence_is_per_frontier_and_mode(self):
        original = dict(results={k: dict(traces={a: [dict(signature=(k, a, i)) for i in range(4)]
                                                for a in ARMS}) for k in ORDERS})
        self.assertEqual(verify_launches(original, original), 16)
        for k in ORDERS:
            for a in ARMS:
                for i in range(4):
                    altered = deepcopy(original)
                    altered["results"][k]["traces"][a][i]["signature"] = "wrong grid"
                    with self.subTest(mode=k, arm=a, i=i), self.assertRaisesRegex(ValueError, "unmatched"):
                        verify_launches(original, altered)
