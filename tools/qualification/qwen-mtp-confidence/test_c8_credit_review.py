# SPDX-License-Identifier: MIT
"""Counterexamples for the fixed-depth, eight-user review without model access."""
import unittest
from copy import deepcopy

from c8_credit_review import compare_dispatch, require_fixed_profile, reviewer


def calls():
    trace = []
    pos = [2048]*8
    for i in range(135):
        users = [u for u in range(1, min(i+1, 8)+1) if pos[u-1] < 2176]
        width = len(users)
        cursor = [pos[u-1] for u in users]
        credit = [min(2176-p, 8) for p in cursor]
        trace.append(dict(users=users, width=width, cursor=cursor, credit=credit,
                          target=sum(min(x, 2) for x in credit) if width > 1 else None,
                          emitted=[1]*width))
        for u in users:
            pos[u-1] += 1
    return trace


class FixedDepth(unittest.TestCase):
    def test_real_grants_and_per_row_budget(self):
        control = calls()
        candidate = deepcopy(control)
        candidate[8]["credit"][1] = 7
        self.assertEqual([x["call"] for x in compare_dispatch(control, candidate)], [9])
        candidate[8]["credit"][1] = 1
        with self.assertRaisesRegex(ValueError, "target"):
            compare_dispatch(control, candidate)
        candidate = deepcopy(control)
        candidate[127]["credit"][:2] = [2, 1]
        with self.assertRaisesRegex(ValueError, "credit"):
            compare_dispatch(control, candidate)
        candidate = deepcopy(control)
        candidate[0]["credit"][0] = 7
        with self.assertRaisesRegex(ValueError, "effective credit"):
            compare_dispatch(control, candidate)

    def test_same_error_in_both_traces(self):
        for key in ("cursor", "users", "emitted", "credit", "target", "width", "retirement"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                bad = calls()
                if key == "retirement":
                    bad.pop()
                elif key in ("width", "target"):
                    bad[8][key] -= 1
                else:
                    bad[8][key][0] = dict(cursor=2055, users=2, emitted=3, credit=0)[key]
                compare_dispatch(bad, bad)

    def test_reject_policy_changes(self):
        identity = dict(mode="mtp", generation=dict(temperature=0), mtp_draft_tokens_requested=0,
                        users=8, cohort_prompt_tokens=2048, prefill_capacity=2048,
                        scheduler_policy="cold-exclusive")
        env = dict(LIE_QWEN_MTP_DS4_DEPTH="2", LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT="0",
                   LIE_DIAG_QWEN_BATCH_TWO_DRAFTS="0", LIE_DIAG_QWEN_BATCH_WITNESS="1",
                   LIE_DIAG_QWEN_GDN_NARROW="0")
        plan = dict(expected={"q2-mtp":dict(identity=identity)},
                    work=[dict(name="q2-mtp-0-probe", env=env, argv=["--mtp"])])
        require_fixed_profile(plan)
        for key in [*env, "LIE_DIAG_QWEN_BATCH_COST_AWARE"]:
            bad = deepcopy(plan)
            bad["work"][0]["env"][key] = "0" if env.get(key) == "1" else "1"
            with self.subTest(flag=key), self.assertRaisesRegex(ValueError, "profile"):
                require_fixed_profile(bad)
        with self.assertRaisesRegex(ValueError, "base review"):
            reviewer("untrusted")
