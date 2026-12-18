# SPDX-License-Identifier: MIT
from copy import deepcopy
import unittest

from c1_ssm_auto_quality import PANEL, SWITCH, matched_answers, table, verify_automatic
from c1_task_replay import TASKS


class AutomaticHTTP(unittest.TestCase):
    def test_only_opt_out_controls_may_force_an_override(self):
        for mode in ("ar", "mtp"):
            label = "q2-" + mode
            bench = dict(work=[dict(name="timing-" + label + "-joint-a",
                                    env={"fused": "1", "LIE_BENCH_FORCE_SNAPSHOT": "1"})])
            for arm, before, now in (("base", {}, {PANEL:"0", SWITCH:"0"}),
                                     ("control", {PANEL:"1"}, {SWITCH:"0"}),
                                     ("quad", {PANEL:"1", SWITCH:"1"}, {})):
                name = "quality-" + label + "-" + arm
                previous = dict(work=[dict(name=name, env={"fused":"1", **before})])
                step = dict(name=name, env={"fused":"1", **now})
                verify_automatic(step, bench, previous, label, arm)
                for key in ("fused", PANEL, SWITCH):
                    changed = deepcopy(step)
                    changed["env"][key] = "0" if key == "fused" else "1"
                    with self.subTest(mode=mode, arm=arm, key=key), self.assertRaises(ValueError):
                        verify_automatic(changed, bench, previous, label, arm)

    def test_each_of_eighteen_answers_contributes_once(self):
        data = dict(inputs={}, physical={}, cases={})
        for mode in ("ar", "mtp"):
            for suffix in ("", "-joint"):
                data["cases"]["q2-"+mode+suffix] = {
                    group: {t: dict(answer=[mode, suffix, group, t], calls=2, status=200, ok=True,
                                    completion=3, accepted=1, drafted=1) for t in TASKS}
                    for group in ("control", "candidate")}
        changed = deepcopy(data)
        changed["cases"]["q2-ar-joint"]["control"]["typed_tool"].update(ok=False, answer="wrong")
        changed["cases"]["q2-mtp"]["control"]["structured_math"]["calls"] += 1
        changed["cases"]["q2-mtp-joint"]["candidate"]["exact_recall"]["answer"] = "different"
        pairs = matched_answers(data, changed)
        self.assertEqual(len(set(table(dict(comparisons=pairs)))), 6)
        self.assertEqual(pairs["q2-ar-base"]["regressions"], ["typed_tool"])
        self.assertNotIn("structured_math", pairs["q2-mtp-control"]["identical_counts"])
        self.assertNotIn("exact_recall", pairs["q2-mtp-quad"]["identical_visible"])
        self.assertEqual(sum(len(x["identical_counts"]) for x in pairs.values()), 17)
        self.assertEqual(sum(len(x["identical_visible"]) for x in pairs.values()), 16)
        changed["physical"]["typed_tool"] = 1
        with self.assertRaisesRegex(ValueError, "fixture"):
            matched_answers(data, changed)
