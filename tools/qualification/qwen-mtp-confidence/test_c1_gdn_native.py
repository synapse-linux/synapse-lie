# SPDX-License-Identifier: MIT
import unittest

from c1_gdn_auto import verify_traces
from c1_gdn_native import PANEL, SHAPES, SPLIT, SWITCH, surroundings
from c1_gdn_native_quality import verify_step


def dispatch(name, shape=(256, 1, 1, 256, 1, 1)):
    axes = [family + "_" + axis for family in ("Grid_Size", "Workgroup_Size") for axis in "XYZ"]
    return dict(zip(axes, shape, strict=True), Kernel_Name=name + "()")


def series(arm, total=36):
    leaves = SPLIT if arm == "control" else PANEL
    return [row for _ in range(total) for row in [
        dispatch("Before"), *(dispatch(n, s) for n, s in zip(leaves, SHAPES[arm], strict=True)),
        dispatch("After")]]


class RecurrentDispatch(unittest.TestCase):
    def test_promoted_dispatch_replays_both_full_signatures(self):
        baseline = {"traces": {arm: dict(calls=n, signature=arm, surrounding_signature="same",
                                        prefill_dispatches=n + 1371)
                               for arm, n in (("control", 180), ("panel", 72))}}
        verify_traces(baseline, baseline)
        for arm, values in baseline["traces"].items():
            for key in values:
                traces = dict(baseline["traces"])
                traces[arm] = {**values, key: "different"}
                with self.subTest(arm=arm, key=key), self.assertRaisesRegex(ValueError, "trace differs"):
                    verify_traces({"traces": traces}, baseline)

    def test_promoted_build_requires_unforced_panel_and_explicit_opt_out(self):
        for arm, env in (("control", {SWITCH: "0"}), ("panel", {})):
            step = dict(env=env)
            work = dict(work=[dict(name=f"timing-q2-mtp-{arm}-a", env=env)])
            verify_step(step, "q2-mtp", arm, work, automatic=True)
            with self.assertRaisesRegex(ValueError, "override drift"):
                verify_step(step, "q2-mtp", arm, work)
            with self.assertRaisesRegex(ValueError, "override drift"):
                verify_step(dict(env={SWITCH: "1"}), "q2-mtp", arm, work, automatic=True)

    def test_quality_must_match_the_single_timing_override(self):
        for arm, env in (("control", {}), ("panel", {SWITCH: "1"})):
            step = dict(env=env)
            work = dict(name=f"timing-q2-ar-{arm}-a", env=env)
            verify_step(step, "q2-ar", arm, dict(work=[work]))
            for other in ({SWITCH: "0"}, {**env, "LIE_BENCH_FORCE_SNAPSHOT": "1"}):
                with self.subTest(arm=arm, other=other):
                    for server, bench in ((other, env), (env, other), (other, other)):
                        with self.assertRaisesRegex(ValueError, "override drift"):
                            verify_step(dict(env=server), "q2-ar", arm,
                                        dict(work=[dict(work, env=bench)]))

    def test_only_the_replaced_span_may_differ(self):
        control = surroundings(series("control"), "control")
        self.assertEqual(control, surroundings(series("panel"), "panel"))
        for index in (0, 3, 71, -1):
            rows = series("panel")
            rows[index]["Grid_Size_X"] *= 2
            with self.subTest(index=index):
                self.assertNotEqual(control, surroundings(rows, "panel"))
        moved = series("panel")
        moved[:4] = moved[1:3] + [moved[0], moved[3]]
        self.assertNotEqual(control, surroundings(moved, "panel"))

    def test_geometry_and_template_drift_in_projection(self):
        for arm, i in (("control", 5), ("panel", 2)):
            for change in (dict(Grid_Size_Y=9), dict(Workgroup_Size_X=128),
                           dict(Kernel_Name="OtherKernel()"),
                           dict(Kernel_Name=(PANEL if arm == "panel" else SPLIT)[-1] + "<1>()")):
                rows = series(arm)
                rows[i].update(change)
                with self.subTest(arm=arm, change=change), self.assertRaises(ValueError):
                    surroundings(rows, arm)

    def test_rejects_missing_or_extra_layer(self):
        for n in (0, 35, 37):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "layer"):
                surroundings(series("panel", n), "panel")
