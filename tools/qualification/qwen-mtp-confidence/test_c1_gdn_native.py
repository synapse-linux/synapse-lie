# SPDX-License-Identifier: MIT
import unittest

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
