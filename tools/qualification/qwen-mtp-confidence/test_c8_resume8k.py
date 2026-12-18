# SPDX-License-Identifier: MIT
"""Counterexamples for the exact call-94 G01 handoff."""
from copy import deepcopy
from unittest import TestCase

from c8_resume8k import DEPTH, SEED, commands, transition


def fixture(tail=(1, 1, 2, 2, 1, 1)):
    calls = [{} for _ in range(92)]
    calls.append(dict(users=[5, 6], cursor=[8310, 8319], emitted=[2, 1]))
    cursor = 8312
    for n in tail:
        calls.append(dict(users=[5], cursor=[cursor], credit=[8320-cursor], emitted=[n]))
        cursor += n
    lines = []
    for i in range(len(calls)):
        lines.append(f"G01_HTTP trace {2*i+1} 3")
        if i == 93:
            lines.append("G01_RESUME [8310,8312,8310,1,1,0]")
        lines.append(f"G01_HTTP trace {2*i+2} 4")
    return lines, calls


class Resume(TestCase):
    def test_isolate_depth_from_seed(self):
        ref = dict(name="q2-mtpnarrow-0-probe", env={DEPTH: "2", "shared": "on"},
                   argv=["previous/probe", "--mtp", "previous/q2-mtpnarrow-0-probe.jsonl"])
        original = deepcopy(ref)
        fixed, auto, seed = commands(ref, "previous", "new")
        self.assertEqual(ref, original)
        self.assertEqual(fixed["env"], {**ref["env"], SEED: "0"})
        self.assertEqual(auto["env"], {"shared": "on", SEED: "0"})
        self.assertEqual(seed["env"], {**auto["env"], SEED: "1"})
        self.assertEqual(seed["argv"], ["new/probe", "--mtp", "new/q2-mtp-seed-probe.jsonl"])
        with self.assertRaises(ValueError):
            commands(auto, "new", "other")

    def test_observe_without_assuming_improvement(self):
        for tail in ((1, 1, 2, 2, 1, 1), (2, 2, 2, 2)):
            lines, calls = fixture(tail)
            self.assertEqual(transition(lines, calls, True)["solo_tokens"], list(tail))
            with self.assertRaises(ValueError):
                transition(lines, calls, False)
            transition([s for s in lines if not s.startswith("G01_RESUME")], calls, False)

    def test_invalid_seed_and_wrong_call(self):
        lines, calls = fixture()
        marker = lines.pop(187)
        for i, row in ((187, []), (187, [marker]*2), (185, [marker]), (186, [marker]),
                       (187, [marker.replace("8310,1", "8311,1")]),
                       (187, [marker.replace("1,1,0", "1,0,0")]),
                       (187, [marker.replace("1,1,0", "1,1,1")])):
            with self.subTest(i=i, row=row), self.assertRaises(ValueError):
                transition(lines[:i]+row+lines[i:], calls, True)

    def test_incomplete_or_wrong_user(self):
        lines, calls = fixture()
        for i, field, value in ((92, "emitted", [1, 1]), (93, "users", [6]),
                                 (94, "cursor", [8312]), (94, "credit", [8])):
            changed = deepcopy(calls)
            changed[i][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                transition(lines, changed, True)
        with self.assertRaises(ValueError):
            transition(lines[:-2], calls[:-1], True)
