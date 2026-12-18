# SPDX-License-Identifier: MIT
from copy import deepcopy
from pathlib import Path
import unittest

import c8_q4_backed as b
from c8_q4_backed_result import matched_jobs, match_plan


class C8Backed(unittest.TestCase):
    def test_only_order_changes(self):
        first, second = b.reviewer(), b.reviewer(repeat=True)
        self.assertNotEqual(first.LABEL, second.LABEL)
        self.assertEqual(second.ORDER, b.reverse.ORDER)
        self.assertNotEqual(first.ORDER, second.ORDER)
        def commands(module):
            return {job["name"]: job for job in module.commands(
                Path("/stage"), "/user/ds4-launcher/models/gguf/example.gguf")}
        self.assertEqual(commands(first), commands(second))

    def test_only_cache_root(self):
        trial = b.reviewer()
        stage = Path("/stage")
        model = "/user/ds4-launcher/models/gguf/example.gguf"
        work = trial.commands(stage, model)
        self.assertNotIn("XDG_CACHE_HOME", work[0]["env"])
        for w in work[1:]:
            self.assertEqual(w["env"].pop("XDG_CACHE_HOME"), "/user/.cache")
        self.assertEqual(work, b.original.commands(stage, model))
        with self.assertRaises(ValueError):
            trial.commands(stage, "/elsewhere/example.gguf")

    def test_changed_storage(self):
        env = dict(XDG_CACHE_HOME="/test/cache")
        storage = {"/test/cache/storage/v1/id/"+k: dict(inode=i, bytes=n)
                   for i, (k, n) in enumerate((("data", 102400491520), ("receipt", 256)), 1)}
        plan = dict(boot_id="same", model_assets={"qwen_q4": {}}, storage=storage,
                    work=[dict(name="ar-off-a", env=env)])
        history = deepcopy(plan)
        history["work"][0]["name"] = "q4-ar"
        self.assertEqual(match_plan(plan, history)["receipt"], 256)
        history["work"][0]["env"]["XDG_CACHE_HOME"] = "/wrong"
        with self.assertRaises(ValueError):
            match_plan(plan, history)
        history["work"][0]["env"] = env
        next(iter(history["storage"].values()))["inode"] += 1
        with self.assertRaises(ValueError):
            match_plan(plan, history)

    def test_keep_outliers(self):
        rows = {k: dict(job_prefill_ns=[1 if "-on-" in k else 2]*8) for k in b.original.ORDER}
        rows["ar-on-a"]["job_prefill_ns"][7] = 100
        sample = matched_jobs(rows, "ar")
        self.assertEqual((sample["faster"], sample["delta_ns"][7], sample["median_change_ns"]),
                         (15, 98, -1))
        rows["ar-on-a"]["job_prefill_ns"].pop()
        with self.assertRaises(ValueError):
            matched_jobs(rows, "ar")
