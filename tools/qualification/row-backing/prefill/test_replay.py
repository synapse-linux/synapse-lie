# SPDX-License-Identifier: MIT
"""Counterexamples to accepting a faster median without paired checks."""
import copy
import unittest

from replay import check_order, compare, pooled_table, table


class Screening(unittest.TestCase):
    def setUp(self):
        self.runs = {
            label: dict(storage=[65000,59000,7000] if label.startswith("new-") else None,
                        host_plan="unchanged", points=[
                            dict(pp_ns=1000, tg_ns=900, outputs="equal",
                                 drafted=120, accepted=50, changed=0)
                            for _ in range(4)])
            for label in ("new-a", "ref-a", "ref-b", "new-b")
        }

    def screen(self):
        return compare(self.runs, "mtp")

    def test_reverse_chronology(self):
        first = self.runs["new-a"]["points"][2]
        first["pp_ns"] = 500
        self.runs["ref-b"]["points"][2]["pp_ns"] = 2000
        data = self.screen()
        self.assertTrue(data["timing_screen"])
        self.assertEqual(data["comparisons"][2]["pp"]["pairs"], [100,100])
        self.assertEqual(len(list(table(dict(cases={"mtp":data})))), 4)

    def test_reverse_list_preserves_palindromes(self):
        names = ['preflight-bench', 'q4-ar-ref-a', 'q4-ar-new-a', 'q4-ar-new-b',
                 'q4-ar-ref-b', 'q4-mtp-new-a', 'q4-mtp-ref-a', 'q4-mtp-ref-b', 'q4-mtp-new-b']
        plan = dict(work=[dict(name=k) for k in names])
        self.assertEqual(check_order(plan, None), ['ar','mtp'])
        plan['work'][1:] = plan['work'][1:][::-1]
        with self.assertRaisesRegex(ValueError, 'order'):
            check_order(plan, None)

    def test_second_window_requires_previous_evidence(self):
        with self.assertRaisesRegex(ValueError, 'previous'):
            check_order(dict(reverse_of='missing'), None)

    def test_pool_uses_individual_rates(self):
        x = self.screen()
        y = copy.deepcopy(x)
        for case, values in ((x, (1, 100)), (y, (10, 20))):
            trials = [r for r in case['runs'] if r['storage']]
            for run, rate in zip(trials, values, strict=True):
                run['points'][0]['pp_ns'] = 2048000000000 // rate
        rows = list(pooled_table({'cases':dict(ar=x,mtp=x)}, {'cases':dict(ar=y,mtp=y)}))
        self.assertIn('15.00 (1.00–100.00)', rows[0])
        self.assertEqual(len(rows), 8)

    def test_pp_median_can_hide_loss(self):
        self.runs["new-a"]["points"][1]["pp_ns"] = 500
        self.runs["new-b"]["points"][1]["pp_ns"] = 1001
        data = self.screen()
        self.assertGreater(data["comparisons"][1]["pp"]["change"], 0)
        self.assertFalse(data["timing_screen"])

    def test_decode_drop_kept_separate(self):
        self.runs["new-a"]["points"][0]["tg_ns"] = 918
        self.assertTrue(self.screen()["timing_screen"])
        self.runs["new-a"]["points"][0]["tg_ns"] = 919
        self.assertFalse(self.screen()["timing_screen"])

    def test_no_misses_or_no_bypass(self):
        for counters in ([125000,0,6000], [65000,59000,0], [131072,1,7000]):
            with self.subTest(counters=counters):
                self.runs["new-b"]["storage"] = counters
                self.assertFalse(self.screen()["reached"])

    def test_unchanged_timers_do_not_prove_correctness(self):
        self.runs["new-b"]["points"][3].update(outputs="drift", accepted=49, changed=1)
        self.runs["new-a"]["host_plan"] = "different"
        data = self.screen()
        self.assertTrue(data["timing_screen"])
        self.assertFalse(data["same_host_plan"])
        self.assertEqual(data["changed_ids"], 1)
        self.assertFalse(data["comparisons"][3]["same_drafts"])
        self.assertFalse(data["comparisons"][3]["same_outputs"])


if __name__ == "__main__":
    unittest.main()
