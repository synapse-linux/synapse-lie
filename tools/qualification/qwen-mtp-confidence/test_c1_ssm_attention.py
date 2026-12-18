# SPDX-License-Identifier: MIT
import copy
import unittest

from c1_ssm_attention import ORDERS, attention, distance, groups, names, observe, panel, verify_work


def plans():
    old, new = {}, []
    for name in ("preflight-bench", *names()):
        template = name
        env = {}
        if name != "preflight-bench":
            kind, model, mode, *_ = name.split("-")
            template = f"{kind}-{model}-{mode}-panel" + ("-a" if kind == "timing" else "")
            env[panel.SWITCH] = "1"
        old[template] = dict(name=template, argv=["old/bench", template], env=env.copy())
        if "-quad" in name:
            env[attention.SWITCH] = "1"
        new.append(dict(name=name, argv=["new/bench", name], env=env))
    return dict(label="new", work=new, orders=ORDERS), dict(label="old", work=list(old.values()))


class Mirrored(unittest.TestCase):
    def test_distance_uses_all_samples_and_keeps_margins(self):
        def block(rates):
            return dict(pp=dict(candidate=rates), tg=dict(candidate=[29, 30, 30, 31]))

        mixed = [block([800, 1500, 1600, 1900]), block([1450, 1600, 1700, 1800])]
        d = distance(mixed)
        self.assertEqual(d["pp"], dict(median=1600, low=800, high=1900, mad=125))
        self.assertEqual(d["pp_delta"], 100)
        self.assertAlmostEqual(d["required_change_pct"], 6.25)
        self.assertAlmostEqual(d["block_excess_ms"], 1280-2048000/1700)
        self.assertLess(distance(mixed, 1500)["block_excess_ms"], 0)
        with self.assertRaises(ValueError):
            distance(mixed[:1])

    def test_only_attention_changes(self):
        plan, prior = plans()
        verify_work(plan, prior)
        self.assertEqual(len(plan["work"]), 37)
        for i in (1, 2, 17, 32, 33, 36):
            for field in ("argv", "env"):
                changed = copy.deepcopy(plan)
                step = changed["work"][i]
                if field == "argv":
                    step[field].append("--mtp")
                else:
                    step[field][panel.SWITCH] = "0"
                with self.subTest(i=i, field=field), self.assertRaises(ValueError):
                    verify_work(changed, prior)
        work = plan["work"]
        work[17], work[18] = work[18], work[17]
        with self.assertRaisesRegex(ValueError, "sequence"):
            verify_work(plan, prior)

    def test_masks_and_cursor(self):
        def sample(t):
            return {"q2": dict(start_ns=t, elapsed_ns=1, read_bytes_delta=0,
                               masks=dict(prompt="1"*512, decode="0"*1024))}
        counters = dict(counters=dict(pgmajfault=1, pgscan_kswapd=1, pswpout=0))
        status = dict(page_probes=[sample(2), sample(4)], vm_before=counters, vm_after=counters,
                      seconds=1, peak_cpu_mc=50000, lowest_available_memory_bytes=1)
        status["page_probes"][1]["q2"]["masks"]["prompt"] = "0"*512
        data, end = observe(status, 0)
        self.assertEqual(data["pages"]["transitions"]["q2"]["prompt"]["lost"], 512)
        with self.assertRaises(ValueError):
            observe(status, end)
        for key, value in (("read_bytes_delta", 2), ("masks", dict(prompt="1"*511, decode="0"*1024))):
            bad = copy.deepcopy(status)
            bad["page_probes"][0]["q2"][key] = value
            with self.assertRaises(ValueError):
                observe(bad, 0)

    def test_both_orders_required(self):
        ref = list(range(128))
        base = dict(output_ids=ref, mtp_drafted_tokens=0, mtp_accepted_tokens=0, decode_calls=128,
                    checkpoint_prefill_ns=100, checkpoint_decode_ns=100)
        gate = dict(median_pp_gain_pct=0.1, improving_pairs=3, max_tg_loss_pct=2)
        jobs = dict(control=[base]*8, quad=[dict(base, checkpoint_prefill_ns=95) for _ in range(8)])
        self.assertTrue(all(b["timing_pass"] for b in groups(jobs, ref, gate, "ar")))
        jobs["quad"][-1]["checkpoint_decode_ns"] = 103
        blocks = groups(jobs, ref, gate, "ar")
        self.assertEqual([b["timing_pass"] for b in blocks], [True, False])
        jobs["quad"][-2:] = [base, base]
        blocks = groups(jobs, ref, gate, "ar")
        self.assertGreater(blocks[1]["pp"]["median_pct"], gate["median_pp_gain_pct"])
        self.assertFalse(blocks[1]["timing_pass"])
        jobs["quad"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            groups(jobs, ref, gate, "ar")


if __name__ == "__main__":
    unittest.main()
