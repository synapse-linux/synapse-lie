# SPDX-License-Identifier: MIT
import copy
import unittest

import c8_gdn_recovery as g


def fixture():
    trials = []
    for name, mode in zip(g.NAMES, g.ORDER, strict=True):
        ar = mode == 'ar'
        # Extreme witness timing must have no effect on the unprofiled comparison.
        decode = {'ar': 100, 'off': 130, 'on': 110, 'witness': 10000}[mode]
        trials.append(dict(name=name, logical='q2-ar' if ar else 'q2-mtp', arm='bench',
                           identical=8, matching_counts=8, peak_cpu_mc=90000,
                           outputs=list(range(8)), scalar_attention={'calls': 32},
                           ns=dict(prefill=1000, decode=decode, wall=1020+decode),
                           dispatches=128 if ar else 99, drafted=0 if ar else 686,
                           accepted=0 if ar else 330, calls_by_user=[128]*8 if ar else
                           [91,87,83,87,95,88,78,85]))
    return trials


class RecoveryTest(unittest.TestCase):
    def test_orders_and_break_even(self):
        data = g.summarize(fixture())
        self.assertTrue(data['further_validation'])
        self.assertEqual(data['matched'], 56)
        self.assertEqual(data['groups']['on']['decode']['ns'], [110, 110])
        self.assertEqual(data['cost']['on']['mtp']['dispatches'], 198)
        self.assertAlmostEqual(data['cost']['on']['break_even_ms'], 100/99/1e6)
        self.assertAlmostEqual(data['cost']['on']['tg_gain_pct'], 100*(100/110-1))
        self.assertEqual(data['cost']['on']['mtp']['accepted'], 660)
        self.assertEqual(data['cost']['on']['mtp']['rows'], 1388)

    def test_wrong_order_and_population(self):
        for key, value in (('matching_counts', 7), ('identical', 7), ('outputs', [9]*8),
                           ('peak_cpu_mc', 100001), ('name', g.NAMES[1]),
                           ('scalar_attention', {'calls': 0}), ('accepted', 331)):
            trials = fixture()
            trials[4][key] = value
            with self.assertRaises(ValueError):
                g.summarize(trials)
        with self.assertRaises(ValueError):
            g.summarize(fixture()[1:])

    def test_smaller_effects_and_regressions_stay_visible(self):
        for patch in (dict(decode=131), dict(prefill=1030, wall=1160),
                      dict(wall=1200), dict(decode=129)):
            trials = fixture()
            trials[3]['ns'].update(patch)
            if patch == dict(decode=129):
                trials[4]['ns'].update(patch)
            result = g.summarize(trials)
            self.assertFalse(result['further_validation'])
            self.assertEqual(result['groups']['on']['decode']['ns'][0], patch.get('decode',110))

    def test_witness_and_timed_diagnostics_cannot_mix(self):
        pair = 'LIE_QWEN_GDN_PAIR sessions=8 positions=16'
        target = 'LIE_QWEN_MTP_BATCH_WITNESS sessions=8 target_rows='
        lines = [pair, target+'16']*76+[target+'15']
        self.assertEqual(g.check_lines(lines, True), 76)
        for bad in (lines[1:], lines[:-1], lines[:-1]+[target+'16'], lines+[pair]):
            with self.assertRaises(ValueError):
                g.check_lines(bad, True)
        with self.assertRaises(ValueError):
            g.check_lines(lines, False)
        self.assertEqual(g.check_lines([], False), 0)

    def test_selector_is_the_only_arm_change(self):
        source = {'label':'base', 'work':[{'name':'preflight'}]}
        for mode in ('mtp','ar'):
            source['work'].append(dict(name=f'q2-{mode}-a-bench', env={g.WITNESS:'0'},
                  argv=['/base/bench', '--output','/base/result.jsonl']+(['--mtp'] if mode=='mtp' else [])))
        plan = dict(orders=list(g.ORDER), label='run', work=[source['work'][0]])
        for name,mode in zip(g.NAMES,g.ORDER,strict=True):
            step = copy.deepcopy(source['work'][2 if mode=='ar' else 1])
            step.update(name=name, env=g.flags(mode))
            step['argv'][:3] = ['/run/bench','--output','/run/'+name+'.jsonl']
            plan['work'].append(step)
        g.controls(source,plan)
        for flag, value in ((g.PAIR,'0'), (g.WITNESS,'1'), ('LIE_DIAG_QWEN_Q2_MTP_C8_HC','0')):
            bad = copy.deepcopy(plan)
            bad['work'][4]['env'][flag] = value
            with self.assertRaises(ValueError):
                g.controls(source,bad)
