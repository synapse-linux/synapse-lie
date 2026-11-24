# SPDX-License-Identifier: MIT
"""CPU publication controls; historical suffix is synthetic, not R893 results."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mini_combined_report as report

R=Path(__file__).resolve().parents[2]
read=lambda p:json.loads(p.read_bytes())


def fixture():
    first=read(R/'evidence'/report.retirement.FIRST_LABEL/'task-summary.json')
    previous=read(R/'evidence/halo-q2-mini-nothink-mtp-20261107-r871/task-summary.json')
    tail=copy.deepcopy(previous);tail.update(requested=18,completed=18,complete=True,tasks=tail['tasks'][1:])
    tasks=first['tasks']+tail['tasks']
    binding=dict(combined_original_Mini=dict(original_order=[t['task']for t in tasks],
        single_continuous_19_task_run=False,process_scopes=2,original_first_operational_review_passed=False,
        continuation_operational_review_passed=True,
        all_original_operational_reviews_passed=False,reward_one=sum(t['passed']for t in tasks),
        exceptions=sum(t['exception']is not None for t in tasks)))
    return first,tail,binding


class Summary(unittest.TestCase):
    def test_distinct_coverage_retains_first_timeout_failed_calls_and_privacy(self):
        first,tail,binding=fixture()
        first['tasks'][0]['exception']['exception_message']='PRIVATE_SENTINEL'
        first['tasks'][0]['token_loops_after']={'last':{'terminal_token':123456}}
        result=report.assemble(first,tail,binding)
        self.assertEqual(result['distinct_original_tasks'],19)
        self.assertEqual(result['reward_one'],13)
        self.assertEqual(result['exceptions'],2)
        self.assertFalse(result['all_tasks_passed'])
        self.assertFalse(result['all_original_operational_reviews_passed'])
        self.assertFalse(result['single_continuous_19_task_run'])
        row=result['tasks'][0]
        self.assertFalse(row['passed']);self.assertEqual(row['exception_type'],'AgentTimeoutError')
        self.assertEqual(row['TG_failed_calls'],1)
        self.assertFalse(row['TG_contains_no_failed_calls'])
        self.assertEqual(row['TG_observed_core_tps'],first['tasks'][0]['TG_tps'])
        public=json.dumps(result,allow_nan=False)
        self.assertNotIn('PRIVATE_SENTINEL',public);self.assertNotIn('terminal_token',public)
        self.assertNotIn('exception_traceback',public)

    def test_incomplete_duplicate_reordered_and_fabricated_results_refuse(self):
        for case in('missing','duplicate','reorder','first_green','wrong_timeout','bool_count',
                    'negative_time','nonfinite_reward','wrong_phase_rate','wrong_pass_count','full_run_claim',
                    'tail_review_false','wrong_first_requested'):
            first,tail,binding=fixture()
            if case=='missing':tail['tasks'].pop()
            if case=='duplicate':tail['tasks'][0]=copy.deepcopy(tail['tasks'][1])
            if case=='reorder':tail['tasks'].reverse()
            if case=='first_green':first['tasks'][0]['passed']=True
            if case=='wrong_timeout':first['tasks'][0]['exception']['exception_type']='RuntimeError'
            if case=='bool_count':first['completed']=True
            if case=='negative_time':tail['tasks'][0]['task_wall_seconds']=-1
            if case=='nonfinite_reward':tail['tasks'][0]['rewards']['reward']=float('nan')
            if case=='wrong_phase_rate':tail['tasks'][0]['PP_tps']=0
            if case=='wrong_pass_count':binding['combined_original_Mini']['reward_one']=19
            if case=='full_run_claim':binding['combined_original_Mini']['single_continuous_19_task_run']=True
            if case=='tail_review_false':binding['combined_original_Mini']['continuation_operational_review_passed']=False
            if case=='wrong_first_requested':first['requested']=1
            with self.subTest(case=case),self.assertRaises(AssertionError):report.assemble(first,tail,binding)

    def test_unretired_input_never_creates_even_a_partial_final_report(self):
        with tempfile.TemporaryDirectory(prefix='native-mini-summary-')as temp:
            directory=Path(temp)
            with patch.object(report.retirement,'bind_collected',side_effect=report.retirement.NotReady('not collected')):
                with self.assertRaises(report.retirement.NotReady):report.publish(directory)
            self.assertEqual(list(directory.iterdir()),[])


if __name__=='__main__':unittest.main(verbosity=2)
