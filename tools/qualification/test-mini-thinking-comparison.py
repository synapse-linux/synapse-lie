# SPDX-License-Identifier: MIT
"""CPU-only synthetic comparison controls; these are not thinking-ON results."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mini_thinking_comparison as comparison

R = comparison.R
read = comparison.read
fixture_module = comparison.original.load('original_comparison_controls',
    R/'tools/qualification/test-mini-combined-report.py')


def fixture():
    off = comparison.original.assemble(*fixture_module.fixture())
    on = copy.deepcopy(off['tasks'])
    for row in on:
        row['window'] = comparison.LABEL
        row['reasoning_tokens'] = 5
    on[0].update(passed=True,reward=1,exception_type=None,task_wall_seconds=500,
                 command_wall_seconds=505,TG_failed_calls=0)
    on[2].update(passed=False,reward=None,exception_type='BadRequestError',
                 task_wall_seconds=on[2]['task_wall_seconds']+120)
    return off, on


class Comparison(unittest.TestCase):
    def test_bootstrap_failure_cannot_be_credited_as_a_thinking_gain(self):
        off,on=fixture()
        for rows in (off['tasks'],on):
            for row in rows:
                state=('NATIVE_PASS' if row['passed'] else 'NATIVE_AGENT_OR_SERVICE_EXCEPTION'
                       if row['exception_type'] else 'NATIVE_VERIFIER_REPORT')
                row.update(verifier_evidence=state,verifier_comparison_eligible=True,
                           verifier_infrastructure_failure_observed=False,verifier_evidence_sha256='1'*64)
        index=next(i for i,row in enumerate(off['tasks']) if not row['passed'] and row['exception_type'] is None)
        off['tasks'][index].update(verifier_evidence='VERIFIER_BOOTSTRAP_HTTP_503',
            verifier_comparison_eligible=False,verifier_infrastructure_failure_observed=True)
        on[index].update(passed=True,reward=1,exception_type=None,verifier_evidence='NATIVE_PASS')
        result=comparison.assemble(off,on)
        self.assertEqual((result['fail_to_pass'],result['pass_to_fail']),(2,1))
        self.assertEqual(result['infrastructure_confounded_pairs'],1)
        self.assertEqual(result['mode_attribution_eligible_pairs'],18)
        self.assertEqual((result['comparable_fail_to_pass'],result['comparable_pass_to_fail']),(1,1))
        self.assertEqual(result['tasks'][index]['comparison_qualification'],'VERIFIER_BOOTSTRAP_FAILURE')
        self.assertEqual(result['off_reward_one']+1,result['on_reward_one'])
        for mode in ('contradictory','private_classification','unsafe_proof'):
            bad=copy.deepcopy(off)
            if mode=='contradictory':bad['tasks'][index]['verifier_comparison_eligible']=True
            if mode=='private_classification':bad['tasks'][index]['verifier_evidence']='PRIVATE_SENTINEL'
            if mode=='unsafe_proof':bad['tasks'][index]['verifier_evidence_sha256']='PRIVATE_SENTINEL'
            with self.subTest(mode=mode),self.assertRaises(AssertionError):comparison.assemble(bad,on)

    def test_paired_native_outcomes_slower_rows_timeout_and_privacy(self):
        off, on = fixture()
        on[0]['PRIVATE_response'] = 'PRIVATE_SENTINEL'
        on[0]['terminal_token'] = 123456
        result = comparison.assemble(off, on)
        self.assertEqual(result['original_tasks'],19)
        self.assertEqual((result['off_process_scopes'],result['on_process_scopes']),(2,1))
        self.assertEqual((result['fail_to_pass'],result['pass_to_fail']),(1,1))
        self.assertEqual(result['off_reward_one'],result['on_reward_one'])
        first = result['tasks'][0]
        self.assertEqual(first['off_exception_type'],'AgentTimeoutError')
        self.assertEqual((first['off_TG_failed_calls'],first['on_TG_failed_calls']),(1,0))
        self.assertGreater(result['tasks'][2]['on_minus_off_task_seconds'],0)
        public = json.dumps(result,allow_nan=False)
        for private in ('PRIVATE_SENTINEL','terminal_token','exception_traceback'):
            self.assertNotIn(private,public)
        self.assertFalse(result['paired_repetitions_or_statistical_quality_gain'])
        self.assertFalse(result['fixed_PP2048_benchmark'])

    def test_missing_reordered_duplicate_false_verdict_or_invalid_time_refused(self):
        for mode in ('missing','reorder','duplicate','invalid_verdict','negative_time',
                     'nonfinite_time','negative_reason','wrong_scopes','unsafe_exception'):
            off, on = fixture()
            if mode == 'missing':on.pop()
            if mode == 'reorder':on.reverse()
            if mode == 'duplicate':on[0] = copy.deepcopy(on[1])
            if mode == 'invalid_verdict':on[0]['passed'] = False
            if mode == 'negative_time':on[0]['task_wall_seconds'] = -1
            if mode == 'nonfinite_time':on[0]['task_wall_seconds'] = float('nan')
            if mode == 'negative_reason':on[0]['reasoning_tokens'] = -1
            if mode == 'wrong_scopes':off['process_scopes'] = 1
            if mode == 'unsafe_exception':on[2]['exception_type'] = 'PRIVATE raw command'
            with self.subTest(mode=mode),self.assertRaises(AssertionError):
                comparison.assemble(off,on)

    def test_actual_draft_geometry_and_unrelated_changes_refused(self):
        reference = read(R/'evidence'/comparison.original.retirement.FIRST_LABEL/'window-plan.json')
        draft = read(R/'evidence'/comparison.LABEL/'plan-draft.json')
        comparison.same_scored_setup(reference,draft)
        for mode in ('thinking_off','MTP_off','output_cap','fixed_cache','chunk',
                     'different_binary','different_harness','different_history','retry','task_order'):
            bad = copy.deepcopy(draft)
            args = bad['server_arguments']
            if mode == 'thinking_off':args[args.index('--thinking')+1] = 'off'
            if mode == 'MTP_off':args.remove('--mtp')
            if mode == 'output_cap':args[args.index('--max-output-tokens')+1] = '32768'
            if mode == 'fixed_cache':args[args.index('--kv-cache-ram-mb')+1] = '4096'
            if mode == 'chunk':args[args.index('--prefill-chunk')+1] = '1024'
            if mode == 'different_binary':bad['server_sha256'] = '0'*64
            if mode == 'different_harness':bad['harbor_executable_sha256'] = '0'*64
            if mode == 'different_history':bad['evaluation']['harness_interleaved_thinking'] = True
            if mode == 'retry':bad['evaluation']['attempts'] = 2
            if mode == 'task_order':bad['evaluation']['selected_tasks'].reverse()
            with self.subTest(mode=mode),self.assertRaises(AssertionError):
                comparison.same_scored_setup(reference,bad)

    def test_incomplete_collections_never_publish(self):
        with tempfile.TemporaryDirectory(prefix='thinking-mini-comparison-') as temp:
            directory = Path(temp)
            with self.assertRaises(comparison.original.retirement.NotReady):
                comparison.prepared_on(directory,{})
            off, _ = fixture()
            with patch.object(comparison.original,'prepare',return_value=off),patch.object(comparison,'read',return_value={}):
                with self.assertRaises(comparison.original.retirement.NotReady):
                    comparison.publish(directory,directory)
            self.assertEqual(list(directory.iterdir()),[])

    def test_retired_collection_distinguishes_remote_argv_from_local_artifacts(self):
        import mini_thinking_collection_fixture as collection
        with tempfile.TemporaryDirectory(prefix='thinking-retired-collection-') as temp:
            directory,root,reference = collection.make(temp)
            with patch.object(comparison,'R',Path(temp)):
                rows,binding = comparison.prepared_on(directory,reference)
                self.assertEqual(len(rows),19)
                self.assertEqual(sum(r['reasoning_tokens']for r in rows),38)
                self.assertEqual(binding['plan_sha256'],comparison.sha(directory/'window-plan.json'))
                session_path = root/'q2/session.json'
                before = session_path.read_bytes()
                session = comparison.read(session_path)
                session['server_argv'][0] = str(root/'synapse-lie-server')
                collection.write(session_path,session)
                collection.reseal_synthetic(directory,root)
                with self.assertRaises(AssertionError):comparison.prepared_on(directory,reference)
                session_path.write_bytes(before)
                collection.reseal_synthetic(directory,root)
                benchmark = root/'q2/benchmark/terminal_bench.py'
                before = benchmark.read_bytes();benchmark.write_text('# altered source\n')
                collection.reseal_synthetic(directory,root)
                with self.assertRaises(AssertionError):comparison.prepared_on(directory,reference)
                benchmark.write_bytes(before)
                collection.reseal_synthetic(directory,root)
                binary = Path(temp)/'synthetic-server'
                before = binary.read_bytes();binary.write_bytes(b'changed CPU fixture\n')
                collection.reseal_synthetic(directory,root)
                with self.assertRaises(AssertionError):comparison.prepared_on(directory,reference)
                binary.write_bytes(before)
                collection.reseal_synthetic(directory,root)
                self.assertEqual(len(comparison.prepared_on(directory,reference)[0]),19)


if __name__ == '__main__':
    unittest.main(verbosity=2)
