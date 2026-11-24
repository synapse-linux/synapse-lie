# SPDX-License-Identifier: MIT
"""CPU-only receipt-chain controls; synthetic tail is never R893 completion."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mini_continuation_retirement as chain

R = Path(__file__).resolve().parents[2]
FIRST = R/'evidence'/chain.FIRST_LABEL
TAIL = R/'evidence'/chain.LABEL
read = lambda p: json.loads(p.read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tail_fixture():
    """Coherent metadata fixture only, not file hashes or model evidence."""
    historical = R/'evidence/halo-q2-mini-nothink-mtp-20261107-r871'
    old = read(historical/'window-plan.json')
    root = historical/old['label']
    p = read(TAIL/'window-plan.json')
    roles = dict(plan=p, plan_sha=chain.PLAN_SHA256,
        strong=read(root/'strong-closure.json'), strong_sha='a'*64,
        release=read(root/'release.json'), release_sha='b'*64,
        admission=read(root/'admission.json'), external=read(root/'external-check.json'),
        verified=read(historical/'collection-verification.json'), review=read(root/'independent-review.json'))
    for name in ('strong','release','admission','verified','review'):
        roles[name]['plan_sha256'] = chain.PLAN_SHA256
    for name in ('strong','release'):
        roles[name]['label'] = chain.LABEL
    roles['release']['strong_closure_sha256'] = roles['strong_sha']
    roles['verified'].update(strong_sha256=roles['strong_sha'],release_sha256=roles['release_sha'])
    roles['external']['release_sha256'] = roles['release_sha']
    roles['external']['registry_tail'].update(label=chain.LABEL,boot_id=p['boot_id'],
        receipt=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/chain.LABEL/'release.json'),
        receipt_sha256=roles['release_sha'],strong_closure_sha256=roles['strong_sha'])
    tasks = [dict(task=t,passed=i!=2,exception_info=None) for i,t in enumerate(p['evaluation']['selected_tasks'])]
    roles['review'].update(attempted=18,requested=18,tasks=tasks,reward_one=17,exceptions=0,all_tasks_passed=False)
    return roles


class Retirement(unittest.TestCase):
    def test_strict_tail_metadata_retains_native_reward_zero(self):
        row = chain.validate(**tail_fixture())
        self.assertEqual(row['original_reward_one'],17)
        self.assertFalse(row['original_all_tasks_passed'])
        self.assertFalse(row['quality_promoted'])

    def test_tail_cannot_hide_incomplete_or_unsafe_retirement(self):
        changes = [('plan','future_grant',True),('plan','leases',[1]),('plan','ports',[8000]),
            ('verified','passed',False),('verified','inventory_verified',False),
            ('verified','external_passed',False),('verified','original_operational_passed',False),
            ('verified','original_review_passed',False),('verified','artifact_hashes_verified',True),
            ('strong','passed',False),('strong','independent_review_exit_code',True),
            ('release','passed',False),('release','strong_closure_sha256','0'*64),
            ('admission','masked_preflights_exit',[False,0]),('admission','supervisor_pid',True),
            ('review','attempted',17),('review','requested',True),('review','complete',False),
            ('review','reward_one',18),('review','all_tasks_passed',True)]
        for role,key,value in changes:
            values = tail_fixture();values[role][key]=value
            with self.subTest(role=role,key=key),self.assertRaises((AssertionError,KeyError)):
                chain.validate(**values)
        for role in ('strong','external'):
            for index in range(2):
                for key,value in (('kfd',[999]),('groups',{}),('owned_pids',[999])):
                    values=tail_fixture();values[role]['scans'][index][key]=value
                    with self.subTest(role=role,index=index,key=key),self.assertRaises(AssertionError):
                        chain.validate(**values)
        for key,value in (('event','window_admit'),('boot_id','other'),('label','other'),
                          ('receipt_sha256','0'*64),('future_grant',True)):
            values=tail_fixture();values['external']['registry_tail'][key]=value
            with self.subTest(tail=key),self.assertRaises(AssertionError):chain.validate(**values)

    def test_actual_first_failure_and_distinct_original_coverage(self):
        reader=load('actual_first_retirement',TAIL/'predecessor.py')
        first=reader.bind_collected(FIRST)
        first_plan,tail_plan=read(FIRST/'window-plan.json'),read(TAIL/'window-plan.json')
        root=FIRST/chain.FIRST_LABEL
        native=read(root/'q2/session.json')['task_results'][0]
        decision=chain.classify(read(root/'q2'/('break-filter-js-from-html-before.json')),
            read(root/'q2'/('break-filter-js-from-html-after.json')),native)
        tail=chain.validate(**tail_fixture())
        args=[first,tail,first_plan,tail_plan,decision]
        original=copy.deepcopy(args)
        value=chain.validate_split(*args)
        self.assertEqual(args,original)
        self.assertEqual(value['unique_original_tasks'],19)
        self.assertEqual(value['reward_one'],17)
        self.assertEqual(value['exceptions'],1)
        self.assertFalse(value['all_original_operational_reviews_passed'])
        self.assertFalse(value['all_tasks_passed'])
        self.assertFalse(value['single_continuous_19_task_run'])
        for case in ('first_green','first_bool_count','tail_wrong_plan','retry_first','missing_task',
                     'reorder','stale_registry','changed_binary','changed_args','changed_harness',
                     'changed_model','changed_admission','rewritten_counter','wrong_timeout',
                     'previous_plan','full_run_claim','changed_collection','changed_summary'):
            a=copy.deepcopy(original)
            if case=='first_green':a[0]['original_operational_passed']=True
            if case=='first_bool_count':a[0]['completed_original_tasks']=True
            if case=='tail_wrong_plan':a[1]['plan_sha256']='0'*64
            if case=='retry_first':a[3]['evaluation']['selected_tasks'][0]=chain.FIRST_TASK
            if case=='missing_task':a[3]['evaluation']['selected_tasks'].pop()
            if case=='reorder':a[3]['evaluation']['selected_tasks'].reverse()
            if case=='stale_registry':a[3]['previous_registry_event']['receipt_sha256']='0'*64
            if case=='changed_binary':a[3]['server_sha256']='0'*64
            if case=='changed_args':a[3]['server_arguments'].remove('--mtp')
            if case=='changed_harness':a[3]['harbor_executable_sha256']='0'*64
            if case=='changed_model':a[3]['model_assets']={}
            if case=='changed_admission':a[3]['admission_cache_reuse_steps']=0
            if case=='rewritten_counter':a[4]['counters_rewritten']=True
            if case=='wrong_timeout':a[4]['native_exception_type']='RuntimeError'
            if case=='previous_plan':a[3]['continuation']['previous_plan_sha256']='0'*64
            if case=='full_run_claim':a[3]['continuation']['single_continuous_19_task_run']=True
            if case=='changed_collection':a[3]['continuation']['previous_collection_sha256']='0'*64
            if case=='changed_summary':a[3]['continuation']['previous_summary_sha256']='0'*64
            with self.subTest(case=case),self.assertRaises(AssertionError):chain.validate_split(*a)

    def test_incomplete_tail_refuses_before_hashing_or_importing_first_reader(self):
        # Missing completion must refuse even with plausible admission markers.
        # Keep this control deterministic after the real R893 eventually ends.
        with tempfile.TemporaryDirectory(prefix='mini-split-incomplete-') as temporary:
            directory=Path(temporary)
            for name in ('window-plan.json','window-plan.sha256','actual-admission.json'):
                (directory/name).write_text('{}\n')
            with patch.object(chain,'sha') as digest,patch.object(chain.importlib.util,'spec_from_file_location') as loader:
                with self.assertRaises(chain.NotReady):chain.bind_collected(directory)
                digest.assert_not_called();loader.assert_not_called()


if __name__=='__main__':unittest.main(verbosity=2)
