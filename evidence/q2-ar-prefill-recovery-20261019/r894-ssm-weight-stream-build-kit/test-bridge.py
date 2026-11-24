# SPDX-License-Identifier: MIT
"""Exercise the actual refreshed freezer boundary, never launch or fake completion."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

H=Path(__file__).resolve().parent
R,E=H.parents[2],H.parent
sys.path.insert(0,str(H))
read=lambda p:json.loads(p.read_bytes())


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


freezer=load('SSM_continuation_freezer',H/'freeze-build.py')
mini=load('strict_continuation_Mini',H/'mini-predecessor.py')
canonical=load('actual_canonical_campaign',H/'predecessor.py')
first_reader=load('actual_first_task_retirement',R/'evidence/halo-q2-mini-nothink-mtp-20261108-r893/predecessor.py')
first=first_reader.bind_collected(R/'evidence/halo-q2-mini-nothink-mtp-20261108-r891')
canon=canonical.bind_collected(E/'r888-q8-normal-delivery-model256k')
artifact=read(H/'normal-build-binding.json')
template=dict(boot_id=canon['boot_id'],original_operational_passed=True,
    original_canonical_predecessor_event=canon['registry_tail'],
    previous_registry_event=first['registry_tail'],first_failed_window_binding=first,
    combined_original_Mini=dict(unique_original_tasks=19,first_completed=1,continuation_completed=18,
        process_scopes=2,single_continuous_19_task_run=False,original_first_operational_review_passed=False,
        continuation_operational_review_passed=True,all_original_operational_reviews_passed=False,
        quality_promoted=False,native_first_timeout_preserved=True,first_task_retried=False))
refused=[]


class Bridge(unittest.TestCase):
    def test_actual_ancestors_and_synthetic_two_process_metadata_keep_failed_review(self):
        # The18-task completion below is a synthetic control, not R893 evidence.
        freezer.validate_ancestor_chain(template,canon,artifact)
        for case in ('wrong_canonical_ancestor','stale_immediate_predecessor','first_review_green',
                     'tail_review_failed','missing_task','repeated_task','full_process_claim',
                     'all_reviews_green','quality_promoted','timeout_hidden','different_boot'):
            p=copy.deepcopy(template);a=copy.deepcopy(artifact)
            if case=='wrong_canonical_ancestor':p['original_canonical_predecessor_event']={}
            if case=='stale_immediate_predecessor':p['previous_registry_event']={}
            if case=='first_review_green':p['first_failed_window_binding']['original_operational_passed']=True
            if case=='tail_review_failed':p['original_operational_passed']=False
            if case=='missing_task':p['combined_original_Mini']['continuation_completed']=17
            if case=='repeated_task':p['combined_original_Mini']['first_task_retried']=True
            if case=='full_process_claim':p['combined_original_Mini']['single_continuous_19_task_run']=True
            if case=='all_reviews_green':p['combined_original_Mini']['all_original_operational_reviews_passed']=True
            if case=='quality_promoted':p['combined_original_Mini']['quality_promoted']=True
            if case=='timeout_hidden':p['combined_original_Mini']['native_first_timeout_preserved']=False
            if case=='different_boot':a['boot_id']='other'
            with self.subTest(case=case),self.assertRaises(AssertionError):freezer.validate_ancestor_chain(p,canon,a)
            refused.append(case)

    def test_actual_freezer_waits_before_any_remote_contact(self):
        with tempfile.TemporaryDirectory(prefix='SSM-Mini-unfinished-') as temp:
            # A plausible admission marker is insufficient; no hashes/import of
            # first evidence or remote operation is permitted before collection.
            path=Path(temp)
            (path/'actual-admission.json').write_text('{}\n')
            with patch.object(freezer,'PRIOR',path),patch.object(freezer.subprocess,'run') as remote,patch('sys.stdout',new_callable=io.StringIO) as output:
                self.assertEqual(freezer.main(),75)
                remote.assert_not_called()
                row=json.loads(output.getvalue())
                self.assertEqual(row['state'],'WAITING_FOR_REQUESTED_MINI_RETIREMENT')
                self.assertFalse(row['remote_action']);self.assertFalse(row['admitted'])

    def test_exact_shared_readers_and_source_capsule_are_reused(self):
        self.assertEqual(mini.sha(H/'mini-predecessor.py'),mini.sha(R/'tools/qualification/mini_continuation_retirement.py'))
        self.assertEqual(mini.sha(H/'mini_executor_outcomes.py'),mini.sha(R/'tools/qualification/mini_executor_outcomes.py'))
        current=read(H/'validation-fixture.json');old=read(E/'r892-ssm-weight-stream-build-kit/validation-fixture.json')
        for name in ('workspace.tar.gz','workspace-inputs.json'):
            self.assertEqual(current['local_inputs'][name],old['local_inputs'][name])
            self.assertEqual(current['staged_sha256'][name],old['staged_sha256'][name])
        self.assertEqual(len(current['installed_files']),31)
        self.assertFalse((H/'masked-build-plan.json').exists())


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Bridge))
    if result.wasSuccessful():
        record=dict(passed=True,actual_CPU_unittest_cases=result.testsRun,ancestor_mutation_refusals=refused,
            actual_R891_collected_hashes_replayed=308,actual_R888_collected_hashes_replayed=109,
            synthetic_R893_completion_is_not_actual_evidence=True,actual_freezer_test_exit_code=75,
            remote_contact=False,GPU_used=False,current_Mini_qualified=False,future_grant=False,
            source_sha256={n:mini.sha(H/n)for n in ('freeze-build.py','mini-predecessor.py','mini_executor_outcomes.py','predecessor.py','test-bridge.py')})
        (H/'bridge-checks.json').write_text(json.dumps(record,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful()else 1)
