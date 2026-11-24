# SPDX-License-Identifier: MIT
"""CPU controls for native verifier evidence; no benchmark task is executed."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import mini_verifier_evidence as verifier


SCRIPT = ('curl -LsSf '+verifier.UV_INSTALLER+' | sh\n'
          'source $HOME/.local/bin/env\nuvx \\\n'
          '  -w pytest pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py\n')
STDOUT = ('curl: (22) The requested URL returned error: 503\n'
          'failed to download '+verifier.UV_ARCHIVE+'\n'
          '/tests/test.sh: line 10: /root/.local/bin/env: No such file or directory\n'
          '/tests/test.sh: line 19: uvx: command not found\n')


def fixture(temp):
    directory = Path(temp)/'window'
    root = directory/'window'
    relative = 'q2/benchmark/jobs/job/task__one/result.json'
    native = dict(task_name='terminal-bench/task', finished_at='2026-11-08T00:00:00Z',
                  exception_info=None, verifier_result={'rewards':{'reward':0.0}})
    script_name = 'tasks/task/tests/test.sh'
    plan = dict(label='window',evaluation={'jobs':[dict(task='task',job_name='job')]},
                benchmark_source_manifest={'files':{script_name:verifier.sha(SCRIPT.encode())}})
    files = {'plan.json':json.dumps(plan).encode(),relative:json.dumps(native).encode(),
             'q2/benchmark/'+script_name:SCRIPT.encode(),
             str(Path(relative).parent/'verifier/test-stdout.txt'):STDOUT.encode()}
    for name, raw in files.items():
        path = root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
    strong = dict(label='window',artifact_hashes={n:verifier.sha(raw) for n,raw in files.items()})
    strong_raw = json.dumps(strong).encode()
    (root/'strong-closure.json').write_bytes(strong_raw)
    row = dict(window='window',task='task',passed=False,reward=0,exception_type=None,
               native_receipt_sha256=verifier.sha(files[relative]))
    return directory,root,row,{'window':verifier.sha(strong_raw)}


class Evidence(unittest.TestCase):
    def test_actual_shape_bootstrap_is_not_a_pytest_count(self):
        observed = verifier.bootstrap_observation(STDOUT,SCRIPT,False)
        self.assertTrue(observed['verifier_bootstrap_failure_observed'])
        result = verifier.classify(False,None,observed,None)
        self.assertEqual(result['classification'],'VERIFIER_BOOTSTRAP_HTTP_503')
        self.assertFalse(result['comparison_eligible'])
        self.assertNotIn('failed_tests',result)

    def test_preinstalled_tool_completed_tests_and_partial_markers_are_not_bootstrap_failure(self):
        for text,script,present in ((STDOUT,SCRIPT,True),
                                   (STDOUT+'===== test session starts =====\n',SCRIPT,False),
                                   (STDOUT.replace('uvx: command not found','uvx is installed'),SCRIPT,False),
                                   (STDOUT.replace(verifier.UV_ARCHIVE,'https://private.invalid/SECRET'),SCRIPT,False),
                                   (STDOUT,SCRIPT.replace(verifier.UV_INSTALLER,'PRIVATE'),False),
                                   ('503\nfailed to download',SCRIPT,False)):
            with self.subTest(present=present):
                observation = verifier.bootstrap_observation(text,script,present)
                self.assertFalse(observation['verifier_bootstrap_failure_observed'])
                self.assertNotIn('SECRET',json.dumps(observation))

    def test_native_pass_exception_missing_detail_and_valid_assertion_stay_distinct(self):
        no_failure = verifier.bootstrap_observation('',SCRIPT,False)
        for kind in ('AgentTimeoutError','BadRequestError'):
            self.assertTrue(verifier.classify(False,kind,no_failure,None)['comparison_eligible'])
        self.assertIsNone(verifier.classify(False,None,no_failure,None)['comparison_eligible'])
        self.assertEqual(verifier.classify(True,None,no_failure,None)['classification'],'NATIVE_PASS')
        document={'results':{'tests':[{'status':'passed'},{'status':'failed'}],
            'summary':dict(tests=2,passed=1,failed=1,skipped=0,pending=0,other=0)}}
        summary=verifier.ctrf_summary(document)
        self.assertEqual(verifier.classify(False,None,no_failure,summary)['classification'],'NATIVE_VERIFIER_REPORT')
        bad=copy.deepcopy(document);bad['results']['summary']['failed']=0
        with self.assertRaises(AssertionError):verifier.ctrf_summary(bad)
        bad=copy.deepcopy(document);bad['results']['tests'][0]['status']='PRIVATE'
        with self.assertRaises(AssertionError):verifier.ctrf_summary(bad)
        failure=verifier.bootstrap_observation(STDOUT,SCRIPT,False)
        with self.assertRaises(AssertionError):verifier.classify(True,None,failure,None)

    def test_collected_hash_bound_positive_and_privacy(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,root,row,pins=fixture(temp)
            rows=[row]
            evidence=verifier.annotate(directory,rows,pins)
            self.assertFalse(rows[0]['verifier_comparison_eligible'])
            self.assertEqual(len(rows[0]['verifier_evidence_sha256']),64)
            encoded=json.dumps(evidence)
            for private in ('failed to download','/root/.local/bin/env','command not found','test session starts'):
                self.assertNotIn(private,encoded)
            self.assertEqual(row['reward'],0)
            self.assertFalse(row['passed'])

    def test_missing_tampered_external_or_traversal_inputs_refuse(self):
        for mode in ('wrong_strong','tampered_stdout','symlink','traversal','missing_bound','wrong_receipt'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as temp:
                directory,root,row,pins=fixture(temp)
                stdout=root/'q2/benchmark/jobs/job/task__one/verifier/test-stdout.txt'
                if mode=='wrong_strong':pins['window']='0'*64
                if mode=='tampered_stdout':stdout.write_text('different\n')
                if mode=='symlink':
                    outside=Path(temp)/'private';outside.write_text('SECRET')
                    stdout.unlink();stdout.symlink_to(outside)
                if mode=='traversal':row['window']='../window';pins[row['window']]=pins['window']
                if mode=='missing_bound':stdout.unlink()
                if mode=='wrong_receipt':row['native_receipt_sha256']='0'*64
                with self.assertRaises(AssertionError):verifier.annotate(directory,[row],pins)


if __name__=='__main__':unittest.main(verbosity=2)
