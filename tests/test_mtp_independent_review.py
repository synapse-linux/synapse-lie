#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent saved-row review contracts; synthetic CPU data, NOT-INFERENCE."""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('independent_review',
    ROOT/'tools/qualification/mtp_independent_review.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
FIXTURE_BINARY = None
if '--fixture' in sys.argv:
    i = sys.argv.index('--fixture')
    FIXTURE_BINARY = Path(sys.argv[i+1]).resolve()
    del sys.argv[i:i+2]


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lie-independent-review-')
        self.root = Path(self.temp.name)
        self.case = self.root/'case.json'
        self.case.write_text(json.dumps(dict(context=512, chunk=16, seed=42,
            prompt_ids=[1,2], prefix_ids=[3], independent_prefix_oracle=True)))
        self.capture = self.root/'capture'
        self.capture.mkdir()
        self.controls = dict(temperature=1,top_k=20,top_p=.95,dry_multiplier=1,
                             dry_sequence_breakers=['\n',':','"','*'])
        self.data = dict(schema='synapse-lie.mtp-frontier-capture.v1',
            binary_encoding='native little-endian F32/I32/U32; penalties are U32 triples',
            case_sha256=hashlib.sha256(self.case.read_bytes()).hexdigest(),
            classification='NOT-INFERENCE',capture_valid=True,completed_arms=11,
            independent_prefix_oracle_requested=True,context=512,chunk=16,seed=42,
            vocab=4,prompt_count=2,forced_prefix_count=1,warmup=[],warmup_cycles_limit=0,new_warmup_tokens=0,
            common_frontier_tokens=3,generation_controls=self.controls,
            arms=[dict(arm=0,requested_budget=1,emitted=1,actual_status=0,stop=0)]+[{}]*10,
            independent_prefix_oracle=dict(rebuilt_without_state_restore=True,
                forced_generated_tokens=0,restored_state_first_forward_checked=True,
                comparison_complete=True),artifacts={})
        self.row = struct.pack('<4f',1,2,3,4)
        for name in ['forced-frontier.f32','common-frontier.f32',
                     'independent-forced-frontier.f32','independent-common-frontier.f32',
                     'independent-after-seed.f32','arm-00-frontier.f32']:
            self.blob(name,self.row)
        self.blob('arm-00-output.i32',struct.pack('<i',2))
        for phase in ['before_warmup','after_warmup','after_confirmed_seed']:
            self.data['independent_prefix_oracle'][phase]=dict(different_elements=0,max_abs=0,rms=0)

    def tearDown(self):
        self.temp.cleanup()

    def blob(self,name,raw):
        (self.capture/name).write_bytes(raw)
        self.data['artifacts'][name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

    def run_review(self):
        (self.capture/'capture.json').write_text(json.dumps(self.data))
        return review.review_independent_prefix(self.case,self.capture,self.controls,
                                               allow_synthetic=True)

    def test_complete_recomputed_independent_and_actual_first_forward(self):
        result=self.run_review()
        self.assertTrue(result['passed'])
        self.assertTrue(result['actual_first_forward_checked'])
        self.assertFalse(result['numerical_differences_found'])
        self.assertFalse(result['full_capture_operational_review_performed'])
        self.assertFalse(result['quality_qualified'])

    def test_real_differences_are_reported_without_quality_veto(self):
        changed=struct.pack('<4f',1.5,2,3,4)
        self.blob('independent-after-seed.f32',changed)
        self.data['independent_prefix_oracle']['after_confirmed_seed']=dict(
            different_elements=1,max_abs=.5,rms=.25)
        result=self.run_review()
        self.assertTrue(result['passed']and result['numerical_differences_found'])
        self.assertFalse(result['numerical_differences_are_quality_veto'])

    def test_missing_modes_phase_and_first_forward_refuse(self):
        baseline=copy.deepcopy(self.data)
        mutations=[lambda d:d.pop('independent_prefix_oracle'),
            lambda d:d.__setitem__('independent_prefix_oracle_requested',False),
            lambda d:d.__setitem__('capture_valid',False),
            lambda d:d.__setitem__('completed_arms',10),
            lambda d:d['independent_prefix_oracle'].pop('after_confirmed_seed'),
            lambda d:d['independent_prefix_oracle'].__setitem__('rebuilt_without_state_restore',False),
            lambda d:d['independent_prefix_oracle'].__setitem__('comparison_complete',False),
            lambda d:d['independent_prefix_oracle'].__setitem__('restored_state_first_forward_checked',False)]
        for mutate in mutations:
            with self.subTest(control=mutations.index(mutate)):
                self.data=copy.deepcopy(baseline);mutate(self.data)
                with self.assertRaises(review.ReviewError):self.run_review()

    def test_annotation_corruption_is_sensitive(self):
        baseline=copy.deepcopy(self.data)
        for phase in ['before_warmup','after_warmup','after_confirmed_seed']:
            for key,value in [('different_elements',1),('max_abs',.5),('rms',.25),
                              ('different_elements',True),('rms',True),('rms',float('nan'))]:
                with self.subTest(phase=phase,key=key,value=value):
                    self.data=copy.deepcopy(baseline)
                    self.data['independent_prefix_oracle'][phase][key]=value
                    with self.assertRaises(review.ReviewError):self.run_review()

    def test_hashed_row_missing_symlink_truncation_and_nonfinite_refuse(self):
        name='independent-common-frontier.f32';p=self.capture/name
        p.unlink()
        with self.assertRaises(OSError):self.run_review()
        p.symlink_to(self.capture/'common-frontier.f32')
        with self.assertRaises(OSError):self.run_review()
        p.unlink();p.write_bytes(self.row[:-1])
        with self.assertRaises(review.ReviewError):self.run_review()
        self.blob(name,struct.pack('<4f',1,2,3,math.inf))
        with self.assertRaises(review.ReviewError):self.run_review()

    def test_policy_and_case_bindings_refuse_substitution(self):
        self.controls=copy.deepcopy(self.controls)
        self.controls['dry_multiplier']=0
        with self.assertRaises(review.ReviewError):self.run_review()
        self.controls=copy.deepcopy(self.data['generation_controls'])
        self.data['case_sha256']='0'*64
        with self.assertRaises(review.ReviewError):self.run_review()

    def test_terminal_without_first_forward_is_explicit_not_fabricated(self):
        oracle=self.data['independent_prefix_oracle']
        oracle['restored_state_first_forward_checked']=False
        oracle.pop('after_confirmed_seed')
        self.data['arms'][0].update(emitted=0,stop=1)
        self.blob('arm-00-output.i32',b'')
        self.data['artifacts'].pop('independent-after-seed.f32')
        (self.capture/'independent-after-seed.f32').unlink()
        result=self.run_review()
        self.assertFalse(result['actual_first_forward_checked'])
        self.assertEqual(result['first_forward_skip_reason'],'natural-terminal-no-forward')
        self.data['arms'][0]['stop']=0
        with self.assertRaises(review.ReviewError):self.run_review()

    def test_production_mode_rejects_synthetic_fixture(self):
        self.run_review()
        with self.assertRaises(review.ReviewError):
            review.review_independent_prefix(self.case,self.capture,self.controls)

    def test_duplicate_keys_and_nonfinite_JSON_refuse(self):
        for text in ['{"capture_valid":false,"capture_valid":true}','{"value":NaN}']:
            with self.assertRaises(review.ReviewError):review.document(text)

    def test_CLI_refusal_is_redacted_and_preserves_existing_output(self):
        self.run_review()
        controls=self.root/'controls.json';controls.write_text(json.dumps(self.controls))
        output=self.root/'review.json'
        command=[sys.executable,'-B',str(ROOT/'tools/qualification/mtp_independent_review.py'),
                 str(self.case),str(self.capture),str(controls),str(output)]
        child=subprocess.run(command,capture_output=True,timeout=10)
        self.assertEqual(child.returncode,1)
        public=json.loads(child.stdout);self.assertFalse(public['passed'])
        saved=output.read_bytes();detail=json.loads(saved)
        self.assertEqual(detail['error_category'],'independent-prefix-review-refused')
        self.assertEqual(set(detail),{'schema','passed','error_category','quality_qualified','GPU_used'})
        self.assertNotIn('prompt_ids',child.stdout.decode())
        child=subprocess.run(command,capture_output=True,timeout=10)
        self.assertNotEqual(child.returncode,0)
        self.assertEqual(output.read_bytes(),saved)

    def test_requested_warmup_cannot_be_silently_omitted(self):
        c=json.loads(self.case.read_text());c['warmup_cycles']=2
        self.case.write_text(json.dumps(c))
        self.data['case_sha256']=hashlib.sha256(self.case.read_bytes()).hexdigest()
        self.data['warmup_cycles_limit']=2
        with self.assertRaises(review.ReviewError):self.run_review()
        self.data['warmup']=[dict(cycle=0,emitted=2,drafted=1,accepted=1,stop=0)]
        self.data['new_warmup_tokens']=2;self.data['common_frontier_tokens']=5
        self.data['independent_prefix_oracle']['forced_generated_tokens']=2
        with self.assertRaises(review.ReviewError):self.run_review()
        self.data['warmup']=[dict(cycle=0,emitted=8,drafted=7,accepted=7,stop=0)]
        self.data['new_warmup_tokens']=8;self.data['common_frontier_tokens']=11
        self.data['independent_prefix_oracle']['forced_generated_tokens']=8
        self.assertTrue(self.run_review()['passed'])

    def test_invalid_document_arm_record_encoding_types_refuse(self):
        baseline=copy.deepcopy(self.data)
        mutations=[lambda d:d.__setitem__('binary_encoding','big-endian'),
            lambda d:d.__setitem__('forced_prefix_count',True),
            lambda d:d['arms'].__setitem__(0,1),
            lambda d:d['arms'][0].__setitem__('requested_budget',True),
            lambda d:d['artifacts'].__setitem__('forced-frontier.f32',0),
            lambda d:d['arms'][0].__setitem__('stop',1)]
        for mutate in mutations:
            self.data=copy.deepcopy(baseline);mutate(self.data)
            with self.assertRaises(review.ReviewError):self.run_review()
        (self.capture/'capture.json').write_text('[]')
        with self.assertRaises(review.ReviewError):
            review.review_independent_prefix(self.case,self.capture,self.controls,
                                             allow_synthetic=True)

    @unittest.skipUnless(FIXTURE_BINARY is not None, 'Requires explicit synthetic C17 writer fixture')
    def test_actual_C17_writer_reports_cold_warm_terminal_and_changed_rows(self):
        expected=dict(temperature=1,top_k=20,top_p=.95,frequency_penalty=0,
            presence_penalty=0,repeat_penalty=1,repeat_last_n=64,
            dry_multiplier=1,dry_base=1.75,dry_allowed_length=2,dry_penalty_last_n=64,
            dry_sequence_breakers=['\n',':','"','*'])
        controls=['--dry-multiplier','1','--dry-base','1.75',
                  '--dry-allowed-length','2','--dry-penalty-last-n','64']
        for name,warm,terminal,changed in [('cold',0,False,False),
                ('warm',2,False,False),('terminal',0,True,False),
                ('changed-independent-rows',2,False,True)]:
            with self.subTest(mode=name):
                case=self.root/(name+'.json');output=self.root/(name+'-capture')
                value=dict(context=512,chunk=16,seed=42,rope='native',
                    prompt_ids=[6 if terminal else 3,10,5],prefix_ids=[193,194,195],
                    independent_prefix_oracle=True,warmup_cycles=warm,penalty_argv=controls)
                case.write_text(json.dumps(value));case.chmod(0o600)
                pin=hashlib.sha256(case.read_bytes()).hexdigest()
                env=dict(os.environ,LIE_FRONTIER_EXPECT_PENALTIES='standard-dry')
                env.pop('LIE_FRONTIER_FIXTURE_FAULT',None)
                if changed:env['LIE_FRONTIER_FIXTURE_FAULT']='independent-prefix'
                child=subprocess.run([str(FIXTURE_BINARY),':embedded-mtp-fixture:',
                    str(case),pin,str(output),':embedded-mtp-fixture:'],
                    capture_output=True,env=env,timeout=20)
                self.assertEqual(child.returncode,0,child.stderr.decode())
                result=review.review_independent_prefix(case,output,expected,allow_synthetic=True)
                self.assertEqual(result['actual_first_forward_checked'],not terminal)
                self.assertEqual(result['numerical_differences_found'],changed)
                self.assertFalse(result['full_capture_operational_review_performed'])


if __name__=='__main__':
    unittest.main()
