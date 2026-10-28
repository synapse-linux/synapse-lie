# SPDX-License-Identifier: MIT
"""CPU refusal controls for the new scope and matched conditioning protocol."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from unittest.mock import patch


def module(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


review=module('pingpong_review','review-ssm-b-pingpong.py')
dispatch=module('old_dispatch','test-ssm-reviewer-dispatch.py')
old_fixture=module('old_wrapper_fixture','test-ssm-register-b-review.py')
arrays=review.original.arrays


def logs():
    rows,symbols=dispatch.SchemaDispatch.compact_logs('b_pingpong')
    for r in reversed(range(8)):
        at=next(i for i,x in enumerate(rows)if x.get('timing_round')==r)
        rows[at:at]=[dict(conditioning_round=r,arm=(r+order)%2,
                         graph_replays=8,calls=24,complete_before_event=True)
                     for order in range(2)]
    return rows,symbols


class PingpongReview(unittest.TestCase):
    def test_absent_numerics_fail_real_cli_and_typed_variant(self):
        rows,symbols=logs()
        with self.assertRaises(AssertionError):
            arrays.log_check(rows,False,b_pingpong=1,expected_symbols=symbols)
        with self.assertRaises(AssertionError):
            arrays.log_check(rows,False,b_pingpong=True,b_striped=True,expected_symbols=symbols)
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)
            raw=json.dumps(dict(schema='synapse-lie.ssm-b-pingpong-component.v1',
                cases=['fixture'],performance_assessed=False,
                operator_performance_planned=True,array_encoding='interleaved-16k-v1',
                staged_sha256={},function_symbols=symbols)).encode()
            (root/'plan.json').write_bytes(raw)
            command=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name(
                'review-ssm-b-pingpong.py')),str(root),hashlib.sha256(raw).hexdigest()],
                capture_output=True,timeout=20)
            self.assertEqual(command.returncode,1)
            self.assertIs(json.loads((root/'independent-review.json').read_text())['passed'],False)

    def test_matched_conditioning_keeps_slow_pair_and_all_full_arrays(self):
        rows,symbols=logs()
        result=arrays.log_check(rows,False,b_pingpong=True,expected_symbols=symbols)
        self.assertEqual(result['candidate_ms_per_call'],25/6)
        self.assertEqual(result['conditioning'],dict(graph_replays_per_arm=8,
            complete_calls_per_arm=24,rounds=8,excluded_from_events=True))
        self.assertEqual(result['captured_graph']['timing_argument_values'],102)
        for keyword in ('register_b','compact_q8'):
            with self.subTest(keyword=keyword),self.assertRaises(AssertionError):
                arrays.log_check(rows,False,expected_symbols=symbols,**{keyword:True})
        for slot,field,value in [(0,'conditioning_round',False),(0,'arm',True),
            (0,'calls',23),(1,'graph_replays',7),(1,'complete_before_event',False),
            (14,'arm',0),(15,'extra',1)]:
            bad=copy.deepcopy(rows);records=[x for x in bad if 'conditioning_round'in x]
            records[slot][field]=value
            with self.subTest(slot=slot,field=field),self.assertRaises(AssertionError):
                arrays.log_check(bad,False,b_pingpong=True,expected_symbols=symbols)
        for mode in ('missing','duplicate','late','lost_full_check','lost_warmup','wrong_variant'):
            bad=copy.deepcopy(rows);at=next(i for i,x in enumerate(bad)if 'conditioning_round'in x)
            if mode=='missing':bad.pop(at)
            elif mode=='duplicate':bad.insert(at,copy.deepcopy(bad[at]))
            elif mode=='late':bad.insert(at+3,bad.pop(at))
            elif mode=='lost_full_check':bad.pop(next(i for i,x in enumerate(bad)if 'timing_full_arrays_verified'in x))
            elif mode=='lost_warmup':bad.pop(next(i for i,x in enumerate(bad)if x.get('timing_round')==0))
            else:bad[0]['register_b']=bad[0].pop('b_pingpong')
            with self.subTest(mode=mode),self.assertRaises((AssertionError,StopIteration)):
                arrays.log_check(bad,False,b_pingpong=True,expected_symbols=symbols)

    def test_schema_reaches_same_full_numeric_reader(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);_,symbols=logs()
            raw=json.dumps(dict(schema='synapse-lie.ssm-b-pingpong-component.v1',cases=['fixture'],
                performance_assessed=False,operator_performance_planned=True,array_encoding='interleaved-16k-v1',function_symbols=symbols)).encode()
            (root/'plan.json').write_bytes(raw);(root/'fixture.jsonl').write_text('{"scope_probe":true}\n')
            def inspect(records,group4,**kwargs):
                self.assertEqual(records,[dict(scope_probe=True)]);self.assertFalse(group4)
                self.assertEqual(kwargs,dict(b_pingpong=True,expected_symbols=symbols))
                raise dispatch.ReachedArrayPhase
            with patch.object(arrays,'log_check',side_effect=inspect),self.assertRaises(dispatch.ReachedArrayPhase):
                arrays.check(root,hashlib.sha256(raw).hexdigest())

    def test_wrapper_keeps_complete_module_weights_and_changed_input_checks(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p,_,witnesses,write=old_fixture.fixture(root)
            p['schema']='synapse-lie.ssm-b-pingpong-component.v1'
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
            with patch.object(arrays,'check',return_value=dict(exact_bits=True))as reached:
                result=review.check(root,want)
                self.assertTrue(result['changed_graph_inputs_independently_checked'])
                reached.assert_called_once_with(root,want)
                for field,value in [('q8_hex','different-weight'),('input_hex',witnesses[28]['input_hex'])]:
                    bad=copy.deepcopy(witnesses);bad[32][field]=value;write(bad)
                    with self.subTest(field=field),self.assertRaises(AssertionError):review.check(root,want)
                write(witnesses)
                with self.assertRaises(AssertionError):review.original.check(root,want)
                image=root/'loaded-images'/'loaded-parent-storage.hsaco';image.write_bytes(b'corrupted')
                with self.assertRaises(AssertionError):review.check(root,want)


if __name__=='__main__':unittest.main()
