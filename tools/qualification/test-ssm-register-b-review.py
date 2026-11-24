# SPDX-License-Identifier: MIT
"""CPU-only ownership-wrapper controls; shared numerical oracles run separately."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('ssm_register_b',Path(__file__).with_name('review-ssm-register-b.py'))
review=importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def fixture(root):
    image=root/'loaded-images';image.mkdir()
    code=b'CPU-only-module-identity-fixture'
    targets=[]
    wanted=dict(bytes=len(code),sha256=hashlib.sha256(code).hexdigest())
    for role in ('parent','candidate'):
        (image/('expected-'+role+'.hsaco')).write_bytes(code)
        (image/('loaded-'+role+'-storage.hsaco')).write_bytes(code+bytes(8))
        targets.append(dict(name=role,expected_prefix_bytes=len(code),loaded_storage_bytes=len(code)+8))
    (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=1,targets=targets)))
    (root/'stage').write_bytes(b'frozen-stage-bytes')
    p=dict(schema='synapse-lie.ssm-register-b-component.v1',
        staged_sha256=dict(stage=hashlib.sha256(b'frozen-stage-bytes').hexdigest()),
        loaded_images={role:wanted for role in ('parent','candidate')})
    raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
    witnesses=[dict(q8_hex='same-weight-'+str(i%4),input_hex='input-'+str(i),parent_bits=i)
        for i in range(44)]
    write=lambda records:(root/'arrays.bin.gz.witness.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in records))
    write(witnesses)
    return p,hashlib.sha256(raw).hexdigest(),witnesses,write


class Wrapper(unittest.TestCase):
    def test_complete_module_prefix_and_report_rejections(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p,_,_,_=fixture(root)
            self.assertEqual(len(review.loaded_check(root,p)),2)
            image=root/'loaded-images';report=json.loads((image/'loaded-codeobjects.json').read_text())
            for change in (dict(passed=False),dict(memory_objects_observed=0),dict(targets=report['targets'][:1])):
                (image/'loaded-codeobjects.json').write_text(json.dumps(report|change))
                with self.assertRaises(AssertionError):review.loaded_check(root,p)
            (image/'loaded-codeobjects.json').write_text(json.dumps(report))
            old=(image/'loaded-candidate-storage.hsaco').read_bytes()
            (image/'loaded-candidate-storage.hsaco').write_bytes(b'x'+old[1:])
            with self.assertRaises(AssertionError):review.loaded_check(root,p)

    def test_wrapper_enforces_original_weights_and_changed_inputs(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p,want,witnesses,write=fixture(root)
            with patch.object(review.arrays,'check',return_value=dict(exact_bits=True))as reached:
                result=review.check(root,want)
                self.assertTrue(result['changed_graph_inputs_independently_checked'])
                reached.assert_called_once_with(root,want)
                for field,value in [('q8_hex','changed-weight'),('input_hex',witnesses[28]['input_hex'])]:
                    bad=copy.deepcopy(witnesses);bad[32][field]=value;write(bad)
                    with self.subTest(field=field),self.assertRaises(AssertionError):review.check(root,want)
                bad=copy.deepcopy(witnesses)
                for i in range(4):bad[32+i]['parent_bits']=bad[28+i]['parent_bits']
                write(bad)
                with self.assertRaises(AssertionError):review.check(root,want)
                write(witnesses);(root/'stage').write_bytes(b'wrong')
                with self.assertRaises(AssertionError):review.check(root,want)
                with self.assertRaises(AssertionError):review.check(root,'0'*64)


if __name__=='__main__':unittest.main()
