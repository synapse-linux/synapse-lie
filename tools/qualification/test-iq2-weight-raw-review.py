# SPDX-License-Identifier: MIT
"""CPU reader fixtures: synthetic archives do not qualify GPU execution."""
import copy
import gzip
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('iq2_raw_reader',Path(__file__).with_name('review-iq2-weight-raw.py'))
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)

class RawReader(unittest.TestCase):
    def test_full_original_tuples_and_last_record(self):
        tuples=reader.expected_tuples()
        # Independent scalar original-layout construction, every row/group/code.
        out=bytearray()
        for row in range(reader.E*640):
            for group in range(80):
                block=row*10+group//8
                out.extend(struct.pack('<H',block&65535))
                out.extend(((block*37+((group%8)*8+j)*19)^(block>>8))&255 for j in range(8))
        self.assertEqual(tuples,out)
        array=bytes([0xa5])*64+tuples+bytes([0xa5])*64
        with tempfile.TemporaryDirectory()as directory:
            archive=Path(directory)/'CPU-fixture-only.gz'
            with gzip.open(archive,'wb',compresslevel=1)as f:
                for phase in range(0,16,2):
                    for arm in range(3):
                        f.write(struct.pack('<8I',0x49515241,1,phase,arm,reader.S,reader.W,64,reader.E));f.write(array)
            with gzip.open(archive,'rb')as f:self.assertEqual(len(reader.check_archive(f,tuples)),24)
            # A late fault must be detected after the first 23 correct full arrays.
            class LastRecordFault:
                def __init__(self,stream):self.stream=stream;self.arrays=0
                def read(self,size):
                    result=self.stream.read(size)
                    if size==len(array):
                        self.arrays+=1
                        if self.arrays==24:
                            bad=bytearray(result);bad[-65]^=1;result=bytes(bad)
                    return result
            with gzip.open(archive,'rb')as f,self.assertRaises(AssertionError):reader.check_archive(LastRecordFault(f),tuples)
    def test_each_field_guard_scale_code_and_record_order(self):
        tuples=bytes(range(160));array=bytes([0xa5])*64+tuples+bytes([0xa5])*64
        stride=32+len(array)
        good=b''.join(struct.pack('<8I',0x49515241,1,p,a,660,len(tuples),64,1)+array for p in (0,2)for a in range(3))
        check=lambda data:reader.check_archive(io.BytesIO(data),tuples,source_bytes=660,experts=1,phases=(0,2))
        self.assertEqual(len(check(good)),6)
        positions=[*range(32),32,95,96,97,98,103,104,105,96+159,96+160,stride-1,5*stride+stride-65]
        for at in positions:
            bad=bytearray(good);bad[at]^=1
            with self.subTest(at=at),self.assertRaises(AssertionError):check(bad)
        for bad in [good[:-1],good+b'\0',good[stride:],good[:stride]*2+good[2*stride:],good[:stride]+good[2*stride:3*stride]+good[stride:2*stride]+good[3*stride:]]:
            with self.assertRaises(AssertionError):check(bad)
    def test_full_log_types_and_each_failure(self):
        rows=[dict(iq2_transport=True,phase=p,arm=a,source_bytes=reader.S,tuple_bytes=reader.W,
            every_scale_group_observed=True,mismatches=0,guards=True)for p in range(0,16,2)for a in range(3)]
        rows.append(dict(complete=True,cases=24,closed=True,archive_closed=True,performance_assessed=False))
        reader.check_log(rows)
        for i in range(24):
            for key,value in [('phase',True),('arm',False),('source_bytes',1),('tuple_bytes',1),('mismatches',False),('mismatches',1),('guards',False),('every_scale_group_observed',False)]:
                bad=copy.deepcopy(rows);bad[i][key]=value
                with self.subTest(i=i,key=key,value=value),self.assertRaises(AssertionError):reader.check_log(bad)
        for key,value in [('complete',False),('cases',23),('closed',False),('archive_closed',False),('performance_assessed',True)]:
            bad=copy.deepcopy(rows);bad[-1][key]=value
            with self.assertRaises(AssertionError):reader.check_log(bad)
        for bad in [rows[:-1],rows+rows[-1:],rows[1:]]:
            with self.assertRaises(AssertionError):reader.check_log(bad)
    def test_missing_gpu_evidence_is_not_success(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);(root/'plan.json').write_text(json.dumps(dict(schema=reader.SCHEMA)))
            with self.assertRaises(AssertionError):reader.check(root,'0'*64)

if __name__=='__main__':unittest.main()
