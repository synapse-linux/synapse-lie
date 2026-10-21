# SPDX-License-Identifier: MIT
"""Reader controls use synthetic host timestamps; they are not GPU evidence."""
import importlib.util
import io
import struct
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('stage_review',Path(__file__).with_name('review-ssm-stages.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

def values(rows=2048):
    data=[r.POISON]*(r.CAPACITY+2*r.GUARD)
    for wave in range(((rows+127)//128)*64*8):
        at=r.GUARD+wave*3;base=1000000+wave*10
        data[at:at+3]=[base,base+2000,base+2500]
    return data

def record(kind,index,rows):
    data=values(rows)
    return struct.pack('<4Q',kind,index,rows,len(data))+struct.pack('<'+str(len(data))+'Q',*data)

class Markers(unittest.TestCase):
    def test_valid_and_nonadditive(self):
        s=r.sample_check(values(),2048,1000,100)
        self.assertEqual(s['waves'],8192)
        self.assertEqual(s['loop_issue_to_barrier_ms']['median'],2)
        self.assertEqual(s['epilogue_issue_ms']['median'],.5)
        self.assertFalse(s['additive_latency'])
        self.assertFalse(s['store_completion_included'])

    def test_poison_order_guards_and_event_bound(self):
        for at,value in [(0,0),(r.GUARD,0),(r.GUARD,r.POISON),
                         (r.GUARD+1,1),(r.GUARD+2,1000000),
                         (r.GUARD+8192*3,0),(-1,0)]:
            with self.subTest(at=at,value=value):
                data=values();data[at]=value
                with self.assertRaises(AssertionError):r.sample_check(data,2048,1000,100)
        for event in [0,-1,float('nan'),float('inf'),1]:
            with self.subTest(event=event):
                with self.assertRaises(AssertionError):r.sample_check(values(),2048,1000,event)
        with self.assertRaises(AssertionError):r.sample_check(values()[:-1],2048,1000)

    def test_metadata_rate(self):
        good=dict(schema='lie.ssm-stage-samples.v1',wall_clock_khz=1000,
            capacity_words=r.CAPACITY,guard_words=16,marks_per_wave=3,
            timer='wall_clock64',store_completion_sampled=False)
        self.assertEqual(r.identity_check([good]),1000)
        for value in [0,-1,True,1000.0,float('nan')]:
            with self.subTest(value=value):
                with self.assertRaises(AssertionError):r.identity_check([dict(good,wall_clock_khz=value)])
        with self.assertRaises(AssertionError):r.identity_check([dict(good,timer='clock64')])
        with self.assertRaises(AssertionError):r.identity_check([dict(good,store_completion_sampled=True)])
        with self.assertRaises(AssertionError):r.identity_check([good,good])

    def test_complete_file_order_and_truncation(self):
        raw=b''.join(record(0,i,n) for i,n in enumerate(r.arrays.ROWS))
        raw+=b''.join(record(1,i,2048) for i in range(8))
        timing=[dict(candidate_ms=100) for _ in range(8)]
        result=r.read_samples(io.BytesIO(raw),1000,timing)
        self.assertEqual(len(result),19)
        for bad in [raw[:-1],raw+b'x',b'',bytes(32)+raw[32:]]:
            with self.subTest(length=len(bad)):
                with self.assertRaises(AssertionError):r.read_samples(io.BytesIO(bad),1000,timing)

if __name__=='__main__':unittest.main()
