# SPDX-License-Identifier: MIT
"""Reader controls use synthetic host timestamps; they are not GPU evidence."""
import importlib.util
import copy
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

def clock_records():
    result=[]
    for round in range(8):
        for position in range(2):
            iterations=1048576 if (round+position)%2 else 65536
            begin=1000000+round*100000;duration=iterations//65536*1000
            data=[r.POISON]*128
            for lane in range(32):data[16+lane*3:19+lane*3]=[begin,begin+duration,r.advance(0x12345000+lane,iterations)]
            event=duration/1000+.025
            result.append(dict(round=round,position=position,iterations=iterations,warmup=round<2,
                event_ms=event,host_ns=int((event+1)*1e6),values=data))
    return result+[dict(clock_complete=True,cases=16,refusals=6)]

class Markers(unittest.TestCase):
    def test_affine_oracle_against_small_iterative_work(self):
        for seed in [0,0xffffffff,0x1234501f]:
            for count in [0,1,2,31,65536]:
                x=seed
                for _ in range(count):x=(x*1664525+1013904223)&0xffffffff
                self.assertEqual(r.advance(seed,count),x)

    def test_clock_rate_crosscheck(self):
        raw=clock_records()
        result=r.calibration_check(raw,1000)
        self.assertTrue(result['qualified'])
        self.assertEqual(result['checksum_values_verified'],512)
        self.assertEqual(len(result['comparisons']),6)
        # A plausible timer at half the correct scale must not qualify even
        # when its samples remain ordered and inside the event envelope.
        self.assertFalse(r.calibration_check(raw,2000)['qualified'])
        with self.assertRaises(AssertionError):r.calibration_check(raw,500)

    def test_corrupt_clock_work_and_protocol(self):
        base=clock_records()
        changes=[('values',0,0),('values',18,0),('values',112,0),
                 ('values',16,r.POISON),('values',19,1000001),
                 ('event_ms',None,0),('event_ms',None,float('nan')),
                 ('host_ns',None,1),('iterations',None,1048576),
                 ('round',None,False),('warmup',None,False)]
        for field,index,value in changes:
            with self.subTest(field=field,index=index):
                bad=copy.deepcopy(base)
                if index is None:bad[0][field]=value
                else:bad[0][field][index]=value
                with self.assertRaises(AssertionError):r.calibration_check(bad,1000)
        for bad in [base[:-1],base+[base[-1]],base[2:]+base[:2]]:
            with self.assertRaises(AssertionError):r.calibration_check(bad,1000)

    def test_instrument_perturbation_is_not_a_gain_gate(self):
        def timing(factors):
            pairs=[dict(native_ms=10,candidate_ms=10*f) for f in [1,1]+factors]
            return dict(pairs=pairs,latency_delta_pct=(sum(factors)/6-1)*100)
        for factor in [.96,1.0,1.04]:
            self.assertTrue(r.perturbation_check(timing([factor]*6))['qualified'])
        for factor in [.9,1.1]:
            self.assertFalse(r.perturbation_check(timing([factor]*6))['qualified'])
        self.assertFalse(r.perturbation_check(timing([1,1,1,1,.89,1.11]))['qualified'])
        bad=timing([1.04]*6);bad['latency_delta_pct']=0
        with self.assertRaises(AssertionError):r.perturbation_check(bad)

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
