# SPDX-License-Identifier: MIT
"""Host-only counterexamples for the frozen HC timestamp interpretation."""
import copy
import importlib.util
import io
import struct
import unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('hc_stages',Path(__file__).with_name('review-hc-moe-stages.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

def values(rows=16):
    result=[r.POISON]*(r.CAPACITY+32)
    for wave in range(rows*8):
        at=16+wave*6;base=100000+wave
        result[at:at+6]=[base,base+10,base+10,base+30,base+40,base+40]
    return result

def record(kind,index,rows):
    v=values(rows)
    return struct.pack('<4Q',kind,index,rows,len(v))+struct.pack('<'+str(len(v))+'Q',*v)

class Markers(unittest.TestCase):
    def test_actual_graph_record_protocol(self):
        spec=importlib.util.spec_from_file_location('hc_stage_parent_tests',Path(__file__).with_name('test-hc-moe-wave-scale-review.py'))
        base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
        records=base.records()
        for row in records:
            if 'wave_scale'in row:row['instrumented']=row.pop('wave_scale')
        records[-1:-1]=[dict(stage_graph_binding=v,original_arguments_checked=16,
            total_arguments_checked=17 if v else 16,stamp_pointer_checked=bool(v))for v in range(2)]
        self.assertEqual(len(r.protocol(records)[0]),12)
        for variant in range(2):
            for key,value in [('original_arguments_checked',15),('total_arguments_checked',18),
                              ('stamp_pointer_checked',not bool(variant))]:
                bad=copy.deepcopy(records)
                next(row for row in bad if row.get('stage_graph_binding')==variant)[key]=value
                with self.assertRaises(AssertionError):r.protocol(bad)

    def test_nonadditive_and_subtick(self):
        s=r.sample_check(values(),16,1000)
        self.assertEqual(s['waves'],128)
        self.assertFalse(s['additive_latency'])
        self.assertFalse(s['store_completion_included'])
        self.assertEqual(s['phases_ms']['residual_norm_partials']['zero_tick_intervals'],128)
        self.assertEqual(s['phases_ms']['expert_prepare']['median'],.01)
        self.assertEqual(s['final_fold_work_wave'],0)
        self.assertEqual(set(s['per_wave_phases_ms']),set(map(str,range(8))))
        self.assertEqual(s['per_wave_phases_ms']['0']['expert_prepare']['median'],.01)

    def test_poison_order_guards_empty_and_types(self):
        for at,value in [(0,0),(-1,0),(16,0),(16,r.POISON),(17,99999),
                         (21,100000),(16+128*6,0),(18,True),(19,-1)]:
            with self.subTest(at=at,value=value):
                data=values();data[at]=value
                with self.assertRaises(AssertionError):r.sample_check(data,16,1000)
        for row in [0,15,2050,True]:
            with self.assertRaises(AssertionError):r.sample_check(values(),row,1000)
        for rate in [0,-1,1000.0,True]:
            with self.assertRaises(AssertionError):r.sample_check(values(),16,rate)
        with self.assertRaises(AssertionError):r.sample_check(values()[:-1],16,1000)
        for event in [0,-1,float('nan'),.001]:
            with self.assertRaises(AssertionError):r.sample_check(values(),16,1000,event)

    def test_metadata(self):
        good=dict(schema='lie.hc-moe-stage-samples.v1',wall_clock_khz=1000,
            capacity_words=r.CAPACITY,guard_words=16,marks_per_wave=6,
            timer='wall_clock64',store_completion_sampled=False)
        self.assertEqual(r.identity_check([good]),1000)
        for k,v in [('schema','lie.ssm-stage-samples.v1'),('marks_per_wave',3),
                    ('wall_clock_khz',True),('capacity_words',r.CAPACITY-1),
                    ('store_completion_sampled',True)]:
            with self.assertRaises(AssertionError):r.identity_check([dict(good,**{k:v})])

    def test_complete_protocol_and_truncations(self):
        cases=r.sample_cases();self.assertEqual(len(cases),32)
        raw=b''.join(record(*c)for c in cases)
        timing=[dict(timing_round=i,instrumented=True,milliseconds=200)for i in range(8)]
        self.assertEqual(len(r.read_samples(io.BytesIO(raw),1000,timing)),32)
        for bad in [raw[:-1],raw+b'x',b'',bytes(32)+raw[32:]]:
            with self.assertRaises(AssertionError):r.read_samples(io.BytesIO(bad),1000,timing)
        with self.assertRaises(AssertionError):r.read_samples(io.BytesIO(raw),1000,timing[:-1])

    def test_perturbation_both_signs_and_missing_pairs(self):
        good=dict(samples_ms=dict(native=[1]*6,candidate=[1.02]*6),latency_change_percent=2)
        self.assertTrue(r.perturbation_check(good)['qualified'])
        for factor in [.89,1.11]:
            bad=dict(samples_ms=dict(native=[1]*6,candidate=[factor]*6),latency_change_percent=(factor-1)*100)
            self.assertFalse(r.perturbation_check(bad)['qualified'])
        bad=copy.deepcopy(good);bad['samples_ms']['native'].pop()
        with self.assertRaises(AssertionError):r.perturbation_check(bad)

if __name__=='__main__':unittest.main()
