# SPDX-License-Identifier: MIT
"""Reject corrupted scalar outputs, affine headers, graphs and timing scope."""
import copy
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

P=Path(__file__).with_name('review-q2-panel-native.py')
spec=importlib.util.spec_from_file_location('q2_native_review',P)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def graph_fixture():
    symbols=dict(parent='_Zparent',candidate='_Zcandidate',pack='_Zpack')
    source,panel=0x10000000,0x40000000
    rows=[]
    for scope,count in [('refresh',2),('timing-native',48),('timing-panel',48)]:
        for bank in reversed(range(count)):
            arm=bank if scope=='refresh' else int(scope=='timing-panel')
            n=48 if scope=='refresh' else bank
            args=[panel if arm else source,0x70000000+n*0x10000,0x80000000+n*0x1000,
                  (0xa0000000 if arm else 0x90000000)+n*0x40000,*m.SCALARS,0]
            rows.append(dict(graph_node=scope,bank=bank,arm=arm,symbol=symbols['candidate' if arm else 'parent'],
                grid=[640,1,2],block=[32,8,1],dynamic_lds=0,arguments=args))
        count+=int(scope=='refresh')
        rows += [dict(graph_edge=scope,**{'from':i,'to':i+1}) for i in reversed(range(count-1))]
        rows.append(dict(graph_edges=scope,nodes=count,edges=count-1))
    rows.append(dict(graph_pack='refresh',symbol=symbols['pack'],grid=[10240,1,1],block=[256,1,1],dynamic_lds=0,source=source,panel=panel))
    return rows,symbols


class Reader(unittest.TestCase):
    def test_complete_output_and_inactive_guards(self):
        raw=struct.pack('<f',-83.125)*16+b'\0'*(25600*4)+struct.pack('<f',-83.125)*16
        ids=[2**31-1]*16+[-1]*10+[2**31-1]*16
        m.full(raw,raw,ids)
        for index in [0,63,64,len(raw)//2,len(raw)-1]:
            bad=bytearray(raw);bad[index]^=1
            with self.assertRaises(AssertionError):m.full(raw,bad,ids)
        for value in [float('nan'),float('inf'),1.0]:
            bad=bytearray(raw);struct.pack_into('<f',bad,64,value)
            with self.assertRaises(AssertionError):m.full(bad,bad,ids)
        for bad in [raw[:-1],raw+b'0']:
            with self.assertRaises(AssertionError):m.full(bad,bad,ids)

    def test_independent_physical_768_affine_oracle(self):
        block=bytes([0x11]*16+[0xff]*64)+struct.pack('<2e',1.,.5)
        x=(struct.pack('<2e',.25,7.)+bytes([1]*32))*24
        self.assertEqual(m.encoded_value(block*3,x),(480.,480.))
        zero_codes=bytes([0x11]*16+[0]*64)+struct.pack('<2e',1.,.5)
        self.assertEqual(m.encoded_value(zero_codes*3,x),(-96.,96.))
        source=b'\xa5'*64+(block*3)*2560
        hx=(struct.pack('<2e',.25,7.)+bytes([1]*32))*352
        ids=[2**31-1]*16+[0]*10+[2**31-1]*16
        out=struct.pack('<f',-83.125)*16+struct.pack('<f',480.)*25600+struct.pack('<f',-83.125)*16
        self.assertEqual(m.oracle(source,hx,ids,out),0.)
        wrong=bytearray(out);struct.pack_into('<f',wrong,64,0.)
        with self.assertRaises(AssertionError):m.oracle(source,hx,ids,wrong)
        # Dropping the physical final128 entries changes the expected output.
        tail=bytearray(x);tail[20*36:24*36]=(struct.pack('<2e',.25,7.)+bytes(32))*4
        self.assertEqual(m.encoded_value(block*3,tail),(400.,400.))

    def test_all_graph_arguments_and_dependencies(self):
        rows,symbols=graph_fixture()
        self.assertEqual(m.graph(rows,symbols)['actual_arguments'],1374)
        at=next(i for i,r in enumerate(rows) if r.get('graph_node')=='refresh' and r['arm']==1)
        for arg in range(14):
            wrong=copy.deepcopy(rows);wrong[at]['arguments'][arg]^=1
            with self.subTest(arg=arg):
                with self.assertRaises(AssertionError):m.graph(wrong,symbols)
        for key,value in [('grid',[640,1,3]),('block',[32,4,1]),('dynamic_lds',1),('arm',True),('bank',True),('symbol','_Zother')]:
            wrong=copy.deepcopy(rows);wrong[at][key]=value
            with self.assertRaises(AssertionError):m.graph(wrong,symbols)
        edge=next(i for i,r in enumerate(rows) if r.get('graph_edge')=='refresh')
        wrong=copy.deepcopy(rows);wrong[edge]['to']=0
        with self.assertRaises(AssertionError):m.graph(wrong,symbols)
        for wrong in [rows[:-1],rows+rows[:1]]:
            with self.assertRaises(AssertionError):m.graph(wrong,symbols)

    def test_timing_protocol_and_nonfinite_rejection(self):
        rows=[dict(timing_round=i,warmup=i<2,first=i%2,calls=192,conditioning_graphs=2,native_ms=10.+i*.01,panel_ms=9.9+i*.01) for i in range(14)]
        self.assertEqual(m.timings(rows)['favorable_pairs'],12)
        for key,value in [('warmup',False),('first',1),('calls',48),('conditioning_graphs',0),('native_ms',0.),('panel_ms',float('nan'))]:
            wrong=copy.deepcopy(rows);wrong[0][key]=value
            with self.assertRaises(AssertionError):m.timings(wrong)
        for wrong in [rows[:-1],rows+rows[:1]]:
            with self.assertRaises(AssertionError):m.timings(wrong)

    def test_missing_actual_GPU_evidence_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            p=subprocess.run([sys.executable,'-B',str(P),directory,'0'*64],capture_output=True,text=True)
            self.assertEqual(p.returncode,1)
            self.assertIs(json.loads(Path(directory,'independent-review.json').read_text())['passed'],False)

if __name__=='__main__':unittest.main()
