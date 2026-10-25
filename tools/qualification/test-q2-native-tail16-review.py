# SPDX-License-Identifier: MIT
"""CPU protocol/numerical rejecting controls, never GPU qualification."""
import copy
import gzip
import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native16_review', Path(__file__).with_name('review-q2-native-tail16.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class Review(unittest.TestCase):
    def test_encoded_oracle(self):
        weights=bytearray(252);inputs=[]
        for group in range(3):
            weights[group*84:group*84+16]=bytes([0x21])*16
            weights[group*84+16:group*84+80]=bytes([255])*64
            struct.pack_into('<2e',weights,group*84+80,(group+1)/64,(group+1)/128)
            inputs += [struct.unpack('<H',struct.pack('<e',group+1))[0]]*(256 if group<2 else 128)
        w=dict(weights=list(weights),input_bits=inputs,inverse=.5,output_bits=struct.unpack('<H',struct.pack('<e',38))[0])
        self.assertEqual(m.oracle.witness_check(w),(38,38))
        for kind in range(6):
            bad=copy.deepcopy(w)
            if kind==0:bad['weights']=[]
            if kind==1:bad['input_bits']=[]
            if kind==2:bad['input_bits'][17]=0x7c00
            if kind==3:bad['output_bits']=0
            if kind==4:bad['inverse']=1
            if kind==5:bad['weights'][84+80]=0;bad['weights'][84+81]=0
            with self.assertRaises((AssertionError,ValueError,OverflowError)):m.oracle.witness_check(bad)

    def test_all_half_patterns(self):
        finite=[];bad=[]
        for bits in range(65536):
            (finite if math.isfinite(struct.unpack('<e',struct.pack('<H',bits))[0]) else bad).append(bits)
        self.assertEqual((len(finite),len(bad)),(63488,2048))
        slots=25;total=(slots+13)*2560+33;start=16
        values=[0x7f7f]*total
        values[start:start+slots*2560]=(finite+[0]*(slots*2560-len(finite)))
        data=struct.pack('<'+str(total)+'H',*values);peak=0
        for off in range(0,len(data),16384):
            a=data[off:off+16384];peak=max(peak,m.oracle.chunk_check(a,a,off,slots,total,start))
        self.assertEqual(peak,0x7bff)
        first=bytearray(data[:16384])
        for bits in bad:
            struct.pack_into('<H',first,start*2,bits)
            with self.assertRaises(AssertionError):m.oracle.chunk_check(first,first,0,slots,total,start)

    def test_complete_archive(self):
        slots=1;start=16;total=(slots+13)*2560+33
        values=[0x7f7f]*total;values[start:start+2560]=[0]*2560
        a=struct.pack('<'+str(total)+'H',*values)
        case=dict(case=0,kind='corner',ordinal=0,mode=0,slots=1,offset=16,
            values=total,zero=True,fp64_relative_rms=0,fp64_relative_peak=0)
        witnesses=[dict(case=0,slot=0,row=(j*67+13)%2560,offset=16,inverse=-.5,
            weights=[0]*252,input_bits=[0]*640,output_bits=0)for j in range(32)]
        def payload(parent,candidate,header=None):
            out=bytearray(struct.pack('<4Q',*(header or(0,1,0,total))))
            for off in range(0,len(parent),16384):out+=parent[off:off+16384]+candidate[off:off+16384]
            return bytes(out)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);archive=root/'a.gz';witness=root/'w.jsonl'
            witness.write_text('\n'.join(map(json.dumps,witnesses))+'\n')
            with gzip.open(archive,'wb')as f:f.write(payload(a,a))
            result=m.array_records(archive,witness,[case]);self.assertEqual(result['full_array_pairs'],1)
            variants=[]
            different=bytearray(a);different[start*2]^=1;variants.append(payload(a,different))
            for at,bits in [(0,0),(start*2,0x7c00),((start+13)*2,0x3c00)]:
                corrupted=bytearray(a);struct.pack_into('<H',corrupted,at,bits);variants.append(payload(corrupted,corrupted))
            variants += [payload(a,a,header=(0,2,0,total)),payload(a,a)[:-1],payload(a,a)+b'!']
            for bad in variants:
                with gzip.open(archive,'wb')as f:f.write(bad)
                with self.assertRaises(AssertionError):m.array_records(archive,witness,[case])
            with gzip.open(archive,'wb')as f:f.write(payload(a,a))
            w=copy.deepcopy(witnesses);w[0]['output_bits']=0x3c00
            witness.write_text('\n'.join(map(json.dumps,w))+'\n')
            with self.assertRaises(AssertionError):m.array_records(archive,witness,[case])

    def test_case_and_graph_protocol(self):
        cases=m.expected_cases()
        logs=[dict(c,**({}if c['kind']=='reference'else dict(fp64_relative_rms=0,fp64_relative_peak=0)))for c in cases]
        self.assertEqual(len(m.numeric_metadata(logs)),1642)
        for ident,key,value in [(0,'slots',2),(55,'kind','real_graph'),(826,'mode',0),(58,'reference',0),(0,'exact_bits',False),(1,'case',True)]:
            bad=copy.deepcopy(logs);bad[ident][key]=value
            with self.assertRaises(AssertionError):m.numeric_metadata(bad)
        path=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'
        routes=json.loads(path.read_text())['routes'];symbols=dict(native48='native48',native16='native16');records=[]
        keys=['weights','input','inverse','bounds','rows','tiles_native','tiles_partition','output_native','output_candidate']
        banks={}
        for mode in range(2):
            for o in range(1,49):
                b=dict(bank=o,mode=mode,**m.route_facts(routes[o-1],mode))
                for i,k in enumerate(keys):b[k]=(0x1000000 if k=='input'else 0x4000000 if k=='inverse'else 0x1000000000+o*0x200000000+i*0x20000000)
                records.append(b);banks[mode,o]=b
        groups={f'all-{mode}-{arm}':[(mode,o,arm,part)for o in range(1,49)for part in range(2 if arm else 1)]for mode in range(2)for arm in range(2)}
        groups['changed']=[(0,24,0,0),(0,24,1,0),(0,24,1,1)]
        for label,seq in groups.items():
            for i,(mode,o,arm,part)in enumerate(seq):
                b=banks[mode,o];rows=b['down_tiles']if not arm else b['tail_tiles']if part else b['native_tiles']
                p=b['tiles_native']if not arm else b['tiles_partition']+(b['native_tiles']*4 if part else 0)
                args=[b['weights'],b['input'],p,b['bounds'],b['rows'],b['rows'],0,b['output_candidate'if arm else'output_native'],0,2560,640,b['inverse']]
                records.append(dict(graph_node=label,index=i,ordinal=o,arm=arm,part=part,symbol='native16'if arm and part else'native48',grid=[20,rows,1],block=[256,1,1],dynamic_lds=0,arguments=args))
                if i+1<len(seq):records.append(dict(graph_edge=label,**{'from':i,'to':i+1}))
            records.append(dict(graph_binding=label,nodes=len(seq),edges=len(seq)-1,explicit_arguments=len(seq)*12))
        self.assertEqual(m.graph_contract(records,routes,symbols)['explicit_arguments'],3492)
        index=next(i for i,r in enumerate(records)if'graph_node'in r)
        for kind in range(20):
            bad=copy.deepcopy(records)
            if kind<12:bad[index]['arguments'][kind]+=8
            elif kind==12:bad[index]['symbol']='native16'
            elif kind==13:bad[index]['grid'][1]+=1
            elif kind==14:bad[index]['block'][0]=128
            elif kind==15:bad[0]['rows_sha256']='0'*64
            elif kind==16:bad[0]['output_candidate']=bad[0]['output_native']
            elif kind==17:bad[index]['index']=False
            elif kind==18:bad.pop()
            else:bad[0]['native_tiles']+=1
            with self.assertRaises((AssertionError,KeyError)):m.graph_contract(bad,routes,symbols)

    def test_timing_protocol(self):
        logs=[]
        for mode in range(2):
            for route in ('prepare_upload_eager_wall','prepared_graph_wall'):
                for sample in range(8):
                    first=(58 if not mode else 874)+(384 if route=='prepared_graph_wall'else 0)+sample*48
                    logs.append(dict(timing=True,mode=mode,route=route,sample=sample,
                        warmup=sample<2,first_arm=sample%2,passes=3,operators_per_pass=48,
                        native_ms=100.,candidate_ms=99.,reference_first_case=first,verified_operators=48))
        result=m.timing(logs)
        self.assertEqual(len(result),4)
        for group in result.values():
            self.assertAlmostEqual(group['latency_delta_percent'],-1)
            self.assertEqual(group['favorable_pairs'],6)
        for key,value in [('native_ms',0),('candidate_ms',math.nan),('sample',True),
            ('warmup',False),('passes',1),('verified_operators',47),('reference_first_case',0),
            ('route','unknown'),('first_arm',True)]:
            bad=copy.deepcopy(logs);bad[0][key]=value
            with self.assertRaises(AssertionError):m.timing(bad)

if __name__=='__main__':unittest.main()
