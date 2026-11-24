# SPDX-License-Identifier: MIT
"""CPU-generated component arrays and rejecting controls; no GPU inference."""
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np
import argparse

path=Path(__file__).with_name('review-attention-query-group.py')
spec=importlib.util.spec_from_file_location('query_group_review',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def toy():
    out=[]
    for i,(n,start,pattern,selected,gate) in enumerate([(1,0,0,0,False),(4,0,0,0,True),
            (7,125,2,13,True),(3,508,1,0,True),(3,12,3,2,True)]):
        out.append(dict(index=i,n=n,start=start,pattern=pattern,selected=selected,
                        seed=0x9e3779b9^i,gate=gate,graph=False,timed=False))
    return out


def method_cases():
    out=toy()
    for _ in range(3):
        i=len(out);out.append(dict(index=i,n=7,start=29,pattern=2,selected=3,
            seed=0x9e3779b9^i,gate=True,graph=True,timed=False))
    i=len(out);out.append(dict(index=i,n=3,start=65,pattern=2,selected=2,
        seed=0x9e3779b9^i,gate=True,graph=False,timed=True))
    return out


def archive(cases,root):
    out=bytearray(b'LIEAQG1\0'+struct.pack('<I',len(cases)))
    positions=[]
    for s in cases:
        n=s['n'];first=(n-1)//4*4;rows=m.oracle_rows(s);mask=m.masks(s,root)
        truth=m.fp64(s,mask,rows);parent=truth.astype('<f4')
        header=(s['index'],n,s['start'],m.PITCH,s['pattern'],s['selected'],s['seed'],
                int(s['gate']),int(s['graph']),int(s['timed']),len(rows),first,n*m.WIDTH,n,(n+3)//4,0)
        positions.append(dict(header=len(out)))
        out.extend(struct.pack('<16I',*header))
        positions[-1]['mask']=len(out);out.extend(mask.astype('<u4').tobytes());out.extend(mask.astype('<u4').tobytes())
        positions[-1]['parent']=len(out);out.extend(parent.tobytes())
        positions[-1]['candidate']=len(out);out.extend(parent.tobytes())
        positions[-1]['tail']=len(out);out.extend(parent[first:].tobytes());out.extend(parent[first:].tobytes())
        out.extend(struct.pack('<'+'I'*len(rows),*rows))
        positions[-1]['truth']=len(out);out.extend(truth.astype('<f8').tobytes())
        positions[-1]['guard']=len(out);out.extend(b'\xa5'*(4*m.GUARD))
    out.extend(b'END1'+struct.pack('<I',len(cases)))
    return out,positions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wave-staging',action='store_true')
    parser.add_argument('--candidate-stem',default='WmmaWaveOwnedKAttentionKernel',
                        choices=['WmmaWaveOwnedKAttentionKernel','WmmaQkPrunedAttentionKernel','WmmaQkTaggedAttentionKernel'])
    parser.add_argument('--cpu-binary')
    args=parser.parse_args()
    arm_field='arm' if args.wave_staging else 'width'
    def check_archive(path,cases):
        return m.check_archive(path,cases,exact_pair=args.wave_staging,
                               candidate_queries=4 if args.wave_staging else 1)
    def check_log(path,cases):
        return m.check_log(path,cases,wave_staging=args.wave_staging,candidate_stem=args.candidate_stem)
    cases=method_cases();rejected=[]
    with tempfile.TemporaryDirectory(prefix='lie-attention-query-review-') as tmp:
        root=Path(tmp);p=root/'arrays.bin';data,offset=archive(cases,root);p.write_bytes(data)
        result=check_archive(p,cases);assert result['passed'] and result['complete_array_records']==9
        def refuse(name,change):
            broken=bytearray(data);change(broken);p.write_bytes(broken)
            try:check_archive(p,cases)
            except (AssertionError,ValueError,OverflowError,IndexError):rejected.append(name)
            else:raise AssertionError('Accepted corrupt archive: '+name)
        refuse('magic',lambda b:b.__setitem__(0,0))
        refuse('truncated',lambda b:b.__delitem__(slice(-7,None)))
        refuse('trailing',lambda b:b.extend(b'x'))
        refuse('record-count',lambda b:struct.pack_into('<I',b,8,0))
        refuse('shape',lambda b:struct.pack_into('<I',b,offset[2]['header']+4,8))
        refuse('changed-mask',lambda b:b.__setitem__(offset[2]['mask'],b[offset[2]['mask']]^1))
        refuse('candidate-NaN',lambda b:struct.pack_into('<f',b,offset[2]['candidate'],float('nan')))
        refuse('parent-inf',lambda b:struct.pack_into('<f',b,offset[2]['parent'],float('inf')))
        refuse('candidate-poison',lambda b:struct.pack_into('<f',b,offset[2]['candidate'],-12345))
        refuse('one-corrupt-output',lambda b:struct.pack_into('<f',b,offset[2]['candidate']+123*4,1.0))
        if args.wave_staging:
            def one_ulp(b):
                at=offset[2]['candidate']+123*4
                bits=struct.unpack_from('<I',b,at)[0]
                struct.pack_into('<I',b,at,bits^1)
            refuse('one-ULP-output-under-old-tolerance',one_ulp)
            refuse('signed-zero-output',lambda b:struct.pack_into('<I',b,offset[4]['candidate'],0x80000000))
        refuse('FP64-NaN',lambda b:struct.pack_into('<d',b,offset[2]['truth'],float('nan')))
        refuse('FP64-value',lambda b:struct.pack_into('<d',b,offset[2]['truth'],0.5))
        refuse('tail',lambda b:struct.pack_into('<f',b,offset[2]['tail'],0.5))
        refuse('guard',lambda b:b.__setitem__(offset[2]['guard'],0))
        def shared_wrong(b):
            for role in ('parent','candidate'):struct.pack_into('<f',b,offset[2][role]+123*4,1.0)
        refuse('both-arms-wrong-FP64',shared_wrong)
        def empty_polluted(b):
            for role in ('parent','candidate'):
                struct.pack_into('<f',b,offset[1][role]+3*m.WIDTH*4,1.0)
            for arm in (0,1):struct.pack_into('<f',b,offset[1]['tail']+(arm*4+3)*m.WIDTH*4,1.0)
        refuse('empty-row-nonzero',empty_polluted)
        def swap_rows(b):
            at=offset[2]['candidate'];size=m.WIDTH*4;a=bytes(b[at:at+size]);b[at:at+size]=b[at+size:at+2*size];b[at+size:at+2*size]=a
        refuse('row-permutation',swap_rows)
        def swap_heads(b):
            at=offset[2]['candidate'];size=256*4;a=bytes(b[at:at+size]);b[at:at+size]=b[at+size:at+2*size];b[at+size:at+2*size]=a
        refuse('head-permutation',swap_heads)
        p.write_bytes(data)
        events=[]
        for s in cases:
            if s['index']==5:
                for width in (4,1):events.append(dict(event='graph',width=width,
                    symbol='_ZN3lie8qwen_hip9attention25WmmaCausalAttentionKernelILj'+str(width)+'ELj16ELb1ELb0ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj',
                    nodes=1,edges=0,grid=[7 if width==1 else 2,2,1],block=[256,1,1],arguments_exact=True))
            events.append(dict(event='numeric',index=s['index'],rows=s['n'],start=s['start'],
                pair_max_abs=0,parent_FP64_max_abs=0,candidate_FP64_max_abs=0,FP64_rows=len(m.oracle_rows(s)),
                passed=True,immutable=True,guards=True,replay=True,last_group=True,refusals=8))
            if s['timed']:
                for j in range(12):events.append(dict(event='timing',index=s['index'],sample=j,
                    width=(1 if j%2 else 4) if j<4 else (4 if (j-4)%4 in (0,3) else 1),
                    warmup=j<4,hip_ms=.01,wall_ms=.02))
        events.append(dict(event='final',complete=True,records=len(cases),cleanup=True,
                           archive_closed=True,loaded_images=True,model_inference=False,model_performance_assessed=False))
        if args.wave_staging:
            for e in events:
                if 'width' not in e:continue
                e['arm']=e.pop('width')
                if e['event']=='graph':
                    stem=args.candidate_stem if e['arm']==1 else 'WmmaCausalAttentionKernel'
                    e['symbol']='_ZN3lie8qwen_hip9attention'+str(len(stem))+stem+'ILj4ELj16ELb1ELb0ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj'
                    e['grid']=[2,2,1]
        log=root/'fixture.log';log.write_text(''.join(json.dumps(e)+'\n'for e in events));assert check_log(log,cases)['passed']
        def bad_log(name,change):
            broken=json.loads(json.dumps(events));change(broken);log.write_text(''.join(json.dumps(e)+'\n'for e in broken))
            try:check_log(log,cases)
            except (AssertionError,StopIteration):rejected.append('log-'+name)
            else:raise AssertionError(name)
        for key in ('passed','immutable','guards','replay','last_group'):
            bad_log(key,lambda b,k=key:b[0].__setitem__(k,False))
        for key in ('complete','cleanup','archive_closed','loaded_images'):
            bad_log(key,lambda b,k=key:b[-1].__setitem__(k,False))
        timing=next(i for i,e in enumerate(events)if e['event']=='timing')
        graph=next(i for i,e in enumerate(events)if e['event']=='graph')
        for key,v in [(arm_field,2),('warmup',False),('hip_ms',0),('wall_ms',float('nan')),('index',999),('sample',2)]:
            bad_log('timing-'+key,lambda b,k=key,value=v:b[timing].__setitem__(k,value))
        bad_log('timing-missing',lambda b:b.pop(timing))
        bad_log('timing-duplicate',lambda b:b.insert(timing,b[timing].copy()))
        bad_log('timing-before-numerics',lambda b:b.insert(0,b.pop(timing)))
        for key,v in [('nodes',0),('edges',1),('symbol','wrong'),('grid',[2,2,2]),('block',[128,1,1]),('arguments_exact',False)]:
            bad_log('graph-'+key,lambda b,k=key,value=v:b[graph].__setitem__(k,value))
        bad_log('graph-missing',lambda b:b.pop(graph))
        bad_log('numeric-missing',lambda b:b.pop(0))
        bad_log('numeric-duplicate',lambda b:b.insert(0,b[0].copy()))
        bad_log('final-missing',lambda b:b.pop())
        bad_log('extra-event',lambda b:b.insert(0,dict(event='unknown')))
        if args.cpu_binary:
            cpu=root/'native-CPU-oracle';cpu.mkdir()
            call=subprocess.run([args.cpu_binary,'--cpu-oracle-self-test',str(cpu)],
                                capture_output=True,text=True,timeout=30)
            assert call.returncode==0,(call.returncode,call.stdout,call.stderr)
            info=json.loads(call.stdout)
            assert info==dict(CPU_oracle_self_test=True,records=5,GPU_used=False,
                              model_inference=False,performance_assessed=False)
            direct=check_archive(cpu/'arrays.bin',toy())
            assert direct['passed'] and direct['complete_array_records']==5
            print(json.dumps(dict(native_Cpp_FP64_oracle_matches_independent_Python=True,
                                  complete_CPU_only_records=5,GPU_used=False)))
        print(json.dumps(dict(passed=True,CPU_only_records=9,negative_controls=len(rejected),
                              rejecting_controls=rejected,GPU_used=False)))


if __name__=='__main__':main()
