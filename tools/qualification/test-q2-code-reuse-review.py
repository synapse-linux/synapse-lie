# SPDX-License-Identifier: MIT
"""CPU checker controls only; fabricated logs/images never qualify GPU execution."""
import copy, hashlib, importlib.util, json, math, struct, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('q2_code_reuse_reader',HERE/'review-q2-code-reuse.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
refused=[]
def reject(name,call):
    try:call()
    except (AssertionError,ValueError,KeyError,OverflowError,TypeError,OSError):refused.append(name)
    else:raise AssertionError('Invalid evidence accepted: '+name)

def fixture():
    events=[]
    for i,slots in enumerate(r.SLOTS):
        events.append(dict(case=i,slots=slots,experts=r.EXPERTS[i],tiles=r.TILES[i],
          graph=17<=i<=19,values=(slots+13)*r.M+2*r.G+1,exact_bits=True,guards=True,
          required_stores=True,fp64_samples=32,fp64_relative_rms=0.,fp64_relative_peak=0.))
    contract={'images':{role:dict(symbol=role,display_name=role+' display')for role in ['parent','candidate']}}
    for arm,role in enumerate(['parent','candidate']):
        events.append(dict(kernel_binding=True,arm=arm,name=role,grid=[20,657,1],threads=256))
        a=[0x1000,0x2000,0x3000,0x4000,0x5000,0x5000,0,0x6000+arm*0x1000,0,r.M,r.K,0x8000]
        events.append(dict(argument_binding=True,arm=arm,actual=a,expected=a.copy()))
    events.extend([
      dict(descriptors=True,pattern=11,first_case=30,counts=[1,17,33],bounds=[0,1,18,51],tiles=[0,1,2]),
      dict(descriptors=True,pattern=12,first_case=31,counts=[47,49],bounds=[0,47,96],tiles=[0,1,65537]),
      dict(descriptors=True,pattern=13,first_case=32,counts=[15,31],bounds=[0,15,46],tiles=[0,1])])
    for p,first in [(7,8),(8,20)]:
        for i in range(8):events.append(dict(timing=True,pattern=p,sample=i,warmup=i<2,
          order='BA'if i&1 else'AB',repeats=8,case=first+i,route='eager_stream_sync_wall_conditioned2',
          conditioning_calls=2,native_ms=1.,candidate_ms=1.1))
    events.append(dict(complete=True,cases=33,graph_replays=3,refusals=112,closed=True,
                       archive_closed=True,performance_assessed=True))
    return events,contract

events,contract=fixture();a=r.log_check(events,contract)
assert a['timing']['7']['latency_delta_percent']>0
assert 'actual_GPU_launch_proven'not in a and 'passed'not in a
for field,value in [('case',True),('slots',2),('experts',1),('tiles',2),('graph',1),
                    ('values',0),('exact_bits',False),('guards',False),('required_stores',False),
                    ('fp64_samples',0),('fp64_relative_rms',math.nan),('fp64_relative_peak',.1)]:
    d=copy.deepcopy(events);d[0][field]=value;reject('case_'+field,lambda:r.log_check(d,contract))
for field,value in [('warmup',False),('pattern',8),('sample',1),('order','BA'),('repeats',0),
                    ('case',0),('route','profiled'),('conditioning_calls',0),('native_ms',0),
                    ('candidate_ms',math.inf),('timing',1)]:
    d=copy.deepcopy(events);next(x for x in d if x.get('timing'))[field]=value
    reject('timing_'+field,lambda:r.log_check(d,contract))
for arm in (0,1):
    for index in range(12):
        d=copy.deepcopy(events);x=next(x for x in d if x.get('argument_binding')and x['arm']==arm)
        x['actual'][index]+=1
        reject(f'argument_{arm}_{index}',lambda:r.log_check(d,contract))
for field,value in [('name','unselected'),('grid',[40,657,1]),('threads',128),('arm',False)]:
    d=copy.deepcopy(events);next(x for x in d if x.get('kernel_binding'))[field]=value
    reject('graph_'+field,lambda:r.log_check(d,contract))
for field,value in [('refusals',0),('closed',False),('archive_closed',False),('complete',False)]:
    d=copy.deepcopy(events);d[-1][field]=value;reject('terminal_'+field,lambda:r.log_check(d,contract))
reject('missing_event',lambda:r.log_check(events[:-1],contract))
d=copy.deepcopy(events);next(x for x in d if x.get('descriptors'))['tiles']=[2,1,0]
reject('tail_descriptor',lambda:r.log_check(d,contract))

old=r.oracle.M;r.oracle.M=8
try:
    good=b'\x7f'*32+struct.pack('<8e',*([1.]*8))+b'\x7f'*32
    r.oracle.chunk_check(good,good,0,1,40,16)
    reject('full_mismatch',lambda:r.oracle.chunk_check(good,good[:-1]+b'0',0,1,40,16))
    reject('short_array',lambda:r.oracle.chunk_check(good[:-2],good[:-2],0,1,40,16))
    for name,value in [('poison',0x7f7f),('NaN',0x7e00),('Inf',0x7c00)]:
        bad=bytearray(good);struct.pack_into('<H',bad,32,value)
        reject(name,lambda:r.oracle.chunk_check(bad,bad,0,1,40,16))
    bad=bytearray(good);bad[0]=0
    reject('guard_write',lambda:r.oracle.chunk_check(bad,bad,0,1,40,16))
    reject('zero_input_nonzero',lambda:r.oracle.chunk_check(good,good,0,1,40,16,zero=True))
finally:r.oracle.M=old
w=dict(weights=[0]*252,input_bits=[0x3c00]*640,inverse=1.,output_bits=0)
r.oracle.witness_check(w)
reject('wrong_FP64',lambda:r.oracle.witness_check(dict(w,output_bits=0x3c00)))
reject('nonfinite_FP64',lambda:r.oracle.witness_check(dict(w,input_bits=[0x7c00]*640)))
reject('short_weights',lambda:r.oracle.witness_check(dict(w,weights=[0]*251)))
# Nonzero asymmetric fixture, independently priced as dyadic arithmetic.
weights=bytearray(252)
for block in range(3):
    weights[block*84:block*84+16]=bytes([0x21])*16
    weights[block*84+16:block*84+80]=bytes([0xe4])*64
    struct.pack_into('<2e',weights,block*84+80,1/16,1/32)
inputs=[-.5 if i%5==0 else 1. for i in range(640)]
expected=sum((((i%128)//32)-1)/16*inputs[i]for i in range(640))*(-.5)
nonzero=dict(weights=list(weights),input_bits=[struct.unpack('<H',struct.pack('<e',x))[0]for x in inputs],
             inverse=-.5,output_bits=struct.unpack('<H',struct.pack('<e',expected))[0])
actual,reference=r.oracle.witness_check(nonzero)
assert abs(reference-expected)<1e-12 and actual!=0
reject('wrong_nonzero_codes',lambda:r.oracle.witness_check(dict(nonzero,weights=[0]*252)))
reject('wrong_nonzero_output',lambda:r.oracle.witness_check(dict(nonzero,output_bits=0)))

with tempfile.TemporaryDirectory(prefix='lie-q2-code-reader-')as directory:
    root=Path(directory);saved=r.IMAGE_HASHES;fake={};pins={};targets=[]
    try:
        for i,role in enumerate(['parent','candidate']):
            body=b'\x7fELF'+bytes([i])*124;fake[role]=hashlib.sha256(body).hexdigest()
            pins[role]=dict(sha256=fake[role],bytes=len(body))
            for prefix in ['expected-','loaded-']:
                suffix='-storage.hsaco'if prefix=='loaded-'else'.hsaco'
                (root/(prefix+role+suffix)).write_bytes(body)
            targets.append(dict(name=role,expected_prefix_bytes=len(body),loaded_storage_bytes=len(body)))
        r.IMAGE_HASHES=fake
        (root/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=2,targets=targets)))
        r.loaded_check(root,dict(images=pins))
        for role in ['parent','candidate']:
            path=root/('loaded-'+role+'-storage.hsaco');original=path.read_bytes()
            for label,body in [('suffix',original+b'0'),('truncated',original[:-1]),('wrong',b'0'+original[1:])]:
                path.write_bytes(body);reject(role+'_'+label,lambda:r.loaded_check(root,dict(images=pins)))
            path.write_bytes(original)
        reject('missing_real_arrays',lambda:r.archive_check(root))
    finally:r.IMAGE_HASHES=saved
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=len(refused),
 independent_full_output_helper=True,synthetic_log_gate_not_GPU_evidence=True,
 numerical_GPU_qualification=False,refusals=refused)))
