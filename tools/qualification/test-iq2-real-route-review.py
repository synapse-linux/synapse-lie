# SPDX-License-Identifier: MIT
"""CPU-only metadata/profile faults; never fabricated GPU numerical evidence."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mixed_review',HERE/'review-iq2-real-route.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
root=HERE.parents[1]
data=json.loads((root/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json').read_text())
routes=data['routes'];symbols=dict(parent='_Zparent',candidate='_Zcandidate',carry='_Zwide')
digest='a'*64
logs=[]
for i,real in enumerate(routes):
    state=real['state'];logs.append(dict(route=True,ordinal=i+1,wide_tiles=state['pair_tiles'],
        tail_tiles=state['tail_tiles'],down_tiles=state['down_tiles'],map_tiles=real['map_tiles'],
        padded_rows=sum((c+15)//16*16 for c in real['counts']),gather_mode=0))
logs.append(dict(workload='real48counts-synthetic-operands',data_sha256=digest,gather_mode=0,
    distinct_weight_banks=48,wide_before_tail=True,model_inference=False))
for i in range(48):logs.append(dict(case=i,ordinal=i+1,kind='numeric',slots=20480,offset=16,
    values=(20480+13)*640+34,fp64_samples=32,fp64_relative_rms=0.,fp64_relative_peak=0.,
    exact_bits=True,guards=True,required_stores=True))
logs.append(dict(binding='iq2-real-mixed-graph-v1',nodes=192,wide=symbols['carry'],
    native_tail=symbols['parent'],candidate_tail=symbols['candidate'],candidate_threads=128,
    all_pointers_scalars_and_dependencies_checked=True))
for i,ordinal in enumerate([1,24,48]):
    row=copy.deepcopy(logs[49]);row.update(case=48+i,ordinal=ordinal,kind='changed_graph');logs.append(row)
for sample in range(8):
    for ordinal in range(1,49):logs.append(dict(case=51+sample*48+ordinal-1,
        ordinal=ordinal,kind='timed_reference',reference=ordinal-1,exact_bits=True))
    logs.append(dict(timing=True,sample=sample,warmup=sample<2,order='BA'if sample&1 else'AB',
        native_ms=200.,candidate_ms=210.,repeats=3,conditioning_passes=2,
        route='eager48wide-before-tail-distinct-banks',reference_first_case=51+sample*48,
        verified_ordinals=48))
logs.append(dict(complete=True,cases=435,graph_replays=3,timings=8,closed=True,
    archive_closed=True,profiled=False,borrowed_synthetic_bytes_verified=True,model_inference=False))
assert len(review.metadata(logs,routes,digest,symbols))==435
assert abs(review.timings(logs)['latency_delta_percent']-5)<1e-10
bad=[]
for index,key,value in [(0,'ordinal',True),(0,'tail_tiles',1),(0,'padded_rows',0),
    (0,'gather_mode',1),(48,'data_sha256','b'*64),(48,'distinct_weight_banks',1),
    (49,'slots',20479),(49,'guards',False),(49,'fp64_samples',31),
    (49,'fp64_relative_rms',float('nan')),(97,'nodes',191),(97,'candidate_threads',256),
    (97,'all_pointers_scalars_and_dependencies_checked',False),(98,'ordinal',2),
    (101,'reference',1),(-1,'borrowed_synthetic_bytes_verified',False),(-1,'closed',False)]:
    rows=copy.deepcopy(logs);rows[index][key]=value;bad.append((f'{index}:{key}',rows))
bad.append(('missing-event',logs[:-2]+logs[-1:]))
for label,rows in bad:
    try:review.metadata(rows,routes,digest,symbols)
    except (ValueError,KeyError):pass
    else:raise AssertionError('Wrong metadata accepted: '+label)
timing_bad=0
for field,value in [('sample',True),('native_ms',0.),('candidate_ms',float('inf')),
    ('warmup',False),('order','BA'),('repeats',64),('conditioning_passes',0),
    ('route','isolated-tail'),('reference_first_case',0),('verified_ordinals',47)]:
    rows=copy.deepcopy(logs);next(row for row in rows if row.get('timing'))[field]=value
    try:review.timings(rows)
    except ValueError:timing_bad+=1
    else:raise AssertionError('Wrong timing accepted: '+field)
fields=['Kernel_Name','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z',
    'Grid_Size_X','Grid_Size_Y','Grid_Size_Z','Start_Timestamp','End_Timestamp']
trace=[];timestamp=100
for i in range(192):
    arm=i//96;ordinal=(i%96)//2;wide=i%2==0;role='carry'if wide else'candidate'if arm else'parent'
    threads=256 if wide or not arm else 128
    values=[symbols[role],threads,1,1,threads*10,
        routes[ordinal]['state']['pair_tiles'if wide else'tail_tiles'],1,timestamp,timestamp+10+arm]
    trace.append(dict(zip(fields,values)));timestamp+=20
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'trace.csv'
    def write(rows):
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    write(trace);assert review.profile(path,routes,symbols)['delta_ns']['total']==96
    for index,key,value in [(0,'Kernel_Name','unknown'),(1,'Grid_Size_Y',1),
        (97,'Workgroup_Size_X',256),(0,'End_Timestamp',99),(1,'Start_Timestamp',100)]:
        rows=copy.deepcopy(trace);rows[index][key]=value;write(rows)
        try:review.profile(path,routes,symbols)
        except ValueError:pass
        else:raise AssertionError('Wrong trace accepted: '+key)
print(json.dumps(dict(passed=True,CPU_only=True,explicitly_synthetic_metadata=True,
    full_GPU_arrays_not_fabricated=True,metadata_rejections=len(bad),timing_rejections=timing_bad,
    profile_rejections=5)))
