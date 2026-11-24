# SPDX-License-Identifier: MIT
"""CPU-only log/oracle-scope controls for both actual specialized graph roles."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile

from attention_chunk2048_cases import extended_specs

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('attention_full_reader',HERE/'review-attention-query-group.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
base=m.specs()
cases=extended_specs(base)
assert cases[:23]==base
assert [m.oracle_rows(s) for s in cases[:23]]==[m.oracle_rows(s) for s in base]
assert all(m.oracle_rows(s)==[0,1024,2047] for s in cases[23:])
events=[]
for s in cases:
    if s['index'] in (12,23,26):
        for arm in (4,1):
            stem='WmmaTaggedChunk2048Kernel' if arm==1 and s['n']==2048 else 'WmmaQkTaggedAttentionKernel'
            symbol=('_ZN3lie8qwen_hip9attention'+str(len(stem))+stem+
                    'ILj4ELj16ELb1ELb'+str(int(s['start']>=65536))+
                    'ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj')
            events.append(dict(event='graph',arm=arm,symbol=symbol,nodes=1,edges=0,
                               grid=[(s['n']+3)//4,2,1],block=[256,1,1],arguments_exact=True))
    events.append(dict(event='numeric',index=s['index'],rows=s['n'],start=s['start'],
                       pair_max_abs=0,parent_FP64_max_abs=0,candidate_FP64_max_abs=0,
                       FP64_rows=len(m.oracle_rows(s)),passed=True,immutable=True,
                       guards=True,replay=True,last_group=True,refusals=8))
    if s['timed']:
        for j in range(12):
            arm=(1 if j%2 else 4) if j<4 else (4 if (j-4)%4 in (0,3) else 1)
            events.append(dict(event='timing',index=s['index'],sample=j,arm=arm,
                               warmup=j<4,hip_ms=1.0,wall_ms=1.1))
events.append(dict(event='final',complete=True,records=29,cleanup=True,
                   archive_closed=True,loaded_images=True,model_inference=False,
                   model_performance_assessed=False))
refused=[]
with tempfile.TemporaryDirectory(prefix='lie-attn-chunk-review-') as temporary:
    log=Path(temporary)/'fixture.jsonl'
    def check(rows,**kwargs):
        log.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        return m.check_log(log,cases,wave_staging=True,
                           candidate_stem='WmmaTaggedChunk2048Kernel',
                           complete_chunk=kwargs.get('complete_chunk',True))
    result=check(events)
    assert result['passed'] and result['numeric_records']==29
    assert result['timing_samples']==96 and result['changed_input_graph_replays']==9
    graphs=[i for i,row in enumerate(events) if row['event']=='graph']
    def reject(name,change,**kwargs):
        bad=copy.deepcopy(events)
        change(bad)
        try:check(bad,**kwargs)
        except (AssertionError,ValueError,StopIteration):refused.append(name)
        else:raise AssertionError('Invalid complete-chunk log admitted: '+name)
    reject('wrong-mode',lambda rows:None,complete_chunk=False)
    reject('non-boolean-mode',lambda rows:None,complete_chunk=1)
    for i in graphs:
        for key,value in [('symbol','wrong'),('nodes',2),('edges',1),
                          ('grid',[1,2,1]),('arguments_exact',False)]:
            reject(f'graph-{i}-{key}',lambda rows,i=i,key=key,value=value:rows[i].__setitem__(key,value))
        reject(f'graph-{i}-missing',lambda rows,i=i:rows.pop(i))
    reject('full-chunk-fallback-name',lambda rows:rows[graphs[3]].__setitem__(
        'symbol',rows[graphs[2]]['symbol']))
    reject('fallback-specialized-name',lambda rows:rows[graphs[1]].__setitem__(
        'symbol',rows[graphs[3]]['symbol']))
    for i,row in enumerate(events):
        if row['event']=='numeric' and row['index']>=23:
            reject(f'graph-input-{row["index"]}-FP64',lambda rows,i=i:rows[i].__setitem__('FP64_rows',0))
            reject(f'graph-input-{row["index"]}-bits',lambda rows,i=i:rows[i].__setitem__('pair_max_abs',1e-20))
            reject(f'graph-input-{row["index"]}-replay',lambda rows,i=i:rows[i].__setitem__('replay',False))
    for index in (0,1,23):
        wrong=copy.deepcopy(cases[index]);wrong['bounded_FP64']=True
        if wrong['n']==2048:wrong['graph']=False
        try:m.oracle_rows(wrong)
        except AssertionError:refused.append(f'invalid-bounded-FP64-{index}')
        else:raise AssertionError('Undeclared FP64 bound admitted')
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,old_cases_retained=23,
                     full_chunk_graph_cases_added=6,changed_graph_inputs=9,
                     negative_controls=len(refused),refused=refused)))
