# SPDX-License-Identifier: MIT
"""Actual-model Q8 delivery witness; profiled intervals are not throughput."""
from collections import Counter
import copy
import csv
import hashlib
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('q8_hint_shared_phase_reader',
    HERE/'indexer-word-model-trace.py')
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
NATIVE='lie::qwen_hip::vector::mul_mat_vec_q8_k_cu_mode(lie::hip_formats::block_q8_0 const*, lie::hip_formats::block_q8_1 const*, float*)'
HINT=NATIVE.replace('mul_mat_vec_q8_k_cu_mode','mul_mat_vec_q8_k_weight_hint')


def check(rows,candidate):
    # Reuse exact original physical Embed boundaries and the already selected
    # indexer/fallback checks. No projection changes raw names or timestamps.
    result=shared.check(rows,8192,4,False)
    phases={'startup':result['startup'],'prefill':result['prefill'],'decode':result['decode']}
    expected=HINT if candidate else NATIVE
    for phase in ('startup','prefill'):
        assert not any(phases[phase]['counts'].get(n,0) for n in (NATIVE,HINT)),phase
    assert phases['decode']['counts'].get(expected)==192
    assert not phases['decode']['counts'].get(NATIVE if candidate else HINT,0)
    selected=[row for row in rows if row['Kernel_Name']in (NATIVE,HINT)]
    grids=Counter()
    for row in selected:
        assert row['Kernel_Name']==expected
        shape=shared.geometry(row)
        assert shape in ((64,1,1,16384*64,1,1),(64,1,1,13312*64,1,1))
        assert int(row['LDS_Block_Size'])==2560 and int(row['Scratch_Size'])==0
        grids[str(shape[3]//64)]+=1
    assert grids=={'16384':144,'13312':48}
    return dict(passed=True,candidate=candidate,shared_phase_proof=result,
        actual_Q8_kernel_calls=len(selected),calls_by_M=dict(grids),
        hint_absent_from_prefill=True,model_inference=True,performance_assessed=False)


def normalized(proof):
    out=copy.deepcopy(shared.reference(proof['shared_phase_proof']))
    phases=[out['startup'],out['decode'],*out['chunks']]
    for phase in phases:
        if HINT in phase['counts']:
            assert NATIVE not in phase['counts']
            phase['counts'][NATIVE]=phase['counts'].pop(HINT)
        for row in phase['geometry']:
            if row[0]==HINT:row[0]=NATIVE
        phase['geometry'].sort()
    return out


def compare(a,b):
    assert not a['candidate'] and b['candidate']
    assert normalized(a)==normalized(b),'Other model counts/geometry changed'
    ledgers={}
    for phase in ('prefill','decode'):
        values=[]
        for item in (a,b):
            p=item['shared_phase_proof'][phase]
            durations=Counter(p['durations_ns'])
            if HINT in durations:durations[NATIVE]+=durations.pop(HINT)
            values.append(durations)
        delta={name:values[1].get(name,0)-values[0].get(name,0)
               for name in sorted(set(values[0])|set(values[1]))}
        totals={key:b['shared_phase_proof'][phase][key]-a['shared_phase_proof'][phase][key]
                for key in ('kernel_ns','union_ns','span_ns','gap_ns','overlap_ns')}
        assert sum(delta.values())==totals['kernel_ns']
        assert totals['kernel_ns']-totals['overlap_ns']+totals['gap_ns']==totals['span_ns']
        ledgers[phase]=dict(kernel_delta_ns=delta,interval_delta_ns=totals,closure_residual_ns=0)
    return dict(passed=True,actual_hint_kernel_executed=True,
        all_other_model_counts_and_geometry_identical=True,profiled_delta_ledgers=ledgers,
        performance_assessed=False)


def graph_api(path,kernel_rows,candidate):
    with Path(path).open()as f:
        reader=csv.DictReader(f)
        assert {'Function','Start_Timestamp','End_Timestamp'}.issubset(reader.fieldnames or [])
        rows=list(reader)
    assert rows and len(rows)<1000000
    selected=[x for x in rows if x['Function'].startswith(('hipStreamBeginCapture',
        'hipStreamEndCapture','hipGraphInstantiate','hipGraphLaunch'))]
    counts=Counter()
    for row in selected:
        assert 0<=int(row['Start_Timestamp'])<int(row['End_Timestamp'])
        for name in ('hipStreamBeginCapture','hipStreamEndCapture','hipGraphInstantiate','hipGraphLaunch'):
            if row['Function'].startswith(name):counts[name]+=1
    assert all(counts[name]>0 for name in ('hipStreamBeginCapture','hipStreamEndCapture',
        'hipGraphInstantiate','hipGraphLaunch')),'Actual capture/replay API witness missing'
    launches=[x for x in selected if x['Function'].startswith('hipGraphLaunch')]
    first=min(int(x['Start_Timestamp'])for x in launches)
    name=HINT if candidate else NATIVE
    target=[x for x in kernel_rows if x['Kernel_Name']==name]
    assert len(target)==192
    before=sum(int(x['End_Timestamp'])<=first for x in target)
    after=sum(int(x['Start_Timestamp'])>=first for x in target)
    return dict(passed=True,graph_API_counts=dict(counts),first_graph_launch_start_ns=first,
        Q8_calls_before_first_graph_launch=before,Q8_calls_after_first_graph_launch=after,
        actual_eager_Q8_observed=before>0,actual_graph_replay_and_Q8_observed=after>0,
        exact_graph_node_membership_inferred=False,
        api_trace_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
