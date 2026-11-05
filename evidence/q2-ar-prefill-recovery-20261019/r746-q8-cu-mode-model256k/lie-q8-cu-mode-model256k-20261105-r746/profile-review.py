# SPDX-License-Identifier: MIT
import collections,csv,hashlib
from pathlib import Path
def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def totals(rows):
    assert rows
    total = sum(end - start for start, end, _ in rows)
    union = 0
    latest = None
    for start, end in sorted((start, end) for start, end, _ in rows):
        if latest is None or start > latest:
            union += end - start
            latest = end
        elif end > latest:
            union += end - latest
            latest = end
    span = max(end for _, end, _ in rows) - min(start for start, _, _ in rows)
    assert 0 < union <= total and span >= union
    return dict(kernel_ns=total, union_ns=union, span_ns=span,
                gap_ns=span - union, overlap_ns=total - union)


def duration_map(rows):
    values=collections.Counter()
    for start,end,row in rows:values[row['Kernel_Name']]+=end-start
    return dict(values)


def geometry(row):
    return[int(row[k])for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z')]


# SPDX-License-Identifier: MIT
"""Actual ordinary-AR CU selection and complete signed phase/geometry closure."""
import collections
import csv
from pathlib import Path

# totals,duration_map and geometry are prepended byte-for-byte by prepare.py.
def trace_check(path,candidate,plan,depth):
    assert type(candidate)is bool and depth==262144 and type(depth)is int
    native,new=plan['native_kernel'],plan['candidate_kernel'];assert native!=new
    events=[];seen=set()
    with Path(path).open()as source:
        for row in csv.DictReader(source):
            key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
            start,end=int(row['Start_Timestamp']),int(row['End_Timestamp'])
            assert 0<=start<end and row['Kernel_Name'];events.append((start,end,row))
    chunks=[];decode=[];phase=None;embeds=0
    for start,end,row in sorted(events,key=lambda x:(x[0],x[1])):
        if '::EmbedKernel('in row['Kernel_Name']:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            if grid//256==2048:
                assert phase!='decode';chunks.append([]);phase='prefill'
            else:
                assert grid//256==1 and len(chunks)==128;phase='decode';embeds+=1
        if phase=='prefill':chunks[-1].append((start,end,row))
        elif phase=='decode':decode.append((start,end,row))
    assert len(chunks)==128 and embeds==1 and decode
    preparation=[v for v in events if v[2]['Kernel_Name']==plan['pack_kernel']]
    assert len(preparation)==96
    assert all(v[1]<=chunks[0][0][0] and geometry(v[2])==[256,1,1,409600,1,1]for v in preparation)
    proofs=[];normalized=collections.Counter()
    for index,rows in enumerate(chunks):
        counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
        assert not counts[native] and not counts[new]
        if index==0:assert dict(counts)==plan['expected_control_2k_counts']
        normalized.update(counts)
        geos=collections.Counter((row['Kernel_Name'],tuple(geometry(row)))for _,_,row in rows)
        proofs.append(dict(frontier=2048*(index+1),normalized_prefill_counts=dict(counts),
            normalized_all_kernel_geometry=[[name,*shape,count]for(name,shape),count in sorted(geos.items())]))
    counts=collections.Counter(row['Kernel_Name']for _,_,row in decode)
    assert counts[new]==(48 if candidate else 0)and counts[native]==(0 if candidate else 48)
    normalized_decode=counts.copy()
    if candidate:assert normalized_decode.pop(new)==48;normalized_decode[native]=48
    targets=[];shapes=collections.Counter();decode_geos=collections.Counter()
    for start,end,row in decode:
        name=row['Kernel_Name'];shape=geometry(row)
        if name in(native,new):
            assert shape in ([64,1,1,16384*64,1,1],[64,1,1,13312*64,1,1])
            shapes[shape[3]//64]+=1;targets.append((start,end,row))
        if name==new:name=native
        decode_geos[(name,tuple(shape))]+=1
    assert dict(shapes)=={16384:36,13312:12} and len(targets)==48
    prefill=[v for chunk in chunks for v in chunk]
    return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,
        actual_prefill_chunks=128,normalized_prefill_counts=dict(normalized),
        prefill_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in prefill)),
        decode_counts=dict(counts),normalized_decode_counts=dict(normalized_decode),
        normalized_all_decode_geometry=[[name,*shape,count]for(name,shape),count in sorted(decode_geos.items())],
        prefill_durations_ns=duration_map(prefill),decode_durations_ns=duration_map(decode),
        target_durations_ns=duration_map(targets),target_ns=sum(end-start for start,end,_ in targets),
        target_calls=48,actual_CU_mode_calls=counts[new],reached_shape_calls=dict(shapes),
        prefill=totals(prefill),decode=totals(decode),actual_CU_mode_launch_verified=candidate,
        HC_preparation_calls=len(preparation),performance_assessed=False)

def compare_profiles(control,candidate):
    assert not control['candidate']and candidate['candidate']and control['depth']==candidate['depth']==262144
    assert control['normalized_prefill_counts']==candidate['normalized_prefill_counts']
    assert control['normalized_decode_counts']==candidate['normalized_decode_counts']
    assert control['normalized_all_decode_geometry']==candidate['normalized_all_decode_geometry']
    for old,new in zip(control['chunks'],candidate['chunks'],strict=True):
        assert old==new
    ledgers={}
    for phase in ('prefill','decode'):
        by_arm=[]
        for profile in (control,candidate):
            values=dict(profile[phase+'_durations_ns'])
            assert profile['target_ns']==sum(profile['target_durations_ns'].values())
            if phase=='decode':
                for name,value in profile['target_durations_ns'].items():
                    assert values[name]>=value;values[name]-=value
                values={name:value for name,value in values.items()if value}
                values['Original Q8 cooperative CU/WGP operator']=profile['target_ns']
            by_arm.append(values)
        delta={name:by_arm[1].get(name,0)-by_arm[0].get(name,0)for name in sorted(set(by_arm[0])|set(by_arm[1]))}
        old,new=control[phase],candidate[phase]
        differences={name:new[name]-old[name]for name in ('kernel_ns','union_ns','span_ns','gap_ns','overlap_ns')}
        assert sum(delta.values())==differences['kernel_ns']
        residual=differences['kernel_ns']-differences['overlap_ns']+differences['gap_ns']-differences['span_ns']
        assert residual==0
        ledgers[phase]=dict(kernel_delta_ns=delta,interval_deltas_ns=differences,closure_residual_ns=residual)
    return dict(depth=262144,phase_ledgers=ledgers,target_phase='ordinary AR',complete_operator=True,performance_assessed=False)
