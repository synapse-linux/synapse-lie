# SPDX-License-Identifier: MIT
"""Exact HC caller/phase/geometry trace oracle; traced times are diagnostic."""
import collections,csv,hashlib
from pathlib import Path

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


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
    result = collections.Counter()
    for start, end, row in rows:
        result[row['Kernel_Name']] += end - start
    return dict(result)


def geometry(row):
    return [int(row[key]) for key in ('Workgroup_Size_X', 'Workgroup_Size_Y',
            'Workgroup_Size_Z', 'Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z')]


def trace_check(path,candidate,plan,depth):
    assert type(candidate)is bool and type(depth)is int and depth in [8192,16384,262144]
    native,private=plan['native_hc_kernel'],plan['candidate_hc_kernel'];assert native!=private
    events=[];seen=set()
    with Path(path).open()as stream:
        for row in csv.DictReader(stream):
            key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
            start,end=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=start<end and row['Kernel_Name']
            events.append((start,end,row))
    chunks=[];decode=[];phase=None;embeds=0
    for start,end,row in sorted(events,key=lambda x:(x[0],x[1])):
        if '::EmbedKernel('in row['Kernel_Name']:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            if grid//256==2048:
                assert phase!='decode';chunks.append([]);phase='prefill'
            else:
                assert grid//256==1 and len(chunks)==depth//2048;phase='decode';embeds+=1
        if phase=='prefill':chunks[-1].append((start,end,row))
        elif phase=='decode':decode.append((start,end,row))
    assert len(chunks)==depth//2048 and embeds==1 and decode
    assert not any(row['Kernel_Name']in(native,private)for _,_,row in decode),'Prefill HC matrix entered ordinary decode'
    proofs=[];target=[];normalized=collections.Counter()
    for index,rows in enumerate(chunks):
        counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
        selected=private if candidate else native;other=native if candidate else private
        assert counts[selected]==96 and counts[other]==0,'Wrong/missing HC kernel selection'
        assert not any(('HcDownSiluHalfKernel'in n or 'HcDownFixedSurfaceKernel'in n)and n not in(native,private)for n in counts),'Unexpected HC matrix variant'
        selected_geometry=[];geometry_counts=collections.Counter()
        for start,end,row in rows:
            name=row['Kernel_Name'];shape=geometry(row)
            if name==selected:
                assert shape==[256,1,1,1280,64,1]
                selected_geometry.append(shape);name=native;target.append((start,end,row))
            geometry_counts[(name,tuple(shape))]+=1
        norm=counts.copy()
        if candidate:
            assert norm.pop(private)==96;norm[native]=96
        normalized.update(norm)
        proofs.append(dict(frontier=2048*(index+1),fixed_surface_selected=candidate,
          native_hc_calls=counts[native],fixed_hc_calls=counts[private],target_calls=96,
          normalized_prefill_counts=dict(norm),target_geometry=selected_geometry,
          normalized_all_kernel_geometry=[[name,*shape,count]for(name,shape),count in sorted(geometry_counts.items())],
          target_ns=sum(end-start for start,end,row in rows if row['Kernel_Name']==selected)))
    prefill=[row for chunk in chunks for row in chunk]
    return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,actual_prefill_chunks=len(chunks),
      normalized_prefill_counts=dict(normalized),prefill_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in prefill)),
      decode_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in decode)),prefill_durations_ns=duration_map(prefill),
      target_durations_ns=duration_map(target),target_ns=sum(end-start for start,end,_ in target),target_calls=len(target),
      prefill=totals(prefill),decode=totals(decode),actual_fixed_surface_launch_verified=candidate,performance_assessed=False)


def compare_profiles(control, candidate):
    assert not control['candidate'] and candidate['candidate']
    assert control['depth'] == candidate['depth'] and control['depth'] >= 8192
    assert control['normalized_prefill_counts'] == candidate['normalized_prefill_counts']
    assert control['decode_counts'] == candidate['decode_counts']
    for old, new in zip(control['chunks'], candidate['chunks'], strict=True):
        assert old['frontier'] == new['frontier']
        assert old['normalized_prefill_counts'] == new['normalized_prefill_counts']
        assert old['target_geometry'] == new['target_geometry']
        assert old['normalized_all_kernel_geometry'] == new['normalized_all_kernel_geometry'], 'Unrelated kernel launch geometry changed'
    by_arm = []
    for profile in (control, candidate):
        values = dict(profile['prefill_durations_ns'])
        for name, value in profile['target_durations_ns'].items():
            assert values[name] >= value
            values[name] -= value
        values = {name: value for name, value in values.items() if value}
        values['HC complete down/SiLU/F32+half'] = profile['target_ns']
        by_arm.append(values)
    delta = {name: by_arm[1].get(name, 0) - by_arm[0].get(name, 0)
             for name in sorted(set(by_arm[0]) | set(by_arm[1]))}
    old, new = control['prefill'], candidate['prefill']
    differences = {name: new[name] - old[name] for name in
                   ('kernel_ns', 'union_ns', 'span_ns', 'gap_ns', 'overlap_ns')}
    assert sum(delta.values()) == differences['kernel_ns']
    residual = (differences['kernel_ns'] - differences['overlap_ns']
                + differences['gap_ns'] - differences['span_ns'])
    assert residual == 0
    return dict(depth=control['depth'], kernel_delta_ns=delta,
                interval_deltas_ns=differences, closure_residual_ns=residual,
                complete_operator=True, performance_assessed=False)
