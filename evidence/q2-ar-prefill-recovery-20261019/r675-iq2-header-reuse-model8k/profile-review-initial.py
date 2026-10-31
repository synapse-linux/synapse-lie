# SPDX-License-Identifier: MIT
"""Exact current IQ2 header-reuse selection, native tails and signed closure."""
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
def trace_check(path,candidate,plan,depth):
    assert type(candidate)is bool and type(depth)is int and depth==8192
    native,new,tail=[plan[k]for k in ('native_iq2_kernel','candidate_iq2_kernel','native_tail_kernel')]
    assert len({native,new,tail})==3
    events=[];seen=set()
    with Path(path).open()as stream:
        for row in csv.DictReader(stream):
            key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
            start,end=int(row['Start_Timestamp']),int(row['End_Timestamp'])
            assert 0<=start<end and row['Kernel_Name'];events.append((start,end,row))
    chunks=[];decode=[];phase=None;decode_embeds=0
    for start,end,row in sorted(events,key=lambda x:(x[0],x[1])):
        if '::EmbedKernel('in row['Kernel_Name']:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            if grid//256==2048:
                assert phase!='decode';chunks.append([]);phase='prefill'
            else:
                assert grid//256==1 and len(chunks)==4;phase='decode';decode_embeds+=1
        if phase=='prefill':chunks[-1].append((start,end,row))
        elif phase=='decode':decode.append((start,end,row))
    assert len(chunks)==4 and decode_embeds==1 and decode
    preparation=[v for v in events if v[2]['Kernel_Name']==plan['pack_kernel']]
    assert len(preparation)==96
    first=min(v[0]for v in chunks[0])
    assert all(v[1]<=first and geometry(v[2])==[256,1,1,409600,1,1]for v in preparation)

    assert not any(row['Kernel_Name']in(native,new,tail)for _,_,row in decode)
    proofs=[];targets=[];normalized=collections.Counter()
    for index,rows in enumerate(chunks):
        early=index<4;selected=candidate and early
        counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
        assert counts[new]==(48 if selected else 0)
        assert counts[native]==(48 if early and not selected else 0)
        assert counts[tail]==48
        assert not any('RoutedIq2Feature'in n and n not in(native,new)for n in counts)
        norm=counts.copy()
        if selected:assert norm.pop(new)==48;norm[native]=48
        if index==0:assert dict(norm)==plan['expected_control_2k_counts']
        normalized.update(norm);geometries=collections.Counter();target_geometry=[];target=[]
        for start,end,row in rows:
            name=row['Kernel_Name'];shape=geometry(row)
            if name in(native,new,tail):
                assert shape[:3]==[256,1,1]and shape[5]==1
                assert shape[3]==(1280 if name in(native,new)else 2560)
                # At least16rows per compact tile; exact all-layer geometry
                # is compared across arms instead of fitting a descriptor cap.
                assert 0<shape[4]<=plan['iq2_max_compact_rows']//16
                target.append((start,end,row));target_geometry.append(shape)
            if name==new:name=native
            geometries[(name,tuple(shape))]+=1
        assert len(target)==96;targets.extend(target)
        proofs.append(dict(frontier=2048*(index+1),header_reuse_selected=selected,
            header_reuse_calls=counts[new],native_wide_calls=counts[native],native_tail_calls=counts[tail],
            target_calls=96,target_geometry=target_geometry,
            normalized_prefill_counts=dict(norm),
            normalized_all_kernel_geometry=[[name,*shape,count]for(name,shape),count in sorted(geometries.items())],
            target_ns=sum(end-start for start,end,_ in target)))
    prefill=[row for chunk in chunks for row in chunk]
    return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,
        actual_prefill_chunks=4,normalized_prefill_counts=dict(normalized),
        prefill_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in prefill)),
        decode_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in decode)),
        prefill_durations_ns=duration_map(prefill),target_durations_ns=duration_map(targets),
        target_ns=sum(end-start for start,end,_ in targets),target_calls=len(targets),
        actual_header_reuse_calls=sum(x['header_reuse_calls']for x in proofs),
        actual_native_tail_calls=sum(x['native_tail_calls']for x in proofs),
        prefill=totals(prefill),decode=totals(decode),
        actual_header_reuse_launch_verified=candidate,native_tail_fallback_verified=True,HC_preparation_calls=len(preparation),performance_assessed=False)
def compare_profiles(control,candidate):
    assert not control['candidate']and candidate['candidate']
    assert control['depth']==candidate['depth']==16384
    assert control['normalized_prefill_counts']==candidate['normalized_prefill_counts']
    assert control['decode_counts']==candidate['decode_counts']
    for old,new in zip(control['chunks'],candidate['chunks'],strict=True):
        assert old['frontier']==new['frontier']
        assert old['target_geometry']==new['target_geometry']
        assert old['normalized_prefill_counts']==new['normalized_prefill_counts']
        assert old['normalized_all_kernel_geometry']==new['normalized_all_kernel_geometry']
    by_arm=[]
    for profile in(control,candidate):
        values=dict(profile['prefill_durations_ns'])
        for name,value in profile['target_durations_ns'].items():
            assert values[name]>=value;values[name]-=value
        values={name:value for name,value in values.items()if value}
        values['IQ2 original paired wide128+native64 tail']=profile['target_ns'];by_arm.append(values)
    delta={name:by_arm[1].get(name,0)-by_arm[0].get(name,0)for name in sorted(set(by_arm[0])|set(by_arm[1]))}
    old,new=control['prefill'],candidate['prefill']
    differences={name:new[name]-old[name]for name in ('kernel_ns','union_ns','span_ns','gap_ns','overlap_ns')}
    assert sum(delta.values())==differences['kernel_ns']
    residual=differences['kernel_ns']-differences['overlap_ns']+differences['gap_ns']-differences['span_ns']
    assert residual==0
    return dict(depth=8192,kernel_delta_ns=delta,interval_deltas_ns=differences,
        closure_residual_ns=residual,complete_operator=True,performance_assessed=False)
