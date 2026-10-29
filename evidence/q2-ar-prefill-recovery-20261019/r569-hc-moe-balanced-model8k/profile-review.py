# SPDX-License-Identifier: MIT
"""Exact HC MoE caller/phase/geometry trace oracle; traced times are diagnostic."""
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
    assert type(candidate)is bool and depth==8192
    native,private=plan['native_hc_moe_kernel'],plan['candidate_hc_moe_kernel'];assert native!=private
    events=[];seen=set()
    with Path(path).open()as stream:
        for row in csv.DictReader(stream):
            key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
            start,end=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=start<end and row['Kernel_Name']
            events.append((start,end,row))
    chunks=[];phase=None;current=[]
    for start,end,row in sorted(events,key=lambda x:(x[0],x[1])):
        if '::EmbedKernel('in row['Kernel_Name']:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            if grid//256==2048:
                if chunks:
                    assert phase=='decode'and chunks[-1]['decode_embeds']==128
                    assert max(e for _,e,_ in current)<=start,'Cross-frontier phase overlap'
                chunks.append(dict(prefill=[],decode=[],decode_embeds=0));phase='prefill';current=chunks[-1]['prefill']
            else:
                assert grid//256==1 and chunks
                if phase=='prefill':
                    assert max(e for _,e,_ in current)<=start,'PP overlaps first decode'
                    phase='decode';current=chunks[-1]['decode']
                chunks[-1]['decode_embeds']+=1
        if phase:current.append((start,end,row))
    assert len(chunks)==4 and all(x['decode_embeds']==128 for x in chunks)
    proofs=[];target=[];normalized=collections.Counter()
    def geometry_counts(rows,selected=None):
        counts=collections.Counter()
        for _,_,row in rows:
            name=row['Kernel_Name'];shape=geometry(row)
            if name==selected:name=native
            counts[(name,tuple(shape))]+=1
        return [[name,*shape,count]for(name,shape),count in sorted(counts.items())]
    for index,chunk in enumerate(chunks):
        rows=chunk['prefill'];counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
        selected=private if candidate else native;other=native if candidate else private
        assert counts[selected]==46 and counts[other]==0,'Wrong HC suffix producer'
        assert not any('HcMoeHalf'in n and n not in(native,private)for n in counts),'Unexpected HC producer'
        selected_rows=[x for x in rows if x[2]['Kernel_Name']==selected]
        shapes=[geometry(row)for _,_,row in selected_rows];assert shapes==[[256,1,1,524288,1,1]]*46
        decode=chunk['decode'];decode_counts=collections.Counter(row['Kernel_Name']for _,_,row in decode)
        assert not any(n in(native,private)for n in decode_counts),'Prefill HC entered AR'
        norm=counts.copy()
        if candidate:assert norm.pop(private)==46;norm[native]=46
        normalized.update(norm);target.extend(selected_rows)
        proofs.append(dict(frontier=2048*(index+1),balanced_selected=candidate,
            native_hc_moe_calls=counts[native],balanced_calls=counts[private],target_calls=46,
            normalized_prefill_counts=dict(norm),target_geometry=shapes,
            normalized_all_kernel_geometry=geometry_counts(rows,selected),decode_kernel_geometry=geometry_counts(decode),
            decode_counts=dict(decode_counts),decode_embeds=chunk['decode_embeds'],
            target_ns=sum(e-s for s,e,_ in selected_rows),prefill=totals(rows),decode=totals(decode),
            prefill_durations_ns=duration_map(rows),decode_durations_ns=duration_map(decode),target_durations_ns=duration_map(selected_rows)))
    prefill=[x for c in chunks for x in c['prefill']];decode=[x for c in chunks for x in c['decode']]
    # Sum disjoint frontier-local scopes. A first-to-last PP span would include
    # unrelated TG128 and checkpoint time between frontiers.
    aggregate=lambda phase:{k:sum(x[phase][k]for x in proofs)for k in proofs[0][phase]}
    return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,
        actual_prefill_chunks=4,actual_decode_embeds=512,normalized_prefill_counts=dict(normalized),
        prefill_counts=dict(collections.Counter(x['Kernel_Name']for _,_,x in prefill)),
        decode_counts=dict(collections.Counter(x['Kernel_Name']for _,_,x in decode)),
        prefill_durations_ns=duration_map(prefill),target_durations_ns=duration_map(target),
        target_ns=sum(e-s for s,e,_ in target),target_calls=len(target),prefill=aggregate('prefill'),decode=aggregate('decode'),
        actual_balanced_launch_verified=candidate,performance_assessed=False,
        span_policy='Sum frontier-local PP/TG spans; no interleaved TG/checkpoint time charged to PP')

def walk_phase_ledgers(control,candidate):
    result=[]
    for old,new in zip(control['chunks'],candidate['chunks'],strict=True):
        assert old['frontier']==new['frontier']and old['decode_embeds']==new['decode_embeds']==128
        assert old['decode_counts']==new['decode_counts']and old['decode_kernel_geometry']==new['decode_kernel_geometry']
        for phase in ['prefill','decode']:
            by=[]
            for row in [old,new]:
                values=dict(row[phase+'_durations_ns'])
                if phase=='prefill':
                    for name,value in row['target_durations_ns'].items():
                        assert values[name]>=value;values[name]-=value
                    values={n:v for n,v in values.items()if v}
                    values['HC MoE normalized publication plus next injection']=row['target_ns']
                by.append(values)
            delta={n:by[1].get(n,0)-by[0].get(n,0)for n in sorted(set(by[0])|set(by[1]))}
            metrics={k:new[phase][k]-old[phase][k]for k in old[phase]}
            assert sum(delta.values())==metrics['kernel_ns']
            residual=metrics['kernel_ns']-metrics['overlap_ns']+metrics['gap_ns']-metrics['span_ns'];assert residual==0
            result.append(dict(context=old['frontier'],phase=phase,kernel_delta_ns=delta,interval_deltas_ns=metrics,closure_residual_ns=residual,performance_assessed=False))
    return result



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
        values['HC MoE normalized publication plus next injection'] = profile['target_ns']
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


_compare_prefill=compare_profiles
def compare_profiles(control,candidate):
    result=_compare_prefill(control,candidate)
    result['frontier_phase_ledgers']=walk_phase_ledgers(control,candidate)
    result['actual_corpus_walk']=True
    return result
