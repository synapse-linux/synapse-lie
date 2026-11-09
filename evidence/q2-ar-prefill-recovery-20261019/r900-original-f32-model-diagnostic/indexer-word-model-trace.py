# SPDX-License-Identifier: MIT
"""Actual-model mark/scorer dispatch oracle; profiling is not throughput.

The source-bound model envelope is PP2048,512-row subcalls,12attention layers.
Do not infer GPU execution from the host catalog or mere module presence.
"""
from collections import Counter
import csv
import hashlib
from pathlib import Path

EMBED='lie::qwen_hip::token_ops::EmbedKernel('
SCORER='(anonymous namespace)::IndexerQueryFloatCarry4Score(float const*, __half const*, float*, unsigned int, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int)'
NATIVE_SCORE='lie::qwen_hip::attention::SelectScoreKernel(float const*, __half const*, float*, unsigned int, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int)'
NATIVE='lie::qwen_hip::attention::SelectMarkKernel(unsigned int*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int)'
WORD='lie::qwen_hip::indexer_word::IndexerWordMarkKernel(unsigned int*, float const*, unsigned int const*, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int)'
FIELDS=('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z',
        'Grid_Size_X','Grid_Size_Y','Grid_Size_Z')


def geometry(row):
    shape=tuple(int(row[k])for k in FIELDS)
    if any(v<=0 for v in shape):raise ValueError('Nonpositive GPU geometry')
    return shape


def load(path):
    rows=[]
    with Path(path).open()as stream:
        reader=csv.DictReader(stream)
        if not reader.fieldnames or not set(FIELDS+('Agent_Id','Dispatch_Id','Kernel_Name',
                'Start_Timestamp','End_Timestamp')).issubset(reader.fieldnames):
            raise ValueError('Actual rocprof kernel trace columns missing')
        for row in reader:
            rows.append(row)
            if len(rows)>500000:raise ValueError('GPU trace exceeds frozen row bound')
    return rows


def intervals(rows):
    if not rows:raise ValueError('Empty GPU phase')
    total=sum(b-a for a,b,_ in rows);union=0;last=None
    for a,b in sorted((a,b)for a,b,_ in rows):
        if last is None or a>last:union+=b-a;last=b
        elif b>last:union+=b-last;last=b
    span=max(b for _,b,_ in rows)-min(a for a,_,_ in rows)
    if not 0<union<=total or span<union:raise ValueError('GPU interval arithmetic invalid')
    return dict(kernel_ns=total,union_ns=union,span_ns=span,gap_ns=span-union,
                overlap_ns=total-union)


def census(events,normalize=False):
    counts=Counter();times=Counter();shapes=Counter()
    for a,b,row in events:
        name=row['Kernel_Name']
        if normalize and name==WORD:name=NATIVE
        counts[name]+=1;times[name]+=b-a;shapes[(name,geometry(row))]+=1
    return dict(counts=dict(counts),durations_ns=dict(times),
        geometry=[[name,*shape,n]for(name,shape),n in sorted(shapes.items())])


def check(rows,depth,tg,candidate):
    if type(depth)is not int or depth not in(8192,262144)or type(tg)is not int or tg!=(4 if depth==8192 else 1)or type(candidate)is not bool:
        raise ValueError('Unqualified model diagnostic geometry')
    if not rows:raise ValueError('Empty trace is not model launch evidence')
    events=[];seen=set()
    for row in rows:
        key=(row['Agent_Id'],row['Dispatch_Id'])
        if not all(key)or key in seen:raise ValueError('Duplicate/empty actual dispatch identity')
        seen.add(key);a,b=int(row['Start_Timestamp']),int(row['End_Timestamp'])
        if not 0<=a<b or not row['Kernel_Name']:raise ValueError('Invalid GPU timestamp/name')
        geometry(row);events.append((a,b,row))
    events.sort(key=lambda x:(x[0],x[1]));chunks=[];decode=[];startup=[];phase='startup';steps=0
    for event in events:
        row=event[2]
        if row['Kernel_Name'].startswith(EMBED):
            shape=geometry(row)
            if shape!=(256,1,1,524288,1,1)and shape!=(256,1,1,256,1,1):
                raise ValueError('Noncanonical physical model Embed geometry')
            if shape[3]==524288:
                if phase=='decode':raise ValueError('Prefill resumed inside decode')
                chunks.append([]);phase='prefill'
            else:
                if len(chunks)!=depth//2048:raise ValueError('Wrong actual physical prefix extent')
                phase='decode';steps+=1
        if phase=='prefill':chunks[-1].append(event)
        elif phase=='decode':decode.append(event)
        else:startup.append(event)
    if len(chunks)!=depth//2048 or steps!=tg or not decode:
        raise ValueError('Missing/extra original model prefix/decode work')
    proof=[];targets=[];word_calls=0
    for index,chunk in enumerate(chunks):
        marks=[x for x in chunk if x[2]['Kernel_Name']in(NATIVE,WORD)]
        scores=[x for x in chunk if x[2]['Kernel_Name']in(NATIVE_SCORE,SCORER)]
        active=index>0
        if len(marks)!=(48 if active else 0)or len(scores)!=(48 if active else 0):
            raise ValueError('Missing/extra 12layer four-subcall indexer work')
        eligible=candidate and depth==262144 and index==127
        expected_score=SCORER if index>=3 else NATIVE_SCORE
        expected_score_shape=(256,1,1,32768 if index>=3 else 131072,257,1)
        for s in scores:
            if s[2]['Kernel_Name']!=expected_score or geometry(s[2])!=expected_score_shape:
                raise ValueError('Selected four-query scorer or exact grid changed')
        for j,m in enumerate(marks):
            desired=WORD if eligible and j%4==3 else NATIVE
            if m[2]['Kernel_Name']!=desired or geometry(m[2])!=(256,1,1,131072,1,1):
                raise ValueError('Word mark escaped the final512 query subcall')
            s=scores[j]
            if not s[1]<=m[0]or j+1<len(scores)and not m[1]<=scores[j+1][0]:
                raise ValueError('Actual scorer/mark dependency ordering changed')
            if j%4==3:targets.append(m)
        words=sum(m[2]['Kernel_Name']==WORD for m in marks);word_calls+=words
        proof.append(dict(frontier=(index+1)*2048,score_calls=len(scores),mark_calls=len(marks),
            word_calls=words,expected_last_subcall_only=eligible,
            normalized=census(chunk,True)))
    if word_calls!=(12 if candidate and depth==262144 else 0):
        raise ValueError('No actual model word launch at the admitted point')
    if any(x[2]['Kernel_Name']in(WORD,SCORER)for x in decode):
        raise ValueError('Word/four-query prefill path escaped into AR/capture/replay')
    native_decode=[x for x in decode if x[2]['Kernel_Name']==NATIVE]
    if len(native_decode)!=12*tg or any(geometry(x[2])!=(256,1,1,256,1,1)for x in native_decode):
        raise ValueError('Actual native decode/capture/replay mark fallback missing')
    if any(x[2]['Kernel_Name']in(SCORER,NATIVE_SCORE,NATIVE,WORD)for x in startup):
        raise ValueError('Indexer work executed outside physical model phases')
    prefill=[x for c in chunks for x in c]
    return dict(passed=True,depth=depth,tg=tg,candidate=candidate,
        rows=len(rows),actual_prefill_chunks=len(chunks),actual_decode_forwards=steps,
        word_calls=word_calls,word_calls_permitted_only_at_frontier=262144,
        shared_four_query_score_calls=sum(x[2]['Kernel_Name']==SCORER for x in prefill),
        native_mark_calls=sum(x[2]['Kernel_Name']==NATIVE for x in prefill),
        native_decode_mark_calls=len(native_decode),chunks=proof,
        prefill=dict(**census(prefill),**intervals(prefill)),
        decode=dict(**census(decode),**intervals(decode)),startup=census(startup),
        last_subcall_mark_calls=len(targets),last_subcall_marks=census(targets)if targets else {},
        actual_word_launch_verified=candidate and depth==262144,
        short_context_native_fallback_verified=depth==8192,
        actual_decode_capture_replay_fallback_verified=depth==8192,
        performance_assessed=False,quality_assessed=False)


def compare(a,b):
    if a['candidate']or not b['candidate']or(a['depth'],a['tg'])!=(b['depth'],b['tg']):
        raise ValueError('Model profile pair is not matched')
    for old,new in zip(a['chunks'],b['chunks'],strict=True):
        for key in ('frontier','score_calls','mark_calls'):
            if old[key]!=new[key]:raise ValueError('Actual model work/extent changed')
        for key in ('counts','geometry'):
            if old['normalized'][key]!=new['normalized'][key]:
                raise ValueError('Unrelated prefill dispatch/geometry changed')
    for phase in ('decode','startup'):
        for key in ('counts','geometry'):
            if a[phase][key]!=b[phase][key]:
                raise ValueError('Unrelated startup/AR work or geometry changed')
    # Normalize only the known mark family. Close every other kernel's delta,
    # rather than attributing profiled end-to-end drift to twelve changed calls.
    ledgers={}
    for phase in ('prefill','decode'):
        values=[]
        for item in(a,b):
            v=Counter(item[phase]['durations_ns'])
            if phase=='prefill'and WORD in v:v[NATIVE]+=v.pop(WORD)
            values.append(v)
        delta={k:values[1].get(k,0)-values[0].get(k,0)for k in sorted(set(values[0])|set(values[1]))}
        differences={k:b[phase][k]-a[phase][k]for k in('kernel_ns','union_ns','span_ns','gap_ns','overlap_ns')}
        if sum(delta.values())!=differences['kernel_ns']or differences['kernel_ns']-differences['overlap_ns']+differences['gap_ns']!=differences['span_ns']:
            raise ValueError('Profiled interval delta does not close')
        ledgers[phase]=dict(kernel_delta_ns=delta,interval_delta_ns=differences,closure_residual_ns=0)
    return dict(passed=True,depth=a['depth'],actual_model_word_dispatch_verified=b['actual_word_launch_verified'],
        native_fallback_verified=True,all_other_kernel_counts_and_geometry_equal=True,
        profiled_delta_ledgers=ledgers,performance_assessed=False)


def reference(result):
    return dict(depth=result['depth'],tg=result['tg'],
        startup={k:result['startup'][k]for k in('counts','geometry')},
        decode={k:result['decode'][k]for k in('counts','geometry')},
        chunks=[dict(frontier=x['frontier'],score_calls=x['score_calls'],mark_calls=x['mark_calls'],
            **{k:x['normalized'][k]for k in('counts','geometry')})for x in result['chunks']])


def check_reference(result,expected):
    if reference(result)!=expected:
        raise ValueError('Complete normalized trace differs from retained selected model work')
    return True


def trace(path,depth,tg,candidate):
    result=check(load(path),depth,tg,candidate)
    result['trace_sha256']=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return result
