#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate benchmark JSONL; export summaries and scientific SVG/PNG plots."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


def read_result(path):
    with Path(path).open() as f:
        first = f.readline(4096)
    try:
        header = json.loads(first)
    except ValueError:
        header = None
    if isinstance(header, dict) and header.get('schema') in ('synapse-lie.cuda-bench.v1', 'synapse-lie.cuda-bench.v2'):
        return read_cuda_result(path)
    rows=[json.loads(x) for x in Path(path).read_text().splitlines()]
    if rows and rows[0].get('schema')=='synapse-lie.state-bench.v1':
        return read_state_result(path,rows)
    if rows and rows[0].get('schema')=='synapse-lie.core-bench.v1':
        return read_core_result(path,rows)
    if not rows or rows[0].get('schema')!='synapse-lie.bench.v1' or rows[-1]!={'event':'complete','exit_code':0}:
        raise ValueError('incomplete/failed benchmark; preserve raw evidence, no partial averaging')
    identity=rows[0]
    inputs={r['point']:r for r in rows if r['event']=='input'}
    samples=[r for r in rows if r['event']=='sample']
    result=[]
    for point,p in sorted(inputs.items()):
        group=[r for r in samples if r['point']==point]
        expected=identity['warmups']+identity['repetitions']
        if len(group)!=expected or [r['rep'] for r in group]!=list(range(expected)):
            raise ValueError('missing/reordered/duplicate sample')
        if len(p['physical_ids'])!=p['prompt_tokens']:
            raise ValueError('physical input count')
        ids=b''.join(int(i).to_bytes(4,'little',signed=True) for i in p['physical_ids'])
        if hashlib.sha256(ids).hexdigest()!=p['physical_ids_sha256']:
            raise ValueError('physical input hash')
        for r in group:
            if r['warmup']!=int(r['rep']<identity['warmups']) or (r['depth'],r['users'],r['prompt_tokens'])!=(p['depth'],p['users'],p['prompt_tokens']):
                raise ValueError('workload/warmup drift')
            if r['cache_tokens']!=r['depth'] or r['prefill_tokens_per_user']!=r['prompt_tokens']-r['cache_tokens']:
                raise ValueError('fresh versus reused prefill accounting')
            if r['output_tokens']!=r['users']*r['output_tokens_per_user'] or len(r['output_ids'])!=r['output_tokens_per_user'] or not 0<=r['output_tokens_per_user']<=identity['output_limit']:
                raise ValueError('confirmed output count')
            if r['full_output_budget']!=int(r['output_tokens_per_user']==identity['output_limit']) or (not r['full_output_budget'] and not r['stop']):
                raise ValueError('short output without EOS')
            if not r['finite_frontiers'] or not r['identical_input_peers_verified']:
                raise ValueError('unverified frontier or peers')
            if identity.get('execution')=='LIE-reactive-ready-batch':
                calls=r['output_tokens_per_user']+int(bool(r['stop']))
                # Emitted final tokens and zero-emission EOS are both allowed;
                # the homogeneous fixture completes every peer in the same step.
                counters=[r.get(k) for k in ('decode_single_calls','decode_batches','decode_batch_rows')]
                if any(type(v) is not int or v<0 for v in counters):raise ValueError('invalid reactive dispatch counters')
                single,batches,batch_rows=counters
                if single+batches not in (r['output_tokens_per_user'],calls):raise ValueError('reactive completed dispatch count')
                if r['users']==1 and (batches or batch_rows):raise ValueError('unexpected single-user batch')
                if r['users']>1 and (single or batch_rows!=batches*r['users']):raise ValueError('unconfirmed batch rows')
            for key,numerator,elapsed in [('prefill_tps',r['prefill_tokens_per_user']*r['users'],r['prefill_ns']),('decode_tps',r['output_tokens'],r['decode_ns'])]:
                if type(elapsed) is not int or elapsed<=0 or not math.isfinite(r[key]) or not math.isclose(r[key],numerator*1e9/elapsed,rel_tol=1e-12):
                    raise ValueError('invalid timing/rate')
            for key in ['prefill_logits_sha256','decode_logits_sha256','output_ids','output_tokens_per_user','stop']:
                if r[key]!=group[0][key]:raise ValueError('repeatability mismatch')
        measured=[r for r in group if not r['warmup']]
        entry={k:p[k] for k in ['point','depth','users','context_capacity','prompt_tokens','physical_ids_sha256']}
        entry.update(repetitions=len(measured),full_output_budget=all(r['full_output_budget'] for r in measured),
                     output_ids=measured[0]['output_ids'],prefill_logits_sha256=measured[0]['prefill_logits_sha256'],decode_logits_sha256=measured[0]['decode_logits_sha256'])
        for key in ['prefill_tps','decode_tps']:
            values=[r[key] for r in measured]
            entry[key]={'median':statistics.median(values),'min':min(values),'max':max(values),'all':values}
        result.append(entry)
    if not inputs and identity['suite']!='loading':raise ValueError('no workload inputs')
    if samples and len(samples)!=len(inputs)*(identity['warmups']+identity['repetitions']):raise ValueError('unbound sample')
    return {'identity':identity,'source':str(Path(path).resolve()),'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'configurations':result,'loading':[r for r in rows if r['event']=='model_loaded']}


def compare(a,b,compare_cache_build=False):
    if 'cuda' in (a['identity']['suite'], b['identity']['suite']):
        raise ValueError('CUDA records lack checkpoint/build qualification identity; automatic performance ranking is unavailable')
    if a['identity']['suite']=='state' or b['identity']['suite']=='state':
        raise ValueError('state qualification uses paired exact frontiers, not performance ranking')
    if a['identity']['suite']=='core' or b['identity']['suite']=='core':
        return compare_core(a,b,compare_cache_build)
    if compare_cache_build:raise ValueError('cache build comparison requires core results')
    if a['identity']['synthetic']!=b['identity']['synthetic']:
        raise ValueError('cannot compare CPU fixtures with model inference')
    if a['identity']['suite']!=b['identity']['suite'] or a['identity']['output_limit']!=b['identity']['output_limit']:
        raise ValueError('comparison suite/output mismatch')
    other={(r['depth'],r['users'],r['prompt_tokens']):r for r in b['configurations']}
    comparisons=[]
    for r in a['configurations']:
        q=other.get((r['depth'],r['users'],r['prompt_tokens']))
        if q is None:raise ValueError('comparison point missing')
        if (r['context_capacity'],r['physical_ids_sha256'])!=(q['context_capacity'],q['physical_ids_sha256']):
            raise ValueError('comparison capacity/physical prompt mismatch')
        equal=r['output_ids']==q['output_ids']
        eligible=bool(equal and r['full_output_budget'] and q['full_output_budget'])
        comparisons.append({'depth':r['depth'],'users':r['users'],'tokens_equal':equal,'full_output_budget':bool(r['full_output_budget'] and q['full_output_budget']),
                            'pp_frontier_equal':r['prefill_logits_sha256']==q['prefill_logits_sha256'],'tg_frontier_equal':r['decode_logits_sha256']==q['decode_logits_sha256'],
                            'eligible':eligible,'decode_ratio':r['decode_tps']['median']/q['decode_tps']['median'] if eligible else None})
    if len(other)!=len(comparisons):raise ValueError('comparison has extra points')
    return comparisons


def export(result,out,label,reference=None,reference_label='Gufo reference',compare_cache_build=False):
    if result['identity']['suite']=='cuda':
        return export_cuda(result,out,label,reference)
    if result['identity']['suite']=='core':
        return export_core(result,out,label,reference,reference_label,compare_cache_build)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary={'primary':result,'reference':reference,'comparison':compare(result,reference,compare_cache_build) if reference else None}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['label','depth','users','context_capacity','prompt_tokens','repetitions','full_output_budget','pp_median_tps','pp_min_tps','pp_max_tps','tg_median_tps','tg_min_tps','tg_max_tps'])
        for name,data in [(label,result)]+([(reference_label,reference)] if reference else []):
            for r in data['configurations']:writer.writerow([name,*[r[k] for k in ['depth','users','context_capacity','prompt_tokens','repetitions','full_output_budget']],*[r[metric][stat] for metric in ['prefill_tps','decode_tps'] for stat in ['median','min','max']]])
    # Explicit paths keep matplotlib cache private; no install, device opens or tuning.
    os.environ.setdefault('MPLCONFIGDIR',str(out/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    suite=result['identity']['suite']
    if suite=='loading':
        fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
        series=[(label,result)]+([(reference_label,reference)] if reference else [])
        ax.bar([name for name,_ in series],[statistics.median(r['model_load_ns']/1e9 for r in data['loading']) for _,data in series]);ax.set_ylabel('Model load seconds (OS cache uncontrolled)')
        fig.suptitle('AR model loading — excludes HTTP readiness, not cold-file loading')
    else:
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
        for name,data in [(label,result)]+([(reference_label,reference)] if reference else []):
            rows=data['configurations'];x=[r['users'] if suite=='multi' else r['prompt_tokens'] if suite=='fresh' else r['depth'] for r in rows]
            for ax,key,title in [(axes[0],'prefill_tps','Aggregate new prefill tokens/s'),(axes[1],'decode_tps','Aggregate confirmed decode tokens/s')]:
                values=[r[key] for r in rows];y=[v['median'] for v in values]
                ax.errorbar(x,y,yerr=[[v['median']-v['min'] for v in values],[v['max']-v['median'] for v in values]],marker='o',capsize=4,label=name)
                ax.set_ylabel(title);ax.set_xlabel('Users' if suite=='multi' else 'Full physical prompt tokens' if suite=='fresh' else 'Reused physical prefix tokens');ax.grid(alpha=.25);ax.legend()
                for xx,yy,r in zip(x,y,rows):
                    if not r['full_output_budget']:ax.annotate('early EOS',(xx,yy),fontsize=8)
        # Apply the common zero baseline only after every series has autoscaled.
        for ax in axes:ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.08)
        scope='CPU fixture — NOT-INFERENCE' if result['identity']['synthetic'] else 'Simplified direct GPU executor'
        pp='full prompt' if suite=='fresh' else '2048 / 4096' if suite=='memory' else str(result['identity']['pp_target'])
        fig.suptitle(f'{scope}: {suite}, AR, greedy\nPP {pp} / TG {result["identity"]["output_limit"]} · n={result["identity"]["repetitions"]} · median and observed min/max')
    fig.savefig(out/'benchmark.svg');fig.savefig(out/'benchmark.png',dpi=160);plt.close(fig)
    return summary


def distribution(values):
    return {'median':statistics.median(values),'min':min(values),'max':max(values),'all':values} if values else None


def cache_codec(identity):
    value=identity.get('checkpoint_codec','lz4-blocks-v1' if identity.get('checkpoint_compression',False) else 'none')
    if value not in ('none','lz4-blocks-v1','byte-plane4-zstd1-v1') or (value!='none')!=identity.get('checkpoint_compression',False):
        raise ValueError('invalid checkpoint codec declaration')
    return value


def read_state_result(path,rows):
    # Native state qualification retains bounded frontier/EOS observations.
    # Keep them in the report without confusing them with pair/timing records;
    # failed or incomplete native runs still fail the structural checks below.
    diagnostics=[];records=[];seen=set()
    for row in rows:
        kind=row.get('event')
        if kind not in ('first_frontier','decode_stop'):
            records.append(row);continue
        pair,arm=row.get('pair'),row.get('arm')
        key=(kind,pair,arm)
        if type(pair) is not int or not 0<=pair<3 or arm not in ('fresh','restore','capture_only') or key in seen:
            raise ValueError('invalid state diagnostic identity')
        seen.add(key)
        if kind=='first_frontier':
            vocab,values,digest=row.get('vocab'),row.get('top_logits'),row.get('full_logits_sha256')
            if (type(vocab) is not int or vocab<=0 or not isinstance(values,list) or len(values)!=min(8,vocab) or
                not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError('invalid state frontier diagnostic')
            tokens=set();previous=math.inf
            for value in values:
                if not isinstance(value,dict):raise ValueError('invalid state top logit')
                token,logit,stop=value.get('token'),value.get('logit'),value.get('is_stop')
                if (type(token) is not int or not 0<=token<vocab or token in tokens or
                    type(logit) not in (int,float) or not math.isfinite(logit) or logit>previous or
                    stop is not None and type(stop) is not bool):
                    raise ValueError('invalid state top logit')
                tokens.add(token);previous=logit
        else:
            token,terminal=row.get('result_token'),row.get('terminal_token')
            if (type(row.get('step')) is not int or not 0<=row['step']<16 or
                type(row.get('position')) is not int or row['position']<0 or
                type(row.get('emitted')) is not int or row['emitted'] not in (0,1) or
                type(token) is not int or token < -1 or
                terminal is not None and (type(terminal) is not int or terminal<0)):
                raise ValueError('invalid state stop diagnostic')
        diagnostics.append(row)
    rows=records
    events=[r.get('event') for r in rows]
    ram=events==['identity','input','capture','pair','pair','pair','complete']
    prepared=events==['identity','input','ssd_identity','capture','ssd_prepare','ssd_write','complete']
    write=prepared or events==['identity','input','ssd_identity','capture','ssd_write','complete']
    read=events==['identity','input','ssd_identity','ssd_read','pair','pair','pair','complete']
    if not (ram or write or read) or rows[-1]!={'event':'complete','exit_code':0}:
        raise ValueError('incomplete state qualification')
    identity,p=rows[:2];capture=rows[2] if ram else rows[3]
    cache_codec(identity)
    pairs=rows[3:6] if ram else rows[4:7] if read else []
    if identity.get('suite')!='state' or type(identity.get('state_abi')) is not int or identity['state_abi'] not in (1,2) or not 0<p['checkpoint_tokens']<=p['prompt_tokens']<p['context']:
        raise ValueError('invalid state input')
    if identity['state_abi']==2:
        fmt=capture.get('state_format');version=capture.get('representation_version')
        if fmt not in ('ds4-kvc-payload','lie-aligned-components') or type(version) is not int or not 0<version<=4294967295:
            raise ValueError('invalid state representation')
        if fmt=='ds4-kvc-payload' and capture.get('compressed',False):
            raise ValueError('KVC payload must retain its exact representation')
    if prepared and (type(rows[4].get('render_and_admission_ns')) is not int or rows[4]['render_and_admission_ns']<0):
        raise ValueError('invalid SSD preparation timing')
    generated=p.get('capture_decode_tokens',0)
    if type(generated) is not int or not 0<=generated<=256 or (generated and (not ram or generated>=p['prompt_tokens'] or p['checkpoint_tokens']!=p['prompt_tokens'])):
        raise ValueError('invalid generated capture frontier')
    if type(identity.get('checkpoint_compression',False)) is not bool or type(capture.get('compressed',False)) is not bool or capture.get('compressed',False) and not identity.get('checkpoint_compression',False):
        raise ValueError('invalid state compression declaration')
    expanded=capture.get('expanded_bytes',capture['retained_bytes'])
    if type(expanded) is not int or expanded<capture['retained_bytes'] or (expanded>capture['retained_bytes'])!=capture.get('compressed',False):
        raise ValueError('invalid expanded state accounting')
    # The native writer can capture a completed partial final chunk. Provider
    # state admission, not report-side modulo arithmetic, decides support.
    budget=4*1024**3 if ram else rows[2]['staging_bytes']
    if type(budget) is not int or not 0<capture['retained_bytes']<=budget or not 0<capture['sections']<=256 or capture['read_ns' if read else 'capture_ns']<=0:
        raise ValueError('state capture accounting')
    disk=None
    if not ram:
        disk=rows[2];mode='write' if write else 'read'
        digest=disk.get('stable_identity_sha256','')
        if disk.get('mode')!=mode or not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('state SSD identity')
        if any(type(disk.get(k)) is not int or disk[k]<=0 for k in ('model_load_ns','identity_ns','quota_bytes','staging_bytes')):
            raise ValueError('state SSD admission/timing')
        transfer=rows[5 if prepared else 4] if write else capture
        if type(transfer.get('peak_staging_bytes')) is not int or not capture['retained_bytes']<=transfer['peak_staging_bytes']<=budget:
            raise ValueError('state SSD staging accounting')
        if write and (transfer.get('writes')!=1 or transfer.get('write_ns',0)<=0 or
                      not 0<transfer.get('written_bytes',0)==transfer.get('disk_bytes',0)<=disk['quota_bytes'] or
                      not 0<transfer.get('allocated_bytes',0)<=disk['quota_bytes']):
            raise ValueError('state SSD durable write accounting')
        if read and not 0<transfer.get('read_bytes',0)<=disk['quota_bytes']:
            raise ValueError('state SSD read accounting')
    for index,r in enumerate(pairs):
        replay=r.get('fresh_decode_replay_ns',0)
        if type(replay) is not int or replay<0 or (replay>0)!=(generated>0) or (generated and r['generation']!='greedy'):
            raise ValueError('invalid generated frontier replay')
        if r['pair']!=index or r['exact_logits_and_tokens']!=1 or r['reused_tokens']!=p['checkpoint_tokens'] or r['new_tokens']+r['reused_tokens']!=p['prompt_tokens']:
            raise ValueError('state pair accounting')
        if not 0<r['decode_calls']<=16 or not 0<=len(r['output_ids'])<=r['decode_calls'] or len(r['full_logits_sha256'])!=64:
            raise ValueError('state frontier witness')
        if any(type(r[k]) is not int or r[k]<0 for k in ('fresh_prefill_ns','restore_ns','tail_prefill_ns')) or not r['fresh_prefill_ns'] or not r['restore_ns']:
            raise ValueError('state pair timing')
    if pairs:
        for key in ('output_ids','full_logits_sha256'):
            if pairs[0][key]!=pairs[2][key]:raise ValueError('independent clone drift')
    return {'identity':identity,'source':str(Path(path).resolve()),'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'input':p,'capture':capture,'pairs':pairs,
            'ssd':disk,'ssd_prepare':rows[4] if prepared else None,'ssd_transfer':None if ram else transfer,
            'diagnostics':diagnostics,'scope':'durable checkpoint write only' if write else 'three exact fresh/restored pairs'}


def read_core_result(path,rows):
    if rows[-1]!={'event':'complete','exit_code':0}:
        raise ValueError('incomplete/failed core benchmark')
    identity=rows[0]
    ready = [r for r in rows if r['event']=='core_ready']
    if 'scheduler_policy' in identity or any('scheduler_policy' in r for r in ready):
        policy = identity.get('scheduler_policy')
        if (policy not in ('cold-exclusive', 'fair', 'sweep') or len(ready) != 1
                or ready[0].get('scheduler_policy') != policy):
            raise ValueError('core scheduler policy mismatch')
    if 'prefill_probe' in identity:
        raise ValueError('functional prefill qualification is not a performance benchmark')
    if identity.get('suite')!='core' or identity.get('execution')!='shared-reactive-core':
        raise ValueError('invalid core benchmark identity')
    state_format=identity.get('state_format','synthetic-aligned-components' if identity.get('synthetic') else 'lie-aligned-components')
    cuda_state = (state_format == 'qwen4exp-cuda-aligned-v2'
                  and identity.get('provider') == 'qwen4exp-cuda'
                  and not identity.get('synthetic'))
    if not cuda_state and state_format not in ('none','lie-aligned-components','ds4-kvc-payload','synthetic-aligned-components','synthetic-kvc-payload'):
        raise ValueError('invalid core state format')
    if state_format.startswith('synthetic-') and not identity.get('synthetic'):
        raise ValueError('synthetic state format in a model benchmark')
    users=identity['users'];reps=identity['warmups']+identity['repetitions']
    cohort_kind=identity.get('cohort_kind','independent-users')
    cohort=cohort_kind=='physical-token-cohort'
    if cohort != (identity.get('input_kind')=='physical-token-cohort'):
        raise ValueError('mismatched physical cohort declaration')
    if cohort:
        if users<2 or any(type(identity.get(k)) is not int or not 1<=identity[k]<=1048576
                          for k in ('cohort_prompt_tokens','cohort_stride_tokens')):
            raise ValueError('invalid physical cohort dimensions')
    elif 'cohort_prompt_tokens' in identity or 'cohort_stride_tokens' in identity:
        raise ValueError('unexpected physical cohort dimensions')
    if cohort_kind not in ('independent-users','chat-choices','physical-token-cohort') or (cohort_kind=='chat-choices' and (identity.get('input_kind') not in ('chat-messages','chat-messages-with-image') or users<2)):
        raise ValueError('invalid core cohort kind')
    image_inputs=identity.get('image_inputs',[])
    if identity.get('input_kind')=='chat-messages-with-image':
        if not isinstance(image_inputs,list) or not image_inputs or any(
            not isinstance(image,dict) or
            not isinstance(image.get('sha256'),str) or len(image['sha256'])!=64 or
            not all(c in '0123456789abcdef' for c in image['sha256']) or
            type(image.get('bytes')) is not int or image['bytes']<=0 or
            type(image.get('format')) is not int or image['format'] not in (1,2) or
            type(image.get('message_index')) is not int or image['message_index']<0 or
            type(image.get('text_offset')) is not int or image['text_offset']<0
            for image in image_inputs):raise ValueError('invalid Chat image identity')
    elif image_inputs:
        raise ValueError('unexpected Chat image identity')
    loop_policy={
        'loop_detection':identity.get('loop_detection','report'),
        'loop_max_period':identity.get('loop_max_period',256),
        'loop_min_repeats':identity.get('loop_min_repeats',4),
        'loop_min_tokens':identity.get('loop_min_tokens',128),
    }
    if loop_policy['loop_detection'] not in ('off','report','stop','close-reasoning') or any(
        type(loop_policy[key]) is not int or not lower<=loop_policy[key]<=upper
        for key,lower,upper in (('loop_max_period',1,2048),('loop_min_repeats',2,65536),('loop_min_tokens',2,1048576))
    ):raise ValueError('invalid core loop policy')
    reasoning_policy={
        'mode':identity.get('reasoning_mode','off' if identity.get('synthetic') else 'on'),
        'effort':identity.get('reasoning_effort',5),
        'budget_tokens':identity.get('reasoning_budget_tokens',0),
        'discard_history':identity.get('reasoning_discard_history',False),
    }
    if reasoning_policy['mode'] not in ('off','on') or any(
        type(reasoning_policy[key]) is not int or not 0<=reasoning_policy[key]<=limit
        for key,limit in (('effort',5),('budget_tokens',identity['output_limit']-1))
    ) or type(reasoning_policy['discard_history']) is not bool:
        raise ValueError('invalid core reasoning policy')
    cache_policy=identity.get('cache_policy','off');cache_budget=identity.get('prefix_cache_bytes',0)
    cache_mode=identity.get('cache_budget_mode','explicit' if cache_budget else 'off')
    ram_auto=cache_mode=='auto'
    if cache_mode not in ('auto','explicit','off'):raise ValueError('core RAM budget mode')
    # Historical evidence predates the separate live-session switch. In that
    # format resident reuse was coupled to the RAM snapshot budget.
    live_session_cache=identity.get('live_session_cache',bool(cache_budget))
    if type(live_session_cache) is not bool:
        raise ValueError('core live session cache declaration')
    if identity.get('cache_retention_policy','lru') not in ('lru','decaying-token-byte-utility-v1','ds4-time-token-byte-utility-v1') or type(identity.get('checkpoint_compression',False)) is not bool:
        raise ValueError('core cache build configuration')
    if identity.get('checkpoint_policy','legacy') not in ('legacy','ds4'):
        raise ValueError('core checkpoint policy')
    policy_keys=('cache_min_tokens','cache_cold_max_tokens','cache_continued_tokens','cache_trim_tokens','cache_align_tokens')
    for key in policy_keys:
        if key in identity and (type(identity[key]) is not int or not 0<=identity[key]<=4294967295):
            raise ValueError('core checkpoint policy bounds')
    policy_flags=('cache_text_prefix','cache_capture_finish')
    for key in policy_flags:
        if key in identity and type(identity[key]) is not bool:
            raise ValueError('core checkpoint policy flag')
    ram=cache_policy in ('ram','ram+ssd');ssd=cache_policy in ('ssd','ram+ssd')
    if (cache_policy not in ('off','ram','ssd','ram+ssd') or
        (ram_auto and (not ram or cache_budget is not None)) or
        (not ram_auto and (type(cache_budget) is not int or cache_budget<0 or ram!=(cache_budget>0)))
        or (cache_mode=='off' and cache_budget!=0) or (cache_mode=='explicit' and not ram)):
        raise ValueError('core cache declaration')
    for key in ('ssd_quota_bytes','ssd_staging_bytes'):
        value=identity.get(key,0)
        if type(value) is not int or value<0 or ssd!=(value>0):raise ValueError('core SSD declaration')
    if not 1<=users<=8 or identity['warmups']<0 or identity['repetitions']<1:
        raise ValueError('invalid core sample configuration')
    inputs=[r for r in rows if r['event']=='input']
    samples=[r for r in rows if r['event']=='sample'];jobs=[r for r in rows if r['event']=='job']
    if len(inputs)!=(users if cohort else 1) or len(samples)!=reps or len(jobs)!=reps*users or [r['rep'] for r in samples]!=list(range(reps)):
        raise ValueError('missing/duplicate core samples')
    for user,item in enumerate(inputs):
        if cohort and (type(item.get('user')) is not int or item['user']!=user or
                       item['prompt_tokens']!=identity['cohort_prompt_tokens']):
            raise ValueError('invalid ordered cohort input')
        ids=item['physical_ids']
        if not ids or len(ids)!=item['prompt_tokens'] or len(ids)+identity['output_limit']>identity['context_capacity']:
            raise ValueError('core physical input count/capacity')
        if any(type(i) is not int or i<0 or i>2147483647 for i in ids):
            raise ValueError('core physical input IDs')
        packed=b''.join(i.to_bytes(4,'little',signed=True) for i in ids)
        if hashlib.sha256(packed).hexdigest()!=item['physical_ids_sha256']:
            raise ValueError('core physical input hash')
    p=inputs[0]
    service_rates=[]
    for sample in samples:
        rep=sample['rep'];group=[r for r in jobs if r['rep']==rep]
        if [r['user'] for r in group]!=list(range(users)) or sample['users']!=users or sample['warmup']!=int(rep<identity['warmups']):
            raise ValueError('core peer/warmup drift')
        for r in group:
            cached=r.get('cached_tokens',0)
            live=r.get('live_cached_tokens',0)
            if type(cached) is not int or not 0<=cached<=p['prompt_tokens']:
                raise ValueError('core cached token count')
            if type(live) is not int or not 0<=live<=cached or (live and not live_session_cache):
                raise ValueError('core live cached token count')
            disk=r.get('ssd_cached_tokens',0);read_ns=r.get('ssd_read_ns',0)
            if (type(disk) is not int or not 0<=disk<=cached or
                    (not ssd and disk) or (live and disk) or
                    (not ram and disk+live!=cached)):
                raise ValueError('core SSD/live reused token count')
            if type(read_ns) is not int or read_ns<0 or (not ssd and read_ns):raise ValueError('core SSD read timing')
            if identity.get('checkpoint_policy','legacy')=='legacy' and cached!=p['prompt_tokens'] and cached%identity['prefill_chunk']:raise ValueError('unaligned reused prefix')
            if r['warmup']!=sample['warmup'] or r['prompt_tokens']!=p['prompt_tokens'] or r['prefill_tokens']+cached!=p['prompt_tokens']:
                raise ValueError('core prefill accounting')
            for key in ['output_tokens','output_bytes','prefill_ns','decode_ns','prefill_calls','decode_calls','total_ns']:
                if type(r[key]) is not int or r[key]<0:raise ValueError('core timing/count type')
            for key in ['cache_capture_ns','cache_restore_ns']:
                value=r.get(key,0)
                if type(value) is not int or value<0 or (cache_policy=='off' and value):raise ValueError('core cache timing')
            if not r['prefill_tokens'] and (r['prefill_ns'] or r['prefill_calls']):raise ValueError('cached prefill double counting')
            if r['total_ns']<=0 or not 0<=r['output_tokens']<=identity['output_limit'] or len(r['output_ids'])!=r['output_tokens']:
                raise ValueError('core output count')
            if any(type(i) is not int or i<0 or i>2147483647 for i in r['output_ids']):raise ValueError('core output IDs')
            if r['finish'] not in ('stop','length') or (r['finish']=='length' and r['output_tokens']!=identity['output_limit']):
                raise ValueError('core completion reason')
            first=r['first_token_ns']
            if (r['output_tokens']==0 and first is not None) or (r['output_tokens']>0 and (type(first) is not int or not 0<=first<=r['total_ns'])):
                raise ValueError('core first-token timing')
            reference=jobs[r['user']] if cohort or cohort_kind=='chat-choices' else jobs[0]
            if r['output_ids']!=reference['output_ids']:raise ValueError('core output drift')
        if ram:
            hits=sum(r.get('cached_tokens',0)>0 and
                     not r.get('ssd_cached_tokens',0) and
                     not r.get('live_cached_tokens',0) for r in group)
            live_hits=sum(r.get('live_cached_tokens',0)>0 for r in group)
            budget=sample.get('cache_budget_bytes')
            unavailable=ram_auto and sample.get('cache_budget_status')=='unsupported-state'
            if (sample.get('cache_hits')!=hits or sample.get('cache_misses')!=(0 if unavailable else users-hits-live_hits)
                or type(budget) is not int or budget<0 or (not ram_auto and budget!=cache_budget)
                or not 0<=sample.get('cache_retained_bytes',-1)<=budget):raise ValueError('core cache cohort accounting')
            if ram_auto:
                status=sample.get('cache_budget_status');desired=sample.get('cache_desired_bytes')
                largest=sample.get('cache_largest_state_bytes')
                if (status not in ('automatic','memory-pressure','memory-unknown','waiting-for-state','unsupported-state','size-overflow')
                    or any(type(sample.get(k)) is not int or sample[k]<0 for k in
                           ('cache_desired_bytes','cache_largest_state_bytes','cache_observed_tokens','cache_context_tokens'))
                    or budget>desired or (status=='automatic' and (not largest or budget!=desired))
                    or (status=='memory-pressure' and budget>=desired)
                    or (status not in ('automatic','memory-pressure') and budget!=0)):
                    raise ValueError('core automatic RAM budget')
        for key in ('cache_expanded_bytes','cache_compressed_captures'):
            if key in sample and (type(sample[key]) is not int or sample[key]<0):raise ValueError('core compression accounting')
        for key in ('cache_skipped','ssd_evictions','ssd_skipped','ssd_errors'):
            if key in sample and (type(sample[key]) is not int or sample[key]<0):raise ValueError('core cache admission accounting')
        if sample.get('cache_expanded_bytes',sample.get('cache_retained_bytes',0))<sample.get('cache_retained_bytes',0):raise ValueError('core expanded byte accounting')
        if not identity.get('checkpoint_compression',False) and sample.get('cache_compressed_captures',0):raise ValueError('core disabled compression accounting')
        elapsed=sample['wall_ns'];tokens=sum(r['output_tokens'] for r in group)
        if type(elapsed) is not int or elapsed<=0 or sample['output_tokens']!=tokens or not math.isfinite(sample['output_per_total_wall_tps']) or not math.isclose(sample['output_per_total_wall_tps'],tokens*1e9/elapsed,rel_tol=1e-12):
            raise ValueError('core common-window accounting')
        for key in ['decode_batches','decode_batch_rows','decode_single_calls']:
            if type(sample[key]) is not int or sample[key]<0:raise ValueError('core dispatch count')
        if not 2*sample['decode_batches']<=sample['decode_batch_rows']<=users*sample['decode_batches']:
            raise ValueError('core batch width accounting')
        service=sample.get('decode_service')
        if service is not None:
            if not isinstance(service, dict) or service.get('scope')!='completed_executor_calls':
                raise ValueError('core aggregate decode service scope')
            duration=service.get('duration_ns')
            calls=service.get('calls')
            rate=service.get('tokens_per_second')
            if (type(duration) is not int or not 0<duration<=elapsed or
                type(calls) is not int or not calls or calls!=sample['decode_batches']+sample['decode_single_calls'] or
                type(service.get('tokens')) is not int or service['tokens']!=tokens or
                type(rate) not in (int,float) or not math.isclose(rate,tokens*1e9/duration,rel_tol=1e-12)):
                raise ValueError('core aggregate decode service accounting')
            if not sample['warmup']:
                service_rates.append(rate)
    measured=[r for r in jobs if not r['warmup']]
    point={k:identity[k] for k in ['users','context_capacity','prefill_chunk','input_kind','output_limit','repetitions']}
    point.update(cohort_kind=cohort_kind,loop_policy=loop_policy,reasoning_policy=reasoning_policy,cache_policy=cache_policy,prefix_cache_bytes=cache_budget,cache_budget_mode=cache_mode,
        live_session_cache=live_session_cache,
        vision_model=identity.get('vision_model',''),image_inputs=image_inputs,
        image_sha256=identity.get('image_sha256'),image_bytes=identity.get('image_bytes'),
        checkpoint_policy=identity.get('checkpoint_policy','legacy'),checkpoint_parameters={key:identity.get(key,0) for key in policy_keys},
        checkpoint_flags={key:identity.get(key,False) for key in policy_flags},
        cache_retention_policy=identity.get('cache_retention_policy','lru'),checkpoint_compression=identity.get('checkpoint_compression',False),
        checkpoint_codec=cache_codec(identity),state_format=state_format,
        ssd_quota_bytes=identity.get('ssd_quota_bytes',0),ssd_staging_bytes=identity.get('ssd_staging_bytes',0),
        ssd_cached_tokens=distribution([r.get('ssd_cached_tokens',0) for r in measured]),
        live_cached_tokens=distribution([r.get('live_cached_tokens',0) for r in measured]),
        ssd_read_ns=distribution([r.get('ssd_read_ns',0) for r in measured]),
        cached_tokens=distribution([r.get('cached_tokens',0) for r in measured]),
        cache_capture_ns=distribution([r.get('cache_capture_ns',0) for r in measured]),
        cache_restore_ns=distribution([r.get('cache_restore_ns',0) for r in measured]),
        cache_retained_bytes=distribution([r.get('cache_retained_bytes',0) for r in samples if not r['warmup']]),
        cache_expanded_bytes=distribution([r.get('cache_expanded_bytes',r.get('cache_retained_bytes',0)) for r in samples if not r['warmup']]),
        prompt_tokens=p['prompt_tokens'],physical_ids_sha256=p['physical_ids_sha256'],output_ids=jobs[0]['output_ids'],
        full_output_budget=all(r['output_tokens']==identity['output_limit'] for r in measured),
        first_token_ns=distribution([r['first_token_ns'] for r in measured if r['first_token_ns'] is not None]),
        total_ns=distribution([r['total_ns'] for r in measured]),
        job_prefill_tps=distribution([r['prefill_tokens']*1e9/r['prefill_ns'] for r in measured if r['prefill_ns']]),
        output_per_total_wall_tps=distribution([r['output_per_total_wall_tps'] for r in samples if not r['warmup']]),
        decode_service_tps=distribution(service_rates))
    if 'scheduler_policy' in identity:
        point['scheduler_policy'] = identity['scheduler_policy']
    if cohort_kind=='chat-choices':point['choice_output_ids']=[r['output_ids'] for r in jobs[:users]]
    if cohort:
        point.update(cohort_input_sha256=[item['physical_ids_sha256'] for item in inputs],
                     cohort_output_ids=[r['output_ids'] for r in jobs[:users]],
                     cohort_prompt_tokens=identity['cohort_prompt_tokens'],
                     cohort_stride_tokens=identity['cohort_stride_tokens'])
    return {'identity':identity,'source':str(Path(path).resolve()),'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'configurations':[point],'jobs':jobs,'samples':samples,'loading':ready}


def compare_core(a,b,compare_cache_build=False):
    if a['identity']['suite']!='core' or b['identity']['suite']!='core' or a['identity']['synthetic']!=b['identity']['synthetic']:
        raise ValueError('core scope/provider-kind mismatch')
    p=a['configurations'][0];q=b['configurations'][0]
    if p.get('scheduler_policy') != q.get('scheduler_policy'):
        raise ValueError('core scheduler policy mismatch')
    for k in ['users','cohort_kind','context_capacity','prefill_chunk','input_kind','output_limit','physical_ids_sha256','vision_model','image_inputs','image_sha256','image_bytes','cache_policy','prefix_cache_bytes','live_session_cache','ssd_quota_bytes','ssd_staging_bytes']:
        if p[k]!=q[k]:raise ValueError('core comparison input/settings mismatch')
    if p['loop_policy']!=q['loop_policy']:raise ValueError('core loop policy mismatch')
    if p['reasoning_policy']!=q['reasoning_policy']:raise ValueError('core reasoning policy mismatch')
    if p['cohort_kind']=='physical-token-cohort' and any(
            p[k]!=q[k] for k in ('cohort_input_sha256','cohort_prompt_tokens','cohort_stride_tokens')):
        raise ValueError('core cohort input/settings mismatch')
    differences={k:{'primary':p[k],'reference':q[k]} for k in ('cache_retention_policy','checkpoint_compression','checkpoint_codec','checkpoint_policy','checkpoint_parameters','checkpoint_flags','state_format') if p[k]!=q[k]}
    if differences and not compare_cache_build:raise ValueError('core cache build mismatch; use explicit cache-build comparison')
    output_key={'chat-choices':'choice_output_ids','physical-token-cohort':'cohort_output_ids'}.get(p['cohort_kind'],'output_ids')
    equal=p[output_key]==q[output_key]
    eligible=equal and p['full_output_budget'] and q['full_output_budget']
    denominator=q['output_per_total_wall_tps']['median']
    return [{'tokens_equal':equal,'eligible':eligible,'cache_build_comparison':compare_cache_build,'build_setting_differences':differences,
        'output_per_total_wall_ratio':p['output_per_total_wall_tps']['median']/denominator if eligible and denominator else None}]


def export_core(result,out,label,reference,reference_label,compare_cache_build=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary={'primary':result,'reference':reference,'comparison':compare_core(result,reference,compare_cache_build) if reference else None}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    series=[(label,result)]+([(reference_label,reference)] if reference else [])
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['label','users','prompt_tokens','repetitions','job_prefill_median_tps','output_per_total_wall_median_tps','first_token_median_ms','total_median_ms','cache_policy','live_session_cache','cached_tokens_median','live_cached_tokens_median','cache_capture_median_ms','cache_restore_median_ms','ssd_cached_tokens_median','ssd_read_median_ms','cache_retention_policy','checkpoint_compression','cache_retained_bytes_median','cache_expanded_bytes_median','checkpoint_codec','state_format','decode_service_median_tps'])
        for name,data in series:
            r=data['configurations'][0]
            value=lambda key,scale=1:r[key]['median']*scale if r[key] is not None else None
            writer.writerow([name,r['users'],r['prompt_tokens'],r['repetitions'],value('job_prefill_tps'),value('output_per_total_wall_tps'),value('first_token_ns',1e-6),value('total_ns',1e-6),r['cache_policy'],r['live_session_cache'],value('cached_tokens'),value('live_cached_tokens'),value('cache_capture_ns',1e-6),value('cache_restore_ns',1e-6),value('ssd_cached_tokens'),value('ssd_read_ns',1e-6),r['cache_retention_policy'],r['checkpoint_compression'],value('cache_retained_bytes'),value('cache_expanded_bytes'),r['checkpoint_codec'],r['state_format'],value('decode_service_tps')])
    os.environ.setdefault('MPLCONFIGDIR',str(out/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key,scale,title in zip(axes,['job_prefill_tps','output_per_total_wall_tps','first_token_ns'],[1,1,1e-6],
            ['Per-job executor prefill tok/s','Aggregate output / complete wall tok/s','Client first confirmed token, ms']):
        for x,(name,data) in enumerate(series):
            v=data['configurations'][0][key]
            if v is None:
                ax.text(x,.5,'no executed prefill' if key=='job_prefill_tps' else 'unavailable',
                        ha='center',va='center',transform=ax.get_xaxis_transform())
                continue
            ax.bar(x,v['median']*scale,yerr=[[max(0,v['median']-v['min'])*scale],[max(0,v['max']-v['median'])*scale]],capsize=4)
        ax.set_xticks(range(len(series)),[name for name,_ in series]);ax.set_ylabel(title);ax.grid(axis='y',alpha=.25)
        ax.set_xlim(-.5,len(series)-.5)
        if all(data['configurations'][0][key] is None for _,data in series):ax.set_yticks([])
    scope='CPU fixture — NOT-INFERENCE' if result['identity']['synthetic'] else 'Shared reactive C core'
    r=result['configurations'][0]
    fig.suptitle(f'{scope} · {r["users"]} users · {r["prompt_tokens"]} prompt tokens · n={r["repetitions"]}\nCache: {r["cache_policy"]}; no HTTP; per-job executor calls and client wall have different scopes')
    fig.savefig(out/'benchmark.svg');fig.savefig(out/'benchmark.png',dpi=160);plt.close(fig)
    return summary



# CUDA v1 deliberately lacks a checkpoint/build/synthetic identity. Keep that
# limitation visible in every artifact; raw statistics do not qualify a model.
CUDA_SCOPE = 'Unclassified CUDA input; model identity and qualification not recorded'
CUDA_SCHEMA = 'synapse-lie.cuda-bench.v1'
CUDA_RESIDENT_SCHEMA = 'synapse-lie.cuda-bench.v2'
CUDA_MAX_REPORT_BYTES = 128 * 1024**2


def cuda_int(value, low=0, high=2**64-1):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid CUDA integer/count/timestamp')
    return value


def cuda_finite(value):
    if type(value) not in (int, float):
        raise ValueError('invalid CUDA numeric setting')
    try:
        if math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError('nonfinite CUDA numeric setting')


def cuda_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate CUDA JSON key')
        result[key] = value
    return result


def cuda_invalid_constant(_):
    raise ValueError('nonfinite CUDA JSON constant')


def validate_cuda_serial_run(plan, inp, timing, request_rows, resident=False):
    """Validate actual serial wire/timing scope; never qualify model arithmetic."""
    if (plan['event'] != 'plan' or plan['schema'] != (CUDA_RESIDENT_SCHEMA if resident else CUDA_SCHEMA)
            or plan['engine'] != 'lie-owned-cuda' or plan.get('gdn_flow') != 'serial'
            or plan.get('metadata_only') is not False or plan.get('runtime_sdk_bytes_unknown') is not True):
        raise ValueError('invalid original serial plan identity/scope')
    users = cuda_int(plan['concurrency'], 1, 1)
    count = cuda_int(plan['prompt_tokens'], 1, 1048576)
    limit = cuda_int(plan['output_limit'], 1, 4096)
    capacity = cuda_int(plan['context'], 1, 1048576)
    depth = cuda_int(plan['mtp_depth'], 0, 15)
    vocabulary = cuda_int(plan['physical_vocabulary'], 1, 2147483647)
    cuda_int(plan['chunk'], 1, capacity)
    if count + limit + depth + 1 > capacity or cuda_int(plan['context_window'], 1, capacity) != capacity-depth-1:
        raise ValueError('original serial speculative room mismatch')
    if type(plan['kv_bits']) is not int or plan['kv_bits'] not in (4, 8, 16):
        raise ValueError('invalid original serial KV dtype')
    if type(plan['graphs']) is not bool or plan['prefix_cache'] not in ('fresh', 'reuse'):
        raise ValueError('invalid original serial graph/prefix policy')
    if type(plan['logprobs']) is not bool:
        raise ValueError('invalid original serial raw probability selection')
    cuda_int(plan['logprob_top'], 0, 2**32-1)
    for key in ('weights_bytes', 'loading_peak_device_bytes', 'loading_staging_bytes',
                'session_device_bytes', 'session_pinned_bytes', 'session_host_bytes',
                'accounted_bytes', 'memory_budget_bytes'):
        cuda_int(plan[key], 1)
    minimum = max(plan['weights_bytes'], plan['loading_peak_device_bytes']) + plan['loading_staging_bytes']
    minimum += sum(plan[k] for k in ('session_device_bytes', 'session_pinned_bytes', 'session_host_bytes'))
    minimum += cuda_int(plan['serial_client_metadata_bytes'], 1)
    if 'io_workers' in plan or 'io_worker_stack_bytes' in plan:
        workers = cuda_int(plan['io_workers'], 1, 64)
        minimum += cuda_int(plan['io_worker_stack_bytes'], workers*524288, workers*524288)
    if not minimum <= plan['accounted_bytes'] <= plan['memory_budget_bytes']:
        raise ValueError('unadmitted original serial known memory envelope')
    if type(inp['ids']) is not list or len(inp['ids']) != count:
        raise ValueError('original serial physical input count')
    for token in inp['ids']:
        cuda_int(token, 0, vocabulary-1)
    if cuda_int(timing['status']) != 0 or timing['mode'] not in ('ar', 'mtp') or type(timing['ignore_eos']) is not bool:
        raise ValueError('failed/unsupported original serial run')
    for key in ('gdn_flow', 'graphs', 'prefix_cache', 'prefill_schedule', 'sampling_position', 'prefetch_schedule'):
        if timing.get(key) != plan.get(key):
            raise ValueError('original serial startup/schedule settings drift')
    if type(timing['graphs']) is not bool:
        raise ValueError('invalid original serial runtime graph selection')
    if timing.get('sampling_backend') != 'device' or timing.get('prefill_logits') != 'last':
        raise ValueError('original serial consumer/head policy mismatch')
    cuda_int(timing['seed']); cuda_int(timing['top_k'], 0, 2**32-1)
    cuda_finite(timing['temperature'])
    if not 0 <= cuda_finite(timing['top_p']) <= 1:
        raise ValueError('invalid original serial top-p')
    for key in (('setup_ns', 'generation_ns', 'retirement_ns') if resident else ('load_ns', 'setup_ns', 'generation_ns')):
        cuda_int(timing[key], 1)
    if len(request_rows) != users:
        raise ValueError('original serial reply count mismatch')
    row = request_rows[0]
    if cuda_int(row['request']) != 0 or cuda_int(row['prompt_tokens']) != count or cuda_int(row['outcome']) != 0:
        raise ValueError('original serial request identity/outcome mismatch')
    emitted = cuda_int(row['outputs'], 1, limit)
    cached = cuda_int(row['cached_tokens'], 0, count-1)
    if (plan['prefix_cache'] == 'fresh' or timing['mode'] == 'ar') and cached:
        raise ValueError('fresh/fallback serial prefill cannot report reused rows')
    finish = cuda_int(row['finish'], 1, 2)
    if (finish == 2 and emitted != limit) or (finish == 1 and (emitted >= limit or timing['ignore_eos'])):
        raise ValueError('original serial output/stop mismatch')
    if type(row['has_decode']) is not bool or type(row['request_drafts']) is not bool or type(row['source_pending']) is not bool:
        raise ValueError('invalid original serial result flags')
    if row['has_decode'] != (emitted > 1) or row['request_drafts'] != (timing['mode'] == 'mtp'):
        raise ValueError('original serial early-return/selection mismatch')
    rounds = cuda_int(row['decode_windows'], 0, limit-1)
    committed = cuda_int(row['committed_count'], 0, limit+15)
    internal = cuda_int(row['internal_token_count'], emitted, limit+16)
    drafted = cuda_int(row['drafted']); accepted = cuda_int(row['accepted'])
    if cuda_int(row['position']) != count+committed or internal != committed+1:
        raise ValueError('original serial accepted State/output frontier mismatch')
    for key, length in (('ids', emitted), ('token_ns', emitted), ('committed_ids', committed), ('widths', rounds)):
        if type(row[key]) is not list or len(row[key]) != length:
            raise ValueError('original serial output/round record length mismatch')
    for token in row['ids'] + row['committed_ids']:
        cuda_int(token, 0, vocabulary-1)
    shared = min(committed, emitted)
    if row['committed_ids'][:shared] != row['ids'][:shared]:
        raise ValueError('original serial returned/committed prefix mismatch')
    mtp = row['request_drafts'] and depth > 0
    for width in row['widths']:
        cuda_int(width, 1, depth+1 if mtp else 1)
    if type(row['keeps']) is not list:
        raise ValueError('invalid original serial keeps')
    if mtp:
        if len(row['keeps']) != rounds:
            raise ValueError('original MTP keep count mismatch')
        for keep, width in zip(row['keeps'], row['widths']):
            cuda_int(keep, 1, width)
        if committed != sum(row['keeps']) or accepted != sum(k-1 for k in row['keeps']) or accepted > drafted or internal-emitted > depth:
            raise ValueError('original MTP acceptance/overshoot mismatch')
    elif row['keeps'] or committed != rounds or internal != emitted or drafted or accepted or row['source_pending']:
        raise ValueError('original AR counters/source mismatch')
    if not row['has_decode'] and (rounds or committed or row['source_pending']):
        raise ValueError('original first-token return invented decode work')
    if row['has_decode'] and not rounds:
        raise ValueError('original serial decoded reply has no actual round')
    pp = cuda_finite(row['prefill_s_raw']); tg = cuda_finite(row['decode_s_raw'])
    if pp <= 0 or (tg <= 0 if row['has_decode'] else tg != 0):
        raise ValueError('invalid original serial phase duration')
    for key, seconds in (('prefill_window_ns', pp), ('decode_window_ns', tg)):
        if abs(cuda_int(row[key])-seconds*1e9) > .501:
            raise ValueError('original serial raw second/nanosecond mismatch')
    stats = row['original_stats']
    if type(stats) is not dict or cuda_int(stats['cached'], 0, count-1) != cached or stats.get('drafts') is not row['request_drafts'] or abs(cuda_finite(stats['prefill_s'])-pp) > .000050001:
        raise ValueError('original serial prefill stats mismatch')
    if row['has_decode']:
        expected_tps = (emitted-1)/tg
        if (cuda_int(stats['rounds']) != rounds or abs(cuda_finite(stats['decode_s'])-tg) > .000050001
                or abs(cuda_finite(stats['decode_tps'])-expected_tps) > .005001):
            raise ValueError('original serial decode stats mismatch')
        if mtp and (cuda_int(stats['drafted']) != drafted or cuda_int(stats['accepted']) != accepted or cuda_int(stats['min_rows']) != min(row['widths'], default=0)):
            raise ValueError('original MTP stats mismatch')
    elif any(k in stats for k in ('decode_s', 'decode_tps', 'rounds', 'drafted', 'accepted', 'min_rows')):
        raise ValueError('original first-token stats invented a decode timer')
    for key in ('prefill_to_sample_ns', 'ttft_ns', 'last_output_ns', 'end_ns'):
        cuda_int(row[key], 1)
    if not row['prefill_window_ns'] <= row['prefill_to_sample_ns'] == row['ttft_ns'] == row['token_ns'][0] <= row['last_output_ns'] == row['token_ns'][-1] <= row['end_ns'] <= timing['generation_ns']:
        raise ValueError('original serial callback timing bounds')
    if (pp+tg)*1e9 > row['end_ns']+1:
        raise ValueError('original serial phase timers exceed request wall')
    for at in row['token_ns']:
        cuda_int(at, row['ttft_ns'], row['end_ns'])
    if any(a > b for a, b in zip(row['token_ns'], row['token_ns'][1:])):
        raise ValueError('original serial callback times moved backwards')
    if not mtp and any(a >= b for a, b in zip(row['token_ns'], row['token_ns'][1:])):
        raise ValueError('original AR callbacks have duplicate times')
    if type(row['probabilities']) is not list or len(row['probabilities']) != (emitted if plan.get('logprobs') else 0):
        raise ValueError('original serial raw probability count mismatch')
    for index, observation in enumerate(row['probabilities']):
        if cuda_int(observation['position']) != count+index or cuda_int(observation['id'], 0, vocabulary-1) != row['ids'][index]:
            raise ValueError('original serial probability physical position/token mismatch')
        cuda_finite(observation['logprob'])
        if type(observation['top']) is not list or len(observation['top']) > cuda_int(plan['logprob_top']):
            raise ValueError('invalid original serial probability alternatives')
        seen = set()
        for pair in observation['top']:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError('invalid original serial top probability pair')
            token = cuda_int(pair[0], 0, vocabulary-1); cuda_finite(pair[1])
            if token in seen:
                raise ValueError('duplicate original serial probability alternative')
            seen.add(token)
    interval = row['last_output_ns']-row['ttft_ns'] if emitted > 1 else None
    if interval is not None and interval <= 0:
        raise ValueError('original serial inter-output interval is empty')
    result_row = {**row, 'full_output_budget': emitted == limit, 'fresh_prefill_tokens': count-cached,
                  'prefill_to_sample_tps': (count-cached)*1e9/row['prefill_to_sample_ns'],
                  'prefill_original_tps': (count-cached)/pp,
                  'decode_original_tps': (emitted-1)/tg if row['has_decode'] else None,
                  'inter_output_ns': interval, 'inter_output_tps': (emitted-1)*1e9/interval if interval is not None else None,
                  'inter_token_ns': [b-a for a, b in zip(row['token_ns'], row['token_ns'][1:])]}
    packed = b''.join(i.to_bytes(4, 'little') for i in inp['ids'])
    return {'plan': plan, 'input': inp, 'physical_ids_sha256': hashlib.sha256(packed).hexdigest(),
            'timing': timing, 'requests': [result_row], 'output_per_generation_wall_tps': emitted*1e9/timing['generation_ns']}


def validate_cuda_run(plan, inp, timing, request_rows, resident=False):
    if 'ple_storage' in plan:
        storage = plan['ple_storage']
        future = plan.get('future_lookups_enabled')
        if storage not in ('legacy', 'mapped-ram', 'ssd', 'mixed') or type(future) is not bool or future != (storage in ('ssd', 'mixed')):
            raise ValueError('invalid PLE storage/read-ahead selection')
        if plan.get('gdn_flow') in ('serial', 'collective') and plan.get('prefetch_schedule') != ('original-selected-prompt' if future else 'none'):
            raise ValueError('PLE storage and forecast schedule disagree')
    if plan.get('gdn_flow') == 'serial':
        return validate_cuda_serial_run(plan, inp, timing, request_rows, resident)
    if plan['event'] != 'plan' or plan['schema'] != (CUDA_RESIDENT_SCHEMA if resident else CUDA_SCHEMA) or plan['engine'] != 'lie-owned-cuda':
        raise ValueError('invalid CUDA plan identity')
    if plan['metadata_only'] is not False:
        raise ValueError('metadata-only plan is not a completed benchmark')
    users = cuda_int(plan['concurrency'], 1, 8)
    count = cuda_int(plan['prompt_tokens'], 1, 1048576)
    limit = cuda_int(plan['output_limit'], 1, 4096)
    capacity = cuda_int(plan['context'], 1, 1048576)
    collective = plan.get('gdn_flow') == 'collective'
    cuda_int(plan['chunk'], 1, capacity if collective else count)
    if count + limit > capacity or type(plan['kv_bits']) is not int or plan['kv_bits'] not in (4, 8, 16):
        raise ValueError('invalid CUDA context/KV configuration')
    for k in ('weights_bytes', 'loading_peak_device_bytes', 'loading_staging_bytes',
              'session_device_bytes', 'session_pinned_bytes', 'session_host_bytes',
              'accounted_bytes', 'memory_budget_bytes'):
        cuda_int(plan[k], 1)
    if 'io_workers' in plan or 'io_worker_stack_bytes' in plan:
        workers = cuda_int(plan['io_workers'], 1, 64)
        cuda_int(plan['io_worker_stack_bytes'], workers * 524288, workers * 524288)
    if collective:
        cuda_int(plan['collective_slots'], max(users, 5), 16)
        for key, old in (('collective_device_bytes', 'session_device_bytes'), ('collective_pinned_bytes', 'session_pinned_bytes'), ('collective_metadata_bytes', 'session_host_bytes')):
            if cuda_int(plan[key], 1) != plan[old]:
                raise ValueError('collective memory scope mismatch')
    minimum = max(plan['weights_bytes'], plan['loading_peak_device_bytes']) + plan['loading_staging_bytes'] + (1 if collective else users) * sum(plan[k] for k in ('session_device_bytes', 'session_pinned_bytes', 'session_host_bytes'))
    minimum += plan.get('io_worker_stack_bytes', 0)
    if plan['accounted_bytes'] < minimum or plan['accounted_bytes'] > plan['memory_budget_bytes']:
        raise ValueError('unadmitted CUDA memory plan')
    if type(inp['ids']) is not list or len(inp['ids']) != count:
        raise ValueError('CUDA physical input count')
    for token in inp['ids']:
        cuda_int(token, 0, 2147483647)
    packed = b''.join(i.to_bytes(4, 'little') for i in inp['ids'])
    if cuda_int(timing['status']) != 0 or timing['mode'] != 'ar' or type(timing['ignore_eos']) is not bool:
        raise ValueError('failed/unsupported CUDA run')
    if timing.get('gdn_flow', 'unspecified') != plan.get('gdn_flow', 'unspecified'):
        raise ValueError('CUDA flow identity changed')
    if timing.get('prefill_schedule', 'unspecified') != plan.get('prefill_schedule', 'unspecified'):
        raise ValueError('CUDA prompt schedule identity changed')
    if timing.get('sampling_position', 'unspecified') != plan.get('sampling_position', 'unspecified'):
        raise ValueError('CUDA sampling position identity changed')
    if timing.get('prefetch_schedule', 'unspecified') != plan.get('prefetch_schedule', 'unspecified'):
        raise ValueError('CUDA read-ahead schedule identity changed')
    share = cuda_finite(plan.get('decode_share', 0))
    if share < 0 or cuda_finite(timing.get('decode_share', 0)) != share:
        raise ValueError('CUDA decode share changed or is invalid')
    if timing.get('prefill_logits', 'unspecified') not in ('unspecified', 'last', 'each'):
        raise ValueError('invalid CUDA prefill logits policy')
    if timing.get('sampling_backend', 'host') not in ('host', 'device'):
        raise ValueError('invalid CUDA sampling backend')
    cuda_int(timing['seed'])
    cuda_int(timing['top_k'], 0, 2**32-1)
    cuda_finite(timing['temperature'])
    if not 0 <= cuda_finite(timing['top_p']) <= 1:
        raise ValueError('invalid CUDA top-p')
    for k in (('setup_ns', 'generation_ns', 'retirement_ns') if resident else ('load_ns', 'setup_ns', 'generation_ns')):
        cuda_int(timing[k], 1)
    requests = []
    for index, row in enumerate(request_rows):
        if cuda_int(row['request']) != index or cuda_int(row['prompt_tokens']) != count or cuda_int(row['outcome']) != 0:
            raise ValueError('CUDA request identity/count/outcome mismatch')
        emitted = cuda_int(row['outputs'], 0, limit)
        finish = cuda_int(row['finish'], 1, 2)
        if (finish == 2 and emitted != limit) or (finish == 1 and (emitted >= limit or timing['ignore_eos'])):
            raise ValueError('CUDA output budget/stop mismatch')
        windows = emitted - 1 if finish == 2 else emitted
        if cuda_int(row['decode_windows']) != windows or cuda_int(row['position']) != count + windows:
            raise ValueError('CUDA accepted-input frontier mismatch')
        if type(row['ids']) is not list or type(row['token_ns']) is not list or len(row['ids']) != emitted or len(row['token_ns']) != emitted:
            raise ValueError('CUDA confirmed output count')
        for token in row['ids']:
            cuda_int(token, 0, 2147483647)
        for k in ('prefill_to_sample_ns', 'ttft_ns', 'last_output_ns', 'end_ns'):
            cuda_int(row[k])
        if not 0 < row['prefill_to_sample_ns'] <= row['end_ns'] <= timing['generation_ns']:
            raise ValueError('CUDA prefill/completion timing bound')
        for at in row['token_ns']:
            cuda_int(at, 1, row['end_ns'])
        if emitted:
            if not row['prefill_to_sample_ns'] <= row['ttft_ns'] == row['token_ns'][0] <= row['last_output_ns'] == row['token_ns'][-1] <= row['end_ns']:
                raise ValueError('CUDA token timing bounds')
            if any(a >= b for a, b in zip(row['token_ns'], row['token_ns'][1:])):
                raise ValueError('CUDA token times must increase')
        elif row['ttft_ns'] or row['last_output_ns']:
            raise ValueError('CUDA empty output has token timing')
        interval = row['last_output_ns'] - row['ttft_ns'] if emitted >= 2 else None
        requests.append({**row, 'full_output_budget': emitted == limit,
                         'prefill_to_sample_tps': count * 1e9 / row['prefill_to_sample_ns'],
                         'inter_output_ns': interval,
                         'inter_output_tps': (emitted - 1) * 1e9 / interval if interval is not None else None,
                         'inter_token_ns': [b - a for a, b in zip(row['token_ns'], row['token_ns'][1:])]})
    if resident and 'load_ns' in timing:
        raise ValueError('resident loading belongs to the single loaded record')
    return {'plan': plan, 'input': inp,
            'physical_ids_sha256': hashlib.sha256(packed).hexdigest(),
            'timing': timing, 'requests': requests,
            'output_per_generation_wall_tps': sum(r['outputs'] for r in requests) * 1e9 / timing['generation_ns']}


def read_cuda_result(path):
    with Path(path).open('rb') as f:
        raw = f.read(CUDA_MAX_REPORT_BYTES + 1)
    if len(raw) > CUDA_MAX_REPORT_BYTES:
        raise ValueError('CUDA report input exceeds 128 MiB')
    try:
        rows = [json.loads(x, object_pairs_hook=cuda_object,
                           parse_constant=cuda_invalid_constant) for x in raw.splitlines()]
        if not rows or any(type(r) is not dict for r in rows):
            raise ValueError('invalid CUDA record')
        observations = []
        metadata_events = {'ple_gather_workers', 'ple_read_ahead', 'ple_mapped_gather', 'ple_ssd_gather', 'ple_mixed_gather', 'native_memory'}
        while len(rows) > 1 and rows[-2].get('event') in metadata_events:
            observation = rows.pop(-2)
            if observation.get('event') == 'native_memory' and observation.get('failed', 0) != 0:
                raise ValueError('failed native memory retirement')
            observations.insert(0, observation)
        runs = []
        resident = rows[0].get('schema') == CUDA_RESIDENT_SCHEMA
        campaign = None
        if resident:
            plan = rows[0]
            warmups = cuda_int(plan['warmups'], 0, 127)
            repetitions = cuda_int(plan['repetitions'], 1, 128 - warmups)
            if plan['state_policy'] not in ('fresh-session-per-trial', 'reusable-slot-per-user', 'shared-original-slots', 'original-serial-engine'):
                raise ValueError('unsupported resident state policy')
            if (plan['state_policy'] == 'shared-original-slots') != (plan.get('gdn_flow') == 'collective'):
                raise ValueError('collective state policy mismatch')
            if (plan['state_policy'] == 'original-serial-engine') != (plan.get('gdn_flow') == 'serial'):
                raise ValueError('original serial state policy mismatch')
            users = cuda_int(plan['concurrency'], 1, 8)
            total = warmups + repetitions
            if len(rows) != 4 + total * (users + 3) or [r.get('event') for r in rows[:3]] != ['plan', 'input', 'loaded']:
                raise ValueError('incomplete/reordered resident campaign; no partial averaging')
            loaded = rows[2]
            if cuda_int(loaded['status']) != 0:
                raise ValueError('failed resident loading')
            cuda_int(loaded['load_ns'], 1)
            cuda_int(loaded['shared_setup_ns'], 1)
            elapsed = loaded['load_ns'] + loaded['shared_setup_ns']
            settings = None
            for trial in range(total):
                offset = 3 + trial * (users + 3)
                block = rows[offset:offset + users + 3]
                if [r.get('event') for r in block] != ['trial', 'run'] + ['request'] * users + ['trial_complete']:
                    raise ValueError('incomplete/reordered resident trial')
                marker, timing = block[:2]
                if cuda_int(marker['trial']) != trial or type(marker['warmup']) is not bool or marker['warmup'] != (trial < warmups):
                    raise ValueError('resident trial/warmup mismatch')
                tail = block[-1]
                if cuda_int(tail['trial']) != trial or cuda_int(tail['exit_code']) != 0:
                    raise ValueError('failed/mismatched resident trial completion')
                run = validate_cuda_run(plan, rows[1], timing, block[2:-1], resident=True)
                # Retain the shared physical prompt once. Repeating a large
                # input in every exported trial can multiply report memory/disk.
                del run['input']
                current = {k: timing[k] for k in ('mode', 'prefill_logits', 'seed', 'temperature', 'top_k', 'top_p', 'ignore_eos')}
                current['sampling_backend'] = timing.get('sampling_backend', 'host')
                current['gdn_flow'] = timing.get('gdn_flow', 'unspecified')
                current['prefill_schedule'] = timing.get('prefill_schedule', 'unspecified')
                current['sampling_position'] = timing.get('sampling_position', 'unspecified')
                current['prefetch_schedule'] = timing.get('prefetch_schedule', 'unspecified')
                current['decode_share'] = timing.get('decode_share', 0)
                current['graphs'] = timing.get('graphs')
                current['prefix_cache'] = timing.get('prefix_cache')
                if settings is not None and current != settings:
                    raise ValueError('resident sampling/prefill settings drift')
                settings = current
                elapsed += sum(timing[k] for k in ('setup_ns', 'generation_ns', 'retirement_ns'))
                runs.append({'run': trial, 'trial': trial, 'warmup': marker['warmup'], **run})
            final = rows[-1]
            if final['event'] != 'complete' or cuda_int(final['exit_code']) != 0 or cuda_int(final['trials']) != total:
                raise ValueError('failed/incomplete resident campaign')
            cuda_int(final['campaign_ns'], elapsed)
            campaign = {**loaded, 'campaign_ns': final['campaign_ns'], 'trials': total}
        else:
            warmups = repetitions = None
            offset = 0
            while offset < len(rows):
                plan = rows[offset]
                users = cuda_int(plan['concurrency'], 1, 8)
                block = rows[offset:offset + users + 4]
                if [r.get('event') for r in block] != ['plan', 'input', 'run'] + ['request'] * users + ['complete']:
                    raise ValueError('incomplete/reordered CUDA run; no partial averaging')
                if block[-1] != {'event': 'complete', 'exit_code': 0} or type(block[-1]['exit_code']) is not int:
                    raise ValueError('failed CUDA completion')
                run = validate_cuda_run(plan, block[1], block[2], block[3:-1])
                runs.append({'run': len(runs), **run})
                if len(runs) > 128:
                    raise ValueError('CUDA report exceeds 128 runs')
                offset += users + 4
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError('invalid CUDA record fields') from exc
    result = {'identity': {'schema': CUDA_RESIDENT_SCHEMA if resident else CUDA_SCHEMA,
                          'suite': 'cuda', 'scope': CUDA_SCOPE, 'synthetic': None,
                          'repetitions': repetitions, 'warmups': warmups},
              'source': str(Path(path).resolve()), 'source_sha256': hashlib.sha256(raw).hexdigest(),
              'runs': runs, 'aggregation': 'Explicit measured trials only; fresh sessions, one weight load' if resident else 'No repeat/warmup inference or sample averaging',
              'timing_scope': 'Direct client; prefill includes sampling/readback/scheduling. Inter-output rate excludes first token. Generation-wall rate includes prefill; it is not decode throughput.'}
    result['observations'] = observations
    if any(r['plan'].get('gdn_flow') == 'serial' for r in runs):
        result['timing_scope'] += ' Original serial records also retain unrounded original prefill/decode device-sync windows, cache counts and returned/committed output scopes; arithmetic/performance qualification remains external.'
    if resident:
        result['aggregation'] = 'Explicit measured trials only; one weight load; state policy: ' + rows[0]['state_policy']
    if resident:
        result['input'] = rows[1]
        result['campaign'] = campaign
        measured = [r for r in runs if not r['warmup']]
        result['distributions'] = {
            'output_per_generation_wall_tps': distribution([r['output_per_generation_wall_tps'] for r in measured]),
            'requests': [{
                'request': peer,
                **{key: distribution([r['requests'][peer][key] for r in measured if r['requests'][peer][key] is not None and (key != 'ttft_ns' or r['requests'][peer]['outputs'])])
                   for key in (('prefill_to_sample_tps', 'inter_output_tps', 'ttft_ns', 'prefill_original_tps', 'decode_original_tps')
                               if rows[0].get('gdn_flow') == 'serial' else ('prefill_to_sample_tps', 'inter_output_tps', 'ttft_ns'))}
            } for peer in range(users)]}
    return result


def export_cuda(result, out, label, reference=None, plots=True):
    if reference is not None:
        raise ValueError('CUDA records lack checkpoint/build qualification identity; automatic performance ranking is unavailable')
    out = Path(out)
    if out.exists():
        raise ValueError('CUDA report output directory already exists; preserve prior artifacts')
    # Validate plotting availability before creating any output artifacts.
    if plots:
        from importlib.util import find_spec
        if find_spec('matplotlib') is None:
            raise ModuleNotFoundError('Plot export requires installed matplotlib; use --no-plots for JSON/CSV')
    out.mkdir(parents=True, exist_ok=False)
    summary = {'primary': result, 'reference': None, 'comparison': None, 'label': label}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    request_keys = ['request', 'prompt_tokens', 'outputs', 'full_output_budget', 'position', 'finish',
                    'decode_windows', 'prefill_to_sample_ns', 'prefill_to_sample_tps', 'ttft_ns',
                    'last_output_ns', 'end_ns', 'inter_output_ns', 'inter_output_tps']
    if any(r['plan'].get('gdn_flow') == 'serial' for r in result['runs']):
        request_keys += ['cached_tokens', 'fresh_prefill_tokens', 'has_decode', 'request_drafts', 'committed_count',
                         'internal_token_count', 'drafted', 'accepted', 'prefill_s_raw', 'decode_s_raw',
                         'prefill_original_tps', 'decode_original_tps']
    with (out / 'summary.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label', 'scope', 'run', 'context', 'chunk', 'concurrency', 'kv_bits',
                    'output_limit', 'physical_ids_sha256', 'trial', 'warmup', 'sampling_backend', *request_keys, 'output_ids', 'token_ns', 'inter_token_ns'])
        for run in result['runs']:
            plan = run['plan']
            for row in run['requests']:
                w.writerow([label, CUDA_SCOPE, run['run'], *[plan[k] for k in ('context', 'chunk', 'concurrency', 'kv_bits', 'output_limit')],
                            run['physical_ids_sha256'], run.get('trial', 'unspecified'), run.get('warmup', 'unspecified'), run['timing'].get('sampling_backend', 'host'), *[row.get(k, 'unavailable') for k in request_keys],
                            *[json.dumps(row[k]) for k in ('ids', 'token_ns', 'inter_token_ns')]])
    with (out / 'runs.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['label', 'scope', 'run', 'prompt_tokens', 'concurrency', 'accounted_bytes',
                    'memory_budget_bytes', 'load_ns', 'setup_ns', 'generation_ns', 'output_tokens',
                    'output_per_generation_wall_tps', 'seed', 'temperature', 'top_k', 'top_p', 'ignore_eos', 'prefill_logits', 'io_workers', 'io_worker_stack_bytes', 'trial', 'warmup', 'retirement_ns', 'sampling_backend'])
        for run in result['runs']:
            w.writerow([label, CUDA_SCOPE, run['run'], *[run['plan'][k] for k in ('prompt_tokens', 'concurrency', 'accounted_bytes', 'memory_budget_bytes')],
                        *[run['timing'].get(k, 'shared-campaign') for k in ('load_ns', 'setup_ns', 'generation_ns')],
                        sum(r['outputs'] for r in run['requests']), run['output_per_generation_wall_tps'],
                        *[run['timing'][k] for k in ('seed', 'temperature', 'top_k', 'top_p', 'ignore_eos')], run['timing'].get('prefill_logits', 'unspecified'),
                        run['plan'].get('io_workers', 'unspecified'), run['plan'].get('io_worker_stack_bytes', 'unspecified'),
                        run.get('trial', 'unspecified'), run.get('warmup', 'unspecified'), run['timing'].get('retirement_ns', 'unspecified'), run['timing'].get('sampling_backend', 'host')])
    if 'campaign' in result:
        with (out / 'campaign.csv').open('x', newline='') as f:
            w = csv.writer(f); w.writerow(['label', 'load_ns', 'shared_setup_ns', 'campaign_ns', 'warmups', 'repetitions', 'trials'])
            w.writerow([label, *[result['campaign'][k] for k in ('load_ns', 'shared_setup_ns', 'campaign_ns')],
                        result['identity']['warmups'], result['identity']['repetitions'], result['campaign']['trials']])
        with (out / 'distributions.csv').open('x', newline='') as f:
            w = csv.writer(f); w.writerow(['label', 'request', 'metric', 'samples', 'median', 'min', 'max', 'all'])
            groups = [('all', 'output_per_generation_wall_tps', result['distributions']['output_per_generation_wall_tps'])]
            groups += [(row['request'], key, row[key]) for row in result['distributions']['requests']
                       for key in row if key != 'request']
            for peer, key, values in groups:
                if values:
                    w.writerow([label, peer, key, len(values['all']), values['median'], values['min'], values['max'], json.dumps(values['all'])])
    if plots:
        os.environ['MPLCONFIGDIR'] = str(out / 'matplotlib-cache')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        serial_only = all(r['plan'].get('gdn_flow') == 'serial' for r in result['runs'])
        for run in result['runs']:
            name = f'{run["timing"]["mode"]} run {run["run"]}, C{run["plan"]["concurrency"]}' + (' warmup' if run.get('warmup') else '')
            x = run['plan']['prompt_tokens']
            for row in run['requests']:
                for ax, value in [(axes[0, 0], (row['prefill_original_tps'] if not row['cached_tokens'] else None) if serial_only else row['prefill_to_sample_tps']),
                                  (axes[0, 1], row['decode_original_tps'] if serial_only else row['inter_output_tps']),
                                  (axes[1, 0], row['ttft_ns'] / 1e9 if row['outputs'] else None)]:
                    if value is not None:
                        ax.scatter([x], [value], marker=('o', 's', '^', 'D', 'v', 'P', 'X', '*')[row['request']], facecolors='none', edgecolors=f'C{(run["run"] + row["request"]) % 10}', linewidths=1.4, s=55, label=name + f' request {row["request"]}')
            axes[1, 1].scatter([x], [run['output_per_generation_wall_tps']], label=name)
        labels = ['Prefill to sample tokens/s\n(includes host work)', 'Inter-output tokens/s\n(first token excluded)',
                  'Direct-client TTFT (seconds)\n(emitting requests)', 'Output tokens/s over generation wall\n(includes prefill)']
        if serial_only:
            labels[:2] = ['Fresh prefill tokens/s\n(original prefill timer, reused rows excluded)',
                          'Decode tokens/s\n(original decode timer, first token excluded)']
        for ax, ylabel in zip(axes.flat, labels):
            ax.set_xlabel('Physical prompt tokens'); ax.set_ylabel(ylabel); ax.grid(alpha=.25)
            sizes = sorted({r['plan']['prompt_tokens'] for r in result['runs']})
            if len(sizes) <= 12:
                ax.set_xticks(sizes)
            if len(result['runs']) <= 4 and sum(len(r['requests']) for r in result['runs']) <= 12 and ax.collections:
                ax.legend(fontsize=7)
        policy = 'Explicit resident trials; warmups retained, measured medians in distributions.csv' if 'campaign' in result else 'Individual observations; no inferred warmups, repeats or speedup'
        fig.suptitle(f'{label}\n{CUDA_SCOPE}\n{policy}')
        fig.savefig(out / 'benchmark.svg'); fig.savefig(out / 'benchmark.png', dpi=160); plt.close(fig)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input');parser.add_argument('--output',required=True);parser.add_argument('--label',default='LIE');parser.add_argument('--compare');parser.add_argument('--reference-label',default='Gufo reference')
    parser.add_argument('--compare-cache-build',action='store_true',help='Explicit core ON/OFF cache build comparison; keep all workload/runtime settings equal')
    parser.add_argument('--no-plots',action='store_true',help='CUDA JSON/CSV export without optional matplotlib')
    args=parser.parse_args()
    result=read_result(args.input);reference=read_result(args.compare) if args.compare else None
    if args.compare_cache_build and reference is None:parser.error('--compare-cache-build requires --compare')
    if result['identity']['suite']=='cuda':
        export_cuda(result,args.output,args.label,reference,plots=not args.no_plots)
        artifacts=['summary.json','summary.csv','runs.csv']+(['campaign.csv','distributions.csv'] if 'campaign' in result else [])+([] if args.no_plots else ['benchmark.svg','benchmark.png'])
    else:
        if args.no_plots:parser.error('--no-plots currently applies only to CUDA records')
        export(result,args.output,args.label,reference,args.reference_label,args.compare_cache_build)
        artifacts=['summary.json','summary.csv','benchmark.svg','benchmark.png']
    print(json.dumps({'output':str(Path(args.output).resolve()),'artifacts':artifacts}))

if __name__=='__main__':main()
