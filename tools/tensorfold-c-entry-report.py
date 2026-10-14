#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare complete upstream C/Python entries against qualified HTTP token IDs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


def distribution(values):
    return {'median':statistics.median(values),'min':min(values),'max':max(values),'all':values}


def load_entry(path, cases):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if events[0]['event'] != 'loaded' or events[-1] != {'event':'complete','exit_code':0}:
        raise ValueError('Incomplete delegated entry: '+str(path))
    header = events[0]
    required = {'source_version':'v0.6.1','source_pin':'17c73e189f5e6a5304cda7ea37f086f9c49b4788',
                'vision':True,'context':262144,'slots':5,'depth':6,'confidence':.6,'kv':'int8','graphs':False,
                'c_boundary_abi':2,'prefill_rows':2048}
    if any(header.get(k) != v for k,v in required.items()):
        raise ValueError('Unexpected complete-engine profile')
    if len(events) != 2*len(cases)+2:
        raise ValueError('Incomplete workload plan')
    rows, groups, mismatches = [], [], []
    for index,case in enumerate(cases):
        begin,trial = events[2*index+1:2*index+3]
        if begin.get('event') != 'trial_begin' or begin['trial'] != index or begin['workload'] != case['label'] or begin['warmup'] != case['warmup']:
            raise ValueError('Trial identity/order differs')
        if trial.get('event') != 'trial' or not trial['draft'] or trial['concurrency'] != case['clients']:
            raise ValueError('Trial engine mode differs')
        for key in ('temperature','seed'):
            if trial[key] != case[key]:raise ValueError('Sampling differs: '+key)
        if trial['top_k'] != 20 or trial['top_p'] != .95 or len(trial['requests']) != case['clients']:
            raise ValueError('Sampling/stream count differs')
        actual_total = 0
        for stream,(row,expected) in enumerate(zip(trial['requests'],case['expected'])):
            if row['request'] != stream or len(row['ids']) != row['outputs'] or len(row['token_ns']) != row['outputs'] or row['prompt_tokens'] != expected['prompt_tokens']:
                raise ValueError('Invalid physical counts')
            if row['ids'] != expected['token_ids']:
                first = next((i for i,(x,y) in enumerate(zip(row['ids'],expected['token_ids'])) if x != y),min(len(row['ids']),len(expected['token_ids'])))
                mismatches.append({'workload':case['label'],'stream':stream,'first_output_index':first,
                                   'actual_outputs':row['outputs'],'expected_outputs':len(expected['token_ids'])})
            stats = row['upstream_stats']
            for key in ('prefill_s','decode_s'):
                if not isinstance(stats.get(key),(int,float)) or not math.isfinite(stats[key]) or stats[key]<0:
                    raise ValueError('Invalid upstream timing')
            if not stats['decode_s'] or not row['outputs'] or not 0<=stats['cached']<=row['prompt_tokens']:
                raise ValueError('Invalid completed inference statistics')
            if case['original_stage'] in ('prefill','occupied-context-long-output') and stats['cached']:
                raise ValueError('Fresh context workload unexpectedly reused KV state')
            value = {'entry':path.stem,'workload':case['label'],'stage':case['original_stage'],
                     'trial':case['original_trial'],'clients':case['clients'],'stream':stream,'warmup':case['warmup'],
                     'prompt_tokens':row['prompt_tokens'],'cached':stats['cached'],'outputs':row['outputs'],
                     'prefill_s':stats['prefill_s'],'decode_s':stats['decode_s'],
                     'prefill_tps':(row['prompt_tokens']-stats['cached'])/stats['prefill_s'] if stats['prefill_s'] else None,
                     'decode_tps':row['outputs']/stats['decode_s'],'first_sample_s':row['prefill_to_sample_ns']/1e9,
                     'request_wall_s':row['wall_ns']/1e9,'group_wall_s':trial['wall_ns']/1e9,
                     'rounds':stats.get('rounds'),'drafted':stats.get('drafted'),'accepted':stats.get('accepted'),
                     'ids_sha256':hashlib.sha256(json.dumps(row['ids'],separators=(',',':')).encode()).hexdigest(),
                     'exact_http_ids':row['ids']==expected['token_ids']}
            rows.append(value);actual_total += row['outputs']
        groups.append({'workload':case['label'],'stage':case['original_stage'],'trial':case['original_trial'],
                       'clients':case['clients'],'context':case['expected'][0]['prompt_tokens'],
                       'warmup':case['warmup'],'group_wall_s':trial['wall_ns']/1e9,
                       'aggregate_tps':actual_total*1e9/trial['wall_ns']})
    return header,rows,groups,mismatches


def summarize(rows, groups):
    keys = sorted({(r['stage'],r['clients'],r['prompt_tokens'] if r['stage'] in ('prefill','occupied-context-long-output') else None) for r in rows if not r['warmup']})
    output = []
    for stage,clients,context in keys:
        selected = [r for r in rows if r['stage']==stage and r['clients']==clients and (context is None or r['prompt_tokens']==context)]
        selected_groups = [g for g in groups if g['stage']==stage and g['clients']==clients and (context is None or g['context']==context)]
        item = {'stage':stage,'clients':clients,'context':context,'requests':len(selected),'trials':len(selected_groups)}
        for key in ('prefill_s','prefill_tps','decode_s','decode_tps','outputs','cached','first_sample_s','request_wall_s'):
            values = [r[key] for r in selected if r.get(key) is not None]
            item[key] = distribution(values) if values else None
        item['aggregate_tps'] = distribution([g['aggregate_tps'] for g in selected_groups])
        drafted = sum(r.get('drafted') or 0 for r in selected)
        accepted = sum(r.get('accepted') or 0 for r in selected)
        item.update(drafted=drafted,accepted=accepted,acceptance=accepted/drafted if drafted else None)
        output.append(item)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True,type=Path)
    p.add_argument('--evidence',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    reference = json.loads(a.reference.read_text())
    result = {'schema':'synapse-lie.tensorfold-c-entry-comparison.v1',
              'scope':'Complete unmodified upstream v0.6.1 plus official patch delegated through C17; not a native C17 model port or production reactive ABI',
              'definitions':{'prefill_tps':'(physical prompt tokens - engine prefix hits) / upstream prefill_s',
                             'decode_tps':'actual completed tokens / upstream decode_s, including reasoning and EOS',
                             'aggregate_tps':'sum actual completion tokens / group wall seconds; includes prefill',
                             'first_sample_s':'time from engine request entry to first token-ID callback; distinct from HTTP-visible TTFT',
                             'idle':'external bounded cooling, excluded from group and request times'},
              'reference_sha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),'entries':{},'mismatches':[]}
    a.output.mkdir(parents=True,exist_ok=True)
    all_rows = []
    for phase in ('cpu','gpu'):
        receipt = json.loads((a.evidence/(phase+'-result.json')).read_text())
        if receipt['exit_code'] or not all(receipt.get(k) for k in ('reference_stopped','reference_configuration_preserved','gpu_free')):
            raise ValueError('Missing qualification/retirement receipt: '+phase)
        result[phase] = receipt
    for entry in ('c17','python'):
        proof = json.loads((a.evidence/entry/'result.json').read_text())
        if proof['exit_code'] or proof['container_exit_code']:
            raise ValueError('Incomplete model arm')
        header,rows,groups,mismatches = load_entry(a.evidence/(entry+'.jsonl'),reference['workloads'])
        result['mismatches'].extend(dict(m,entry=entry) for m in mismatches)
        samples = [json.loads(line) for line in (a.evidence/entry/'observations.jsonl').read_text().splitlines()]
        thermal = {'samples':len(samples),'gpu_max_c':max(r['gpu_c'] for r in samples if r.get('gpu_c') is not None),
                   'gpu_min_headroom_c':min(r['gpu_thermal_margin_c'] for r in samples if r.get('gpu_thermal_margin_c') is not None),
                   'acpi_max_c':max(t['value_c'] for r in samples for t in r.get('temperatures',[]) if t['name']=='acpitz'),
                   'violations':sum(bool(r.get('violations')) for r in samples)}
        result['entries'][entry] = {'header':header,'requests':len(rows),'group_trials':len(groups),
                                    'jsonl_sha256':hashlib.sha256((a.evidence/(entry+'.jsonl')).read_bytes()).hexdigest(),
                                    'groups':summarize(rows,groups),'thermal':thermal,'runner':proof}
        all_rows.extend(rows)
    headers = [result['entries'][entry]['header'] for entry in ('c17','python')]
    same = {key:headers[0][key]==headers[1][key] for key in
            ('source_pin','recipe_pin','source_root','vision','prefill_rows','prefill_workspace_rows',
             'depth','confidence','kv','context','slots','profile_id','profile_environment','patches','modules')}
    if not all(same.values()):
        raise ValueError('Matched entries differ in source/profile: '+','.join(key for key,value in same.items() if not value))
    result['identical_source_and_profile'] = same
    result['all_http_ids_exact'] = not result['mismatches']
    fields = list(all_rows[0])
    with (a.output/'requests.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(all_rows)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(a.output/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for stage,name,xkey,xscale,metrics,ylabels in [
        ('prefill','prefill','context',1024,('prefill_tps','first_sample_s'),('Fresh prefill tokens/s','First sample seconds')),
        ('occupied-context-long-output','occupied-context','context',1024,('prefill_tps','decode_tps'),('Fresh prefill tokens/s','Decode tokens/s')),
        ('decode-prose','prose','clients',1,('decode_tps','aggregate_tps'),('Per-stream decode tokens/s','Aggregate completion tokens/s')),
        ('decode-code','code','clients',1,('decode_tps','aggregate_tps'),('Per-stream decode tokens/s','Aggregate completion tokens/s'))]:
        fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for entry,data in result['entries'].items():
            groups = [g for g in data['groups'] if g['stage']==stage]
            for ax,metric in zip(axes,metrics):
                xs = [g[xkey]/xscale for g in groups];ys = [g[metric]['median'] for g in groups]
                ax.errorbar(xs,ys,yerr=[[g[metric]['median']-g[metric]['min'] for g in groups],
                                      [g[metric]['max']-g[metric]['median'] for g in groups]],marker='o',capsize=3,label=entry)
        for ax,ylabel in zip(axes,ylabels):
            ax.set(xlabel='Physical prompt tokens (Ki)' if xkey=='context' else 'Concurrent requests',ylabel=ylabel)
            ax.grid(alpha=.25);ax.legend()
        fig.suptitle('Complete TensorFold v0.6.1 — C17 entry versus direct Python\nSame physical prompts, int8 KV, SSD PLE, MTP6, vision on; median and observed range')
        svg = a.output/(name+'.svg');fig.savefig(svg)
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
        fig.savefig(a.output/(name+'.png'),dpi=160);plt.close(fig)
    print(json.dumps({'entries':{k:v['requests'] for k,v in result['entries'].items()},
                      'exact_http_ids':result['all_http_ids_exact'],'mismatches':result['mismatches']}))
    raise SystemExit(0 if result['all_http_ids_exact'] else 1)


if __name__ == '__main__':
    main()
