#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Report original-weight C demand qualification and matched numerical arms."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', required=True, type=Path)
    p.add_argument('--cpu', required=True, type=Path)
    p.add_argument('--followup', type=Path)
    p.add_argument('--followup-cpu', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if bool(a.followup) != bool(a.followup_cpu):
        p.error('Provide both follow-up GPU and CPU evidence directories')
    spec = importlib.util.spec_from_file_location('complete_entry_report', Path(__file__).with_name('tensorfold-c-entry-report.py'))
    base = importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    result = {'schema':'synapse-lie.tensorfold-reactive-comparison.v1',
              'scope':'Complete original numerical path behind C17 flow/round demand; whole-batch admission; no owned C17 forward or production HTTP/core-job provider',
              'definitions':{'prefill_tps':'fresh physical prompt tokens / upstream prefill_s',
                             'decode_tps':'actual completed tokens / upstream decode_s, including reasoning and EOS',
                             'aggregate_tps':'sum actual completion tokens / group wall seconds, including prefill and dispatch',
                             'dispatched_steps':'C admission/round dispatch gates, not CUDA kernels or upstream decode rounds',
                             'first_sample_s':'engine entry to C consumer confirmed-token observation; distinct from HTTP visible TTFT',
                             'zero_demand':'250 ms without initial credits, including before numerical admission; counters checked before grant',
                             'idle':'bounded external cooling excluded from request/group timings'},
              'entries':{},'mismatches':[]}
    receipt = json.loads((a.evidence/'result.json').read_text())
    cpu = json.loads((a.cpu/'result.json').read_text())
    for name,value in [('gpu',receipt),('cpu',cpu)]:
        if value['exit_code'] or not all(value.get(k) for k in ('reference_stopped','reference_configuration_preserved','gpu_free')):
            raise ValueError('Missing completed qualification/retirement receipt: '+name)
        result[name] = value
    if len(cpu['arms']) != 3 or any(v['exit_code'] for v in cpu['arms']):
        raise ValueError('Incomplete native CPU modes')
    references = {name:json.loads((a.evidence/(name+'-reference.json')).read_text()) for name in ('main','demand')}
    result['reference_sha256'] = {name:digest(a.evidence/(name+'-reference.json')) for name in references}
    a.output.mkdir(parents=True,exist_ok=True)
    all_rows = [];headers = {}
    for entry in ('zero-demand','partial-demand','reactive','control'):
        proof = json.loads((a.evidence/entry/'result.json').read_text())
        if proof['exit_code'] or proof['container_exit_code']:
            raise ValueError('Incomplete original-weight arm: '+entry)
        cases = references['main' if entry in ('reactive','control') else 'demand']['workloads']
        path = a.evidence/(entry+'.jsonl')
        header,rows,groups,mismatches = base.load_entry(path,cases)
        headers[entry] = header
        events = [json.loads(line) for line in path.read_text().splitlines()]
        original = [row for event in events if event['event']=='trial' for row in event['requests']]
        for row,value in zip(rows,original):
            core = value.get('reactive_core')
            if entry != 'control':
                if not core or core['confirmed_tokens'] != value['outputs'] or core['published_tokens'] != value['outputs'] or core['staged_tokens'] or core['in_flight']:
                    raise ValueError('Confirmed output or numerical span did not retire')
                if core['quantum'] != 8 or core['storage_bytes'] != 440:
                    raise ValueError('Unexpected C17 bounded window geometry')
                if entry == 'zero-demand' and (core['pregrant_dispatches'] != 0 or core['initial_credit'] != 0 or core['hold_ms'] != 250):
                    raise ValueError('Numerical work dispatched without demand')
                if entry == 'partial-demand' and (core['initial_credit'] != 1 or core['hold_ms']):
                    raise ValueError('Partial demand control geometry differs')
                if entry == 'reactive' and (core['initial_credit'] != 8 or core['hold_ms']):
                    raise ValueError('Performance arm artificially withholds demand')
            for key in ('dispatched_steps','empty_steps','confirmed_tokens','published_tokens','staged_tokens','in_flight','quantum','initial_credit','hold_ms','pregrant_dispatches'):
                row[key] = core.get(key) if core else None
        result['mismatches'].extend(dict(m,entry=entry) for m in mismatches)
        samples = [json.loads(line) for line in (a.evidence/entry/'observations.jsonl').read_text().splitlines()]
        thermal = {'samples':len(samples),
                   'gpu_max_c':max(r['gpu_c'] for r in samples if r.get('gpu_c') is not None),
                   'gpu_min_headroom_c':min(r['gpu_thermal_margin_c'] for r in samples if r.get('gpu_thermal_margin_c') is not None),
                   'acpi_max_c':max(t['value_c'] for r in samples for t in r.get('temperatures',[]) if t['name']=='acpitz'),
                   'violations':sum(bool(r.get('violations')) for r in samples)}
        if thermal['violations']:raise ValueError('Thermal policy violations occurred')
        result['entries'][entry] = {'header':header,'requests':len(rows),'groups':base.summarize(rows,groups),
                                    'group_trials':len(groups),'jsonl_sha256':digest(path),'thermal':thermal,
                                    'runner':proof,'id_witness':'full' if entry in ('reactive','control') else 'prefix',
                                    'zero_pregrant_dispatches':all(r['pregrant_dispatches']==0 for r in rows) if entry=='zero-demand' else None}
        all_rows.extend(rows)
    identity_keys = ('source_pin','recipe_pin','source_root','vision','prefill_rows','prefill_workspace_rows',
                     'depth','confidence','kv','context','slots','profile_id','profile_environment','patches','modules')
    result['identical_source_and_profile'] = {key:len({json.dumps(h[key],sort_keys=True) for h in headers.values()})==1 for key in identity_keys}
    if not all(result['identical_source_and_profile'].values()):
        raise ValueError('Numerical source or profile changed between arms')
    for entry in ('zero-demand','partial-demand','reactive'):
        identity = headers[entry]['reactive_core']['library']
        if identity['sha256'] != receipt['bridge_sha256']:
            raise ValueError('C17 shared bridge identity differs')
    watch_path = a.evidence/'thread-watch-r2-result.json'
    if watch_path.exists():
        watch = json.loads(watch_path.read_text())
        samples = [json.loads(line) for line in (a.evidence/'thread-watch-r2-threads.jsonl').read_text().splitlines()]
        if not watch.get('ended_ns'):
            raise ValueError('Linux task observer has not retired')
        if not watch['exit_code'] and watch.get('samples') != len(samples):
            raise ValueError('Linux task observation receipt differs')
        for row in samples:
            if row['arm'] not in ('control','reactive') or row['threads'] <= 0:
                raise ValueError('Invalid recorded Linux task sample')
        result['threads'] = {
            'receipt':watch,'samples':samples,
            'scope':'Total Linux tasks of the recorded owned container process; includes external idle and inference, CUDA/library/SSD tasks and request callers; not an active GPU worker count',
            'numerical_workers':1,'c_flow_threads':0,
            'request_callers':'Concurrency 1/2/4; the reactive C1 arm uses one request caller beside the C consumer; original C1 uses the main thread',
            'late_attachment':'Reactive C1/C2 windows were already over when the corrected observer attached; absence of samples is not a zero-thread result'}
    if a.followup:
        followup = json.loads((a.followup/'result.json').read_text())
        followup_cpu = json.loads((a.followup_cpu/'result.json').read_text())
        for name,value in [('followup_gpu',followup),('followup_cpu',followup_cpu)]:
            if value['exit_code'] or not all(value.get(k) for k in ('reference_stopped','reference_configuration_preserved','gpu_free')):
                raise ValueError('Missing completed follow-up receipt: '+name)
        if len(followup_cpu['arms']) != 3 or any(v['exit_code'] for v in followup_cpu['arms']):
            raise ValueError('Incomplete follow-up native CPU modes')
        if followup['reactive_capsule'] != followup_cpu['capsule'] or any(followup[k] != followup_cpu[k] for k in ('binary_sha256','bridge_sha256')):
            raise ValueError('Follow-up executable or bridge differs from CPU qualification')
        proof = json.loads((a.followup/'reactive/result.json').read_text())
        if proof['exit_code'] or proof['container_exit_code']:
            raise ValueError('Incomplete original-weight follow-up arm')
        ref_path = a.followup/'main-reference.json'
        cases = json.loads(ref_path.read_text())['workloads']
        header,rows,groups,mismatches = base.load_entry(a.followup/'reactive.jsonl',cases)
        if len(cases) != 10 or len(rows) != 10 or mismatches:
            raise ValueError('Follow-up full-ID witness geometry differs')
        if any(header[k] != headers['reactive'][k] for k in identity_keys):
            raise ValueError('Follow-up numerical source or profile changed')
        events = [json.loads(line) for line in (a.followup/'reactive.jsonl').read_text().splitlines()]
        for event in events:
            if event['event'] != 'trial':continue
            for row in event['requests']:
                core = row['reactive_core']
                if core['staged_tokens'] or core['in_flight'] or core['confirmed_tokens'] != row['outputs'] or core['published_tokens'] != row['outputs']:
                    raise ValueError('Follow-up confirmed window did not retire')
                if core['quantum'] != 8 or core['initial_credit'] != 8 or core['hold_ms']:
                    raise ValueError('Follow-up demand geometry differs')
        result['followup'] = {
            'scope':'Error retirement and CLI help corrections; focused full-ID controls, not a second paired performance campaign',
            'gpu':followup,'cpu':followup_cpu,'runner':proof,'header':header,
            'requests':len(rows),'group_trials':len(groups),'all_ids_exact':True,
            'reference_sha256':digest(ref_path),'jsonl_sha256':digest(a.followup/'reactive.jsonl')}
    result['all_ids_exact'] = not result['mismatches']
    with (a.output/'requests.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(all_rows)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR',str(a.output/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for stage,name,xkey,xscale,metrics,ylabels in [
        ('prefill','prefill','context',1024,('prefill_tps','first_sample_s'),('Fresh prefill tokens/s','First confirmed sample seconds')),
        ('occupied-context-long-output','occupied-context','context',1024,('prefill_tps','decode_tps'),('Fresh prefill tokens/s','Decode tokens/s')),
        ('decode-prose','prose','clients',1,('decode_tps','aggregate_tps'),('Per-stream decode tokens/s','Aggregate completion tokens/s')),
        ('decode-code','code','clients',1,('decode_tps','aggregate_tps'),('Per-stream decode tokens/s','Aggregate completion tokens/s'))]:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for entry in ('control','reactive'):
            groups=[g for g in result['entries'][entry]['groups'] if g['stage']==stage]
            for ax,metric in zip(axes,metrics):
                xs=[g[xkey]/xscale for g in groups];ys=[g[metric]['median'] for g in groups]
                ax.errorbar(xs,ys,yerr=[[g[metric]['median']-g[metric]['min'] for g in groups],
                                      [g[metric]['max']-g[metric]['median'] for g in groups]],marker='o',capsize=3,label=entry)
        for ax,ylabel in zip(axes,ylabels):
            ax.set(xlabel='Physical prompt tokens (Ki)' if xkey=='context' else 'Concurrent requests',ylabel=ylabel)
            ax.set_xticks(xs)
            ax.grid(alpha=.25);ax.legend()
        fig.suptitle('Complete TensorFold v0.6.1 — original C entry and shared C17 demand\nSame numerical source, physical prompts, int8 KV, MTP6; median and observed range')
        svg=a.output/(name+'.svg');fig.savefig(svg)
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
        fig.savefig(a.output/(name+'.png'),dpi=160);plt.close(fig)
    print(json.dumps({'exact_ids':result['all_ids_exact'],'requests':{k:v['requests'] for k,v in result['entries'].items()},'mismatches':result['mismatches']}))
    raise SystemExit(0 if result['all_ids_exact'] else 1)


if __name__ == '__main__':
    main()
