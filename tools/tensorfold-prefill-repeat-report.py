#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify and plot the reverse-order fresh 8K C/Python controls."""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import os

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',required=True,type=Path)
p.add_argument('--baseline',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args()
spec=importlib.util.spec_from_file_location('complete_entry_report',Path(__file__).with_name('tensorfold-c-entry-report.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
reference=json.loads((a.evidence/'reference.json').read_text())
baseline=json.loads(a.baseline.read_text())
controller=json.loads((a.evidence/'result.json').read_text())
if controller['exit_code'] or any(not controller.get(k) for k in ('gpu_free','reference_stopped','reference_configuration_preserved')):
    raise ValueError('Incomplete repeat controller')
result={'schema':'synapse-lie.tensorfold-prefill-repeat.v1',
        'scope':'Reverse Python/C order; six distinct 8192-token physical inputs per entry, 16 output tokens; fresh model prefix state, uncontrolled OS page cache',
        'baseline_sha256':hashlib.sha256(a.baseline.read_bytes()).hexdigest(),'controller':controller,
        'entries':{},'comparisons':[],'all_original_http_ids_exact':True}
rows=[]
for name in ('python','c17'):
    proof=json.loads((a.evidence/name/'result.json').read_text())
    if proof['exit_code'] or proof['container_exit_code']:raise ValueError('Incomplete repeat arm')
    header,values,groups,mismatches=m.load_entry(a.evidence/(name+'.jsonl'),reference['workloads'])
    if mismatches or len(values)!=7 or any(r['prompt_tokens']!=8192 or r['cached'] or r['outputs']!=16 for r in values if not r['warmup']):
        raise ValueError('Repeat physical geometry, prefix state or full token IDs differ')
    original=baseline['entries'][name]['header']
    keys=('source_pin','recipe_pin','source_root','vision','prefill_rows','prefill_workspace_rows',
          'depth','confidence','kv','context','slots','profile_id','profile_environment','patches','modules')
    if any(header[k]!=original[k] for k in keys):raise ValueError('Repeat engine/profile differs from full campaign')
    result['entries'][name]={'groups':m.summarize(values,groups),'all_source_and_profile_fields_equal_baseline':True,
                             'requests':len(values),'runner':proof}
    rows.extend(values)
for stage in ('prefill','occupied-context-long-output'):
    values={name:next(g for g in result['entries'][name]['groups'] if g['stage']==stage) for name in ('python','c17')}
    c=values['c17']['prefill_tps']['median'];py=values['python']['prefill_tps']['median']
    result['comparisons'].append({'stage':stage,'context':8192,'outputs':16,
                                  'c_relative_prefill_speed_percent':100*(c/py-1)})
a.output.mkdir(parents=True,exist_ok=True)
(a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
with (a.output/'requests.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
os.environ.setdefault('MPLCONFIGDIR',str(a.output/'matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
for i,name in enumerate(('python','c17')):
    groups=[g for g in result['entries'][name]['groups'] if g['stage'] in ('prefill','occupied-context-long-output')]
    groups.sort(key=lambda g:g['stage']=='occupied-context-long-output')
    ys=[g['prefill_s']['median'] for g in groups]
    ax.errorbar([x+(i-.5)*.12 for x in range(2)],ys,
                yerr=[[g['prefill_s']['median']-g['prefill_s']['min'] for g in groups],
                      [g['prefill_s']['max']-g['prefill_s']['median'] for g in groups]],
                marker='o',capsize=5,linestyle='none',label=name)
ax.set(xticks=[0,1],xticklabels=['Original summary instruction','Added long tutorial instruction'],
       ylabel='Fresh 8192-token prefill seconds',
       title='Complete TensorFold v0.6.1 — reverse-order 8K controls\nThree distinct inputs per instruction, median and observed range')
ax.grid(alpha=.25);ax.legend()
svg=a.output/'prefill.svg';fig.savefig(svg)
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
fig.savefig(a.output/'prefill.png',dpi=160);plt.close(fig)
print(json.dumps({'entries':{name:v['requests'] for name,v in result['entries'].items()},
                  'full_ids_exact':True,'comparisons':result['comparisons']}))
