#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Curate verified GPU QMM/frontier and complete-output controls; no model forward."""
from pathlib import Path
import argparse
import hashlib
import json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();read=lambda path:json.loads(path.read_text());raw=a.evidence/'raw'
v=read(a.evidence/'verification.json');post=read(a.evidence/'postflight.json');local=read(a.evidence/'local-verification.json')
assert v['exit_code']==post['exit_code']==local['exit_code']==0
assert v['archive_sha256']==post['archive_sha256']==local['archive_sha256']
for name,digest in v['files'].items():assert hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest,name
names=('native-gdn1-mid112-r1','native-frontier-trace-r1','native-gdn1-onset119-r1',
       'native-ple-onset119-r1','native-qmm-frontier-r1')
assert set(names)<=set(post['observer_artifacts_verified'])
q=read(raw/'native-qmm-policy-r1/result.json')
assert q['exit_code']==0 and len(q['arms'])==10 and all(arm['exit_code']==0 for arm in q['arms'])
assert q['production_changes']==['src/cuda_qmm_contract.c'] and q['production_files_unchanged']==178 and q['reactive_runtime_preserved']
assert 'native-qmm-policy-r1' in post['additional_qualifications_verified']
a.output.mkdir(exist_ok=False)
save=lambda name,value:(a.output/name).write_text(json.dumps(value,indent=2)+'\n')
save('policy-qualification.json',q)
observations={};thermal={};violations=[]

def collect_thermal(name):
    gpu=[];acpi=[];margins=[]
    for path in (raw/name).rglob('observations.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get('gpu_c') is not None:gpu.append(row['gpu_c'])
            if row.get('gpu_thermal_margin_c') is not None:margins.append(row['gpu_thermal_margin_c'])
            acpi.extend(item['value_c'] for item in row.get('temperatures',[]) if item.get('name')=='acpitz' and item.get('value_c') is not None)
            violations.extend(row.get('violations',[]))
    return{'gpu_peak_c':max(gpu,default=None),'acpi_peak_c':max(acpi,default=None),'minimum_gpu_firmware_margin_c':min(margins,default=None)}

keys=('exit_code','errors','capsule','position','ordinal','state_linear_layer','source_files_verified',
      'compiled_runtime_files_identical','artifacts_sha256','reused_build','qualification_attempt',
      'build_change','prompt_sha256','computed_fields_compared','exact_fields','all_fields_exact',
      'first_nonexact_hc','first_nonexact_gdn_field','first_nonexact_moe_field','first_nonexact_ple_field',
      'ple_intermediates_comparison','ple_projection_weights','ple_projection_dispatch',
      'all_ple_projection_weights_exact','ple_projection_dispatch_equal','native_matches_original_control',
      'selected_gdn_committed_frontier_comparison','preceding_frontier_trace','logits_comparison',
      'reference_stopped','reference_configuration_preserved','gpu_free')
for name in names:
    result=read(raw/name/'result.json');assert result['exit_code']==0 and all(arm['exit_code']==0 for arm in result['arms'])
    fields=read(raw/name/'activation-comparison.json')
    assert len(fields)==result['computed_fields_compared'] and sum(row['exact'] for row in fields.values())==result['exact_fields']
    assert all(row['exact'] for row in fields.values())==result['all_fields_exact']
    observations[name]={key:result.get(key) for key in keys}
    observations[name]['arms']=[{'name':arm['name'],'exit_code':arm['exit_code']} for arm in result['arms']]
    save(name+'-fields.json',fields)
    trace=raw/name/'frontier-comparison.json'
    if trace.exists():save(name+'-frontiers.json',read(trace))
    thermal[name]=collect_thermal(name)
assert not violations
fixed=observations['native-qmm-frontier-r1']
assert fixed['computed_fields_compared']==1534 and fixed['all_fields_exact'] and fixed['position']==161
assert fixed['all_ple_projection_weights_exact'] and fixed['ple_projection_dispatch_equal'] and fixed['native_matches_original_control']
assert fixed['preceding_frontier_trace']['all_fields_exact'] and fixed['preceding_frontier_trace']['fields_compared']==873
save('decode-qualification.json',observations)
thermal['native-qmm-policy-r1']=collect_thermal('native-qmm-policy-r1')
points=[]
for name in ('native-qmm-parity-prose-r1','native-qmm-parity-128k-r1'):
    thermal[name]=collect_thermal(name)
    result=read(raw/name/'result.json');assert result['exit_code']==0 and all(arm['exit_code']==0 for arm in result['arms'])
    assert result['all_full_ids_equal'] and result['reactive_runtime_preserved'] and name in post['parity_artifacts_verified']
    timing=read(raw/name/'timing-summary.json');outputs=read(raw/name/'output-comparison.json')
    assert timing['quality_qualified'] and all(w['full_ids_equal'] and w['outputs']==256 for w in outputs['witnesses'])
    save(name+'-qualification.json',result);save(name+'-timing.json',timing);save(name+'-outputs.json',outputs)
    points.append({'attempt':name,'physical_prompt_tokens':result['physical_prompt_tokens'],'output_tokens':256,
                   'temperature':result['temperature'],'context_capacity':result['context_capacity'],
                   'sampling':'device','warmups':result['warmups'],'repetitions':result['repetitions'],
                   'all_full_ids_equal':True,'medians':timing['arms']})
assert not violations
save('summary.json',{'scope':'Exact observed QMM/frontier recovery and paired complete256-output AR controls; not full modern2048-output/depth/concurrency/provider acceptance',
                     'physical_prompt_tokens':[64,131072],'context_capacity':262144,'chunk_rows':2048,'kv_bits':8,'io_workers':16,'concurrency':1,
                     'changed_production_files':['src/cuda_qmm_contract.c'],'production_files_unchanged':178,
                     'reactive_contracts_preserved':True,'reactive_speedup_established':False,'native_performance_accepted':False,
                     'first_observed_gdn1_projection_difference_position':119,'corrected_fields_exact':1534,
                     'corrected_gdn1_preceding_frontier_fields_exact':873,'points':points,'thermal':thermal,'thermal_violations':violations})
for name,value in [('verification.json',{k:value for k,value in v.items() if k!='files'}),('postflight.json',post),('local-verification.json',local)]:save(name,value)
print(json.dumps({'exit_code':0,'files_verified':len(v['files']),'observations':len(names),'complete_output_points':len(points)}))
