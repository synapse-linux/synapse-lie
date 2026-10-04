#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Curate verified selected-decode GPU observations; no model forward or timing acceptance."""
from pathlib import Path
import argparse
import hashlib
import json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
read=lambda path:json.loads(path.read_text())
raw=a.evidence/'raw'
verification=read(a.evidence/'verification.json')
postflight=read(a.evidence/'postflight.json')
local=read(a.evidence/'local-verification.json')
assert verification['exit_code']==postflight['exit_code']==local['exit_code']==0
assert verification['archive_sha256']==postflight['archive_sha256']==local['archive_sha256']
for name,digest in verification['files'].items():
    assert hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest,name
names=('native-decode-followup-r2','native-decode-late-r1','native-gdn1-state-r1',
       'native-gdn1-first-r1','native-gdn1-second-r1')
assert set(names)<=set(postflight['observer_artifacts_verified'])
a.output.mkdir(exist_ok=False)


def save(name,value):
    (a.output/name).write_text(json.dumps(value,indent=2)+'\n')


qualifications={};observations=[];thermal={};violations=[]
keys=('exit_code','errors','started_ns','ended_ns','capsule','scope','position','ordinal',
      'state_linear_layer','source_files_verified','compiled_runtime_files_identical',
      'artifacts_sha256','reused_build','build_change','counts','original_state_frontier',
      'retained_jsonl_sha256','prompt_sha256','captured_prefixes_reproduce_current_controls',
      'all_retained_first_decode_fields_preserved','computed_fields_compared','exact_fields',
      'all_fields_exact','first_nonexact_gdn_field','first_nonexact_hc','first_nonexact_moe_field',
      'logits_comparison','reference_stopped','reference_configuration_preserved','gpu_free')
for name in names:
    result=read(raw/name/'result.json')
    assert result['exit_code']==0 and all(arm['exit_code']==0 for arm in result['arms']),name
    assert result['computed_fields_compared']==1513 and result['compiled_runtime_files_identical']==179
    assert result['captured_prefixes_reproduce_current_controls']
    assert result['reference_stopped'] and result['reference_configuration_preserved'] and result['gpu_free']
    fields=read(raw/name/'activation-comparison.json')
    assert len(fields)==1513 and sum(v['exact'] for v in fields.values())==result['exact_fields']
    assert all(v['exact'] for v in fields.values())==result['all_fields_exact']
    save(name+'-fields.json',fields)
    frontier=result.get('selected_gdn_committed_frontier_comparison',result.get('first_gdn_committed_frontier_comparison'))
    assert frontier is not None and len(frontier)==6
    qualifications[name]={key:result.get(key) for key in keys}
    qualifications[name]['arms']=[{'name':arm['name'],'exit_code':arm['exit_code']} for arm in result['arms']]
    qualifications[name]['committed_frontier_comparison']=frontier
    state_name=next(k for k in frontier if k.endswith('-state-in.f32'))
    state=frontier[state_name]
    observations.append({'attempt':name,'position':result['position'],'decode_step':result['position']-64,
                         'linear_layer':int(state_name.split('-')[1]),'exact_fields':result['exact_fields'],
                         'computed_fields':1513,'all_fields_exact':result['all_fields_exact'],
                         'state_elements':state['elements'],'state_exact_elements':state['exact_elements'],
                         'state_exact':state['exact'],'state_max_abs':state.get('max_abs',0),
                         'state_rms':state.get('rms',0),'logits_exact':result['logits_comparison']['exact'],
                         'logits_rms':result['logits_comparison'].get('rms',0),
                         'first_nonexact_gdn_field':result.get('first_nonexact_gdn_field')})
    gpu=[];acpi=[];margins=[]
    for path in (raw/name).glob('*/observations.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get('gpu_c') is not None:gpu.append(row['gpu_c'])
            if row.get('gpu_thermal_margin_c') is not None:margins.append(row['gpu_thermal_margin_c'])
            acpi.extend(item['value_c'] for item in row.get('temperatures',[])
                        if item.get('name')=='acpitz' and item.get('value_c') is not None)
            violations.extend(row.get('violations',[]))
    thermal[name]={'gpu_peak_c':max(gpu,default=None),'acpi_peak_c':max(acpi,default=None),
                   'minimum_gpu_firmware_margin_c':min(margins,default=None)}
assert not violations
control=read(raw/'native-moe-parity-prose-r1/result.json')
assert control['exit_code']==125 and [arm['exit_code'] for arm in control['arms']]==[0,0]
output_control=read(raw/'native-moe-parity-prose-r1/output-comparison.json')
native_witnesses=[row for row in output_control['witnesses'] if row['backend']=='native']
assert len(native_witnesses)==6 and all(row['outputs']==256 and not row['full_ids_equal'] and row['first_mismatch']==97 for row in native_witnesses)
save('qualification.json',qualifications)
save('summary.json',{'scope':'Saved read-only GPU observations of selected AR decode and committed recurrent state; not whole-output or performance acceptance',
                    'physical_prompt_tokens':64,'capacity_tokens':262144,'prefill_rows':2048,'kv_bits':8,
                    'concurrency':1,'io_workers':16,'temperature':1,'top_k':20,'top_p':0.95,'seed':1234,
                    'sampling':'host','observations':sorted(observations,key=lambda row:(row['linear_layer'],row['position'])),
                    'complete_output_quality_controller_exit':125,'complete_output_first_mismatch_ordinal':97,
                    'production_runtime_files_unchanged':179,'reactive_contracts_preserved':True,
                    'reactive_speedup_established':False,'native_performance_accepted':False,
                    'thermal':thermal,'thermal_violations':violations})
for name,value in [('verification.json',{k:v for k,v in verification.items() if k!='files'}),
                   ('postflight.json',postflight),('local-verification.json',local)]:save(name,value)
print(json.dumps({'exit_code':0,'files_verified':len(verification['files']),'attempts':len(names)}),flush=True)
