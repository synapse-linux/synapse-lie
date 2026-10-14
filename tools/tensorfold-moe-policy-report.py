#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Curate verified saved GPU MoE dispatch evidence; no CPU model forward."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import struct

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();raw=a.evidence/'raw'
read=lambda path:json.loads(path.read_text())
verification=read(a.evidence/'verification.json')
postflight=read(a.evidence/'postflight.json')
local=read(a.evidence/'local-verification.json')
assert verification['exit_code']==postflight['exit_code']==local['exit_code']==0
assert verification['archive_sha256']==postflight['archive_sha256']==local['archive_sha256']
for name,digest in verification['files'].items():
    assert hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest,name
names=['native-moe-decode-r1','native-moe-policy-r1','native-moe-policy-r2','native-moe-decode-r2']
if (raw/'native-moe-parity-prose-r1/result.json').exists():names.append('native-moe-parity-prose-r1')
results={name:read(raw/name/'result.json') for name in names}
assert results['native-moe-decode-r1']['exit_code']==125
assert [v['exit_code'] for v in results['native-moe-decode-r1']['arms']]==[0,0,1]
assert results['native-moe-policy-r1']['exit_code']==125
assert results['native-moe-policy-r1']['arms'][0]['exit_code']==2
assert results['native-moe-policy-r2']['exit_code']==0
assert len(results['native-moe-policy-r2']['arms'])==7
assert all(v['exit_code']==0 for v in results['native-moe-policy-r2']['arms'])
assert results['native-moe-decode-r2']['exit_code']==0
a.output.mkdir(exist_ok=False)


def save(name,value):
    (a.output/name).write_text(json.dumps(value,indent=2)+'\n')


old=raw/'native-moe-decode-r1';fields={}
for name in ('x.bf16','logits.f32','picks.i32','weights.f32','act.bf16'):
    x=(old/'native-activations'/('moe-000-'+name)).read_bytes()
    y=(old/'original-activations'/('moe-000-'+name)).read_bytes()
    assert len(x)==len(y)
    width=2 if name.endswith('.bf16') else 4
    fields[name]={'elements':len(x)//width,'exact_elements':sum(x[i:i+width]==y[i:i+width] for i in range(0,len(x),width)),
                  'exact':x==y,'native_sha256':hashlib.sha256(x).hexdigest(),'original_sha256':hashlib.sha256(y).hexdigest()}
    if name.endswith('.i32'):
        fields[name]['native_picks']=[v[0] for v in struct.iter_unpack('<i',x)]
        fields[name]['original_picks']=[v[0] for v in struct.iter_unpack('<i',y)]
xraw=(old/'native-activations/moe-000-y.f32').read_bytes()
yraw=(old/'original-activations/moe-000-y.bf16').read_bytes()
assert len(xraw)==2*len(yraw)
x=[v[0] for v in struct.iter_unpack('<f',xraw)]
y=[struct.unpack('<f',struct.pack('<I',v[0]<<16))[0] for v in struct.iter_unpack('<H',yraw)]
assert all(math.isfinite(v) for v in x+y)
delta=[abs(left-right) for left,right in zip(x,y)]
save('equal-input-diagnosis.json',{'scope':'Partial original capture from preserved observer failure; saved GPU outputs only',
    'failed_controller_exit':125,'arm_exits':[0,0,1],'fields':fields,
    'pair_output':{'native_dtype':'f32','original_dtype':'bf16','elements':len(x),'max_abs':max(delta),
                   'rms':math.sqrt(math.fsum(v*v for v in delta)/len(delta)),
                   'native_sha256':hashlib.sha256(xraw).hexdigest(),'original_sha256':hashlib.sha256(yraw).hexdigest()}})
save('qualification.json',results)
decode=results['native-moe-decode-r2']
save('first-decode-comparison.json',read(raw/'native-moe-decode-r2/activation-comparison.json'))
save('first-decode-summary.json',{key:decode.get(key) for key in
     ('exit_code','position','ordinal','output_ids','counts','moe_dispatch','computed_fields_compared',
      'exact_fields','all_fields_exact','first_nonexact_moe_field','first_nonexact_hc','moe_comparison',
      'logits_comparison','retained_decode_changed_fields','historical_decode_comparison_scope')})
gpu_cases={}
for name in ('guards','guards-memcheck','guards-initcheck'):
    lines=(raw/'native-moe-policy-r2'/name/'command.log').read_text().splitlines()
    rows=[json.loads(line) for line in lines if line.startswith('{')]
    cases=[v for v in rows if v.get('scope')=='uninitialized-linear-attention-chain']
    assert len(cases)==24
    assert {(v['prefill'],v['expert_prefill']) for v in cases}=={(0,0),(0,1),(1,0),(1,1)}
    gpu_cases[name]=cases
save('mixed-mode-gpu-guards.json',gpu_cases)
thermal={};violations=[]
for name in names:
    gpu=[];acpi=[];margins=[]
    for path in (raw/name).glob('*/observations.jsonl'):
        for line in path.read_text().splitlines():
            v=json.loads(line)
            if v.get('gpu_c') is not None:gpu.append(v['gpu_c'])
            if v.get('gpu_thermal_margin_c') is not None:margins.append(v['gpu_thermal_margin_c'])
            for item in v.get('temperatures',[]):
                if item.get('name')=='acpitz' and item.get('value_c') is not None:acpi.append(item['value_c'])
            violations.extend(v.get('violations',[]))
    thermal[name]={'gpu_peak_c':max(gpu,default=None),'acpi_peak_c':max(acpi,default=None),
                   'minimum_gpu_firmware_margin_c':min(margins,default=None)}
assert not violations
summary={'scope':'Independent native expert dispatch; CPU fixtures separate from GPU numeric captures and complete output/performance',
         'first_decode_all_fields_exact':decode['all_fields_exact'],'cpu_tests_per_mode':8,'cpu_modes':['Debug','ASan/UBSan','Release'],
         'gpu_guard_cases_per_arm':24,'thermal':thermal,'thermal_violations':violations,
         'reference_stopped':True,'reactive_contracts_preserved':True,'native_batching_and_production_provider_qualified':False}
if 'native-moe-parity-prose-r1' in results:
    parity=results['native-moe-parity-prose-r1']
    summary.update(full_output_witnesses=parity.get('full_output_witnesses'),all_full_ids_equal=parity.get('all_full_ids_equal'),
                   full_output_controller_exit=parity['exit_code'])
    save('output-comparison.json',read(raw/'native-moe-parity-prose-r1/output-comparison.json'))
    save('timing-summary.json',read(raw/'native-moe-parity-prose-r1/timing-summary.json'))
for value in results.values():
    assert value['reference_stopped'] and value['reference_configuration_preserved'] and value['gpu_free']
save('summary.json',summary)
for name,value in [('verification.json',{k:v for k,v in verification.items() if k!='files'}),('postflight.json',postflight),('local-verification.json',local)]:save(name,value)
print(json.dumps({'exit_code':0,'files_verified':len(verification['files']),'summary':summary}),flush=True)
