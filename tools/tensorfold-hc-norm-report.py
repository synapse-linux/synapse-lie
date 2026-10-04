#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Curate verified HC normalization/prefill and retained decode failure evidence."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();raw=a.evidence/'raw'


def read(path):return json.loads(path.read_text())


verification=read(a.evidence/'verification.json');postflight=read(a.evidence/'postflight.json')
local=read(a.evidence/'local-verification.json')
assert verification['exit_code']==postflight['exit_code']==local['exit_code']==0
assert verification['archive_sha256']==postflight['archive_sha256']==local['archive_sha256']
for name,digest in verification['files'].items():
    assert hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest,name
names=('native-norm-order-r1','native-norm-inspect-r1','native-hc-norm-r1','native-norm-order-r2',
       'native-forward-norm-r1','original-forward-norm-r1','original-forward-norm-v061-r1',
       'native-parity-prose-r1','native-decode-logits-r1')
results={name:read(raw/name/'result.json') for name in names}
for name,result in results.items():
    assert result['exit_code']==(125 if name=='native-parity-prose-r1' else 0),name
    assert all(arm['exit_code']==0 for arm in result['arms']),name
    assert result['reference_stopped'] and result['reference_configuration_preserved'] and result['gpu_free']
old=results['native-norm-order-r1'];new=results['native-norm-order-r2']
assert old['capture_comparison']['norm-output.bf16']['exact_elements']==655359
assert all(v['exact'] for v in new['capture_comparison'].values())
assert new['sanitizer_outputs_exact'] and new['packed_weight_comparison']['exact']
assert results['native-forward-norm-r1']['exact_fields']==1070
assert results['native-forward-norm-r1']['all_fields_exact']
assert results['original-forward-norm-r1']['native_exact_fields']==1394
assert results['original-forward-norm-v061-r1']['native_exact_fields']==1297
assert results['original-forward-norm-r1']['all_native_fields_exact']
assert results['original-forward-norm-v061-r1']['all_native_fields_exact']
a.output.mkdir(exist_ok=False)


def save(name,value):
    (a.output/name).write_text(json.dumps(value,indent=2)+'\n')


save('normalization.json',{'before':old['capture_comparison'],'after':new['capture_comparison'],
                         'packed_weights':new['packed_weight_comparison'],
                         'original_reproduces_retained_capture':new['isolated_original_reproduces_full_capture'],
                         'sanitizer_outputs_exact':new['sanitizer_outputs_exact']})
save('full-forward-comparison.json',{'native_vs_retained':results['native-forward-norm-r1']['capture_comparison'],
                                   'native_vs_current_v061':results['original-forward-norm-v061-r1']['native_comparison'],
                                   'native_vs_legacy_v0363':results['original-forward-norm-r1']['native_comparison']})
save('qualification.json',{name:{key:result[key] for key in ('scope','capsule','started_ns','ended_ns','exit_code','errors','arms','lease')} for name,result in results.items()})
save('compiler-mean-fma.json',read(a.evidence.parent/'native-norm-inspect-r1/compiler-mean-fma.json'))
save('decode-logits.json',results['native-decode-logits-r1'])
native_rows=[json.loads(line) for line in (raw/'native-parity-prose-r1/native.jsonl').read_text().splitlines()]
original_rows=[json.loads(line) for line in (raw/'native-parity-prose-r1/original.jsonl').read_text().splitlines()]
n=[row for row in native_rows if row.get('event')=='request']
q=[row['requests'][0] for row in original_rows if row.get('event')=='trial']
assert len(n)==len(q)==6
assert all(len(row['ids'])==256 and row['ids']==n[0]['ids'] for row in n)
assert all(len(row['ids'])==256 and row['ids']==q[0]['ids'] for row in q)
witnesses=[]
for i,(left,right) in enumerate(zip(n,q)):
    mismatch=next((j for j,(x,y) in enumerate(zip(left['ids'],right['ids'])) if x!=y),None)
    assert mismatch==20
    witnesses.append({'trial':i,'warmup':i==0,'outputs':256,'full_ids_equal':False,'first_mismatch':mismatch})
timing={}
for backend,rows in (('native',n),('original_v061',q)):
    values=[]
    for i,row in enumerate(rows):
        delta=row['last_output_ns']-row['ttft_ns'] if backend=='native' else row['inter_output_ns']
        values.append({'trial':i,'warmup':i==0,'prefill_to_sample_ns':row['prefill_to_sample_ns'],
                       'prefill_to_sample_token_s':64e9/row['prefill_to_sample_ns'],
                       'inter_output_ns':delta,'decode_token_s':255e9/delta})
    timing[backend]={'values':values,'prefill_to_sample_median_token_s':statistics.median(row['prefill_to_sample_token_s'] for row in values[1:]),
                     'decode_median_token_s':statistics.median(row['decode_token_s'] for row in values[1:])}
save('decode-comparison.json',{'authority':'Fresh unchanged complete v0.6.1, paired trials; legacy witness is separate historical evidence',
                              'quality_qualified':False,'controller_exit_code':125,'gpu_arm_exit_codes':[0,0],
                              'current_original_ids':q[0]['ids'],'native_ids':n[0]['ids'],'paired_witnesses':witnesses,
                              'retained_legacy_comparison':read(raw/'native-parity-prose-r1/output-comparison.json'),
                              'unqualified_timing_observations':timing,
                              'timing_scope':'No performance acceptance: generated sequences differ. Short prompt rate includes dispatch/SSD/sample observation; not long-context pure prefill.'})
thermal={}
for name in names:
    rows=[json.loads(line) for path in (raw/name).rglob('observations.jsonl') for line in path.read_text().splitlines()]
    gpu=[r['gpu_c'] for r in rows if r.get('gpu_c') is not None]
    acpi=[s['value_c'] for r in rows for s in r['temperatures'] if s['name']=='acpitz' and s.get('value_c') is not None]
    margins=[r['gpu_thermal_margin_c'] for r in rows if r.get('gpu_thermal_margin_c') is not None]
    thermal[name]={'observations':len(rows),'gpu_peak_c':max(gpu,default=None),'acpi_peak_c':max(acpi,default=None),
                   'minimum_gpu_firmware_margin_c':min(margins,default=None),'violations':sum(len(r['violations']) for r in rows)}
assert not any(r['violations'] for r in thermal.values())
save('thermal.json',{'scope':'Nine current diagnostic attempts only; excludes collector default historical C-entry campaigns',
                     'attempts':thermal,'gpu_peak_c':max(v['gpu_peak_c'] for v in thermal.values() if v['gpu_peak_c'] is not None),
                     'acpi_peak_c':max(v['acpi_peak_c'] for v in thermal.values() if v['acpi_peak_c'] is not None),
                     'minimum_gpu_firmware_margin_c':min(v['minimum_gpu_firmware_margin_c'] for v in thermal.values() if v['minimum_gpu_firmware_margin_c'] is not None),'violations':0})
save('verification.json',{k:v for k,v in verification.items() if k!='files'})
save('postflight.json',postflight);save('local-verification.json',local)
summary={'scope':'RMS FMA correction and64-token AR prefill equality; decode quality/performance remain open',
         'physical_prompt_tokens':64,'output_tokens_prefill_capture':1,'context_capacity':262144,'chunk_rows':2048,'kv_bits':8,
         'native_io_workers':16,'inference_owners':1,'early_full_hc':8,'early_full_gdn':3,'later_capture_rows':1,
         'exact_native_vs_retained_fields':1070,'exact_native_vs_legacy_fields':1394,'exact_native_vs_current_fields':1297,
         'initial_logits_elements':248320,'initial_logits_bit_exact':True,'decode_first_mismatch_ordinal':20,
         'decode_output_tokens':256,'decode_quality_qualified':False,'decode_logits_rms':results['native-decode-logits-r1']['logits_comparison']['rms'],
         'native_runtime_source_files_identical':results['native-decode-logits-r1']['compiled_runtime_files_identical'],
         'production_core_provider_qualified':False,'native_mtp_vision_qualified':False,'reactive_speedup_established':False}
save('summary.json',summary)
print(json.dumps({'exit_code':0,'report_files':len(list(a.output.iterdir())),'summary':summary}),flush=True)
