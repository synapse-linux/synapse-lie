# SPDX-License-Identifier: MIT
"""Publish the actual native-ABI SSM source/host/ISA preparation, not timing."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r576-ssm-q8-native-address-preparation'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
  with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

x=read(H/'ISA-audit.json')
assert x['passed'] and x['no_spills'] and not x['GPU_used']
for name,wanted in x['source_sha256'].items():assert sha(R/name)==wanted,name
commands=read(H/'commands.json')
assert [(c['label'],c['actual_exit_code']) for c in commands]==[
    ('configure',0),('build',1),('build-corrected',0),('CTest',0),('audit',0)]
peaks=[]
for name,wanted in [('build-thermal',1),('corrected-build-thermal',0)]:
  result=read(H/name/'result.json');plan=read(H/name/'plan.json')
  assert result['exit_code']==wanted
  sensors={p['path'] for p in plan['sensors'] if p['name'] in ('k10temp','coretemp')}
  peaks += [v for p,v in result['peak_c'].items() if p in sensors]
assert peaks and max(peaks)<98
archive=H/'qualified-objects.tar.zst'
members=[R/p['path'] for scope in ('objects','images') for p in x[scope].values()]
with archive.open('xb') as output,(H/'archive.log').open('xb') as log:
  child=subprocess.Popen(['zstd','-3','-T1','-q','-c'],stdin=subprocess.PIPE,stdout=output,stderr=log)
  with tarfile.open(fileobj=child.stdin,mode='w|') as tar:
    for p in members:tar.add(p,arcname=str(p.relative_to(R)),recursive=False)
  child.stdin.close();assert child.wait(timeout=60)==0
logs=list(H.glob('*.log'))+list(H.glob('*-thermal/command.log'))+list(H.glob('*-ISA.txt'))+list(H.glob('refused-*.stderr'))
(H/'logs.raw.json').write_text(json.dumps({str(p.relative_to(H)):dict(sha256=sha(p),bytes=p.stat().st_size,
    encoding='base64',data=base64.b64encode(p.read_bytes()).decode()) for p in logs},indent=2)+'\n')
resources=x['resources']
for role in ('matched-native64','global32','buffer32'):
  assert resources[role]['metadata']['.kernarg_segment_size']==160
record=dict(x,schema='synapse-lie.ssm-q8-native-address-preparation.v1',
    decision='MATCHED_FULL_NATIVE_ABI_SOURCE_HOST_ISA_QUALIFIED_GPU_PENDING',
    commands=commands,first_local_build_error='Opaque resource type cannot be initialized from nullptr; use typed constructor, prove unused construction eliminated in native control',
    first_build_failure_retained=True,local_CPU_limit_C=98,CPU_peak_C=max(peaks),
    selected_source_reference='R568 selected original SSM Q8 BM256/BN128/BK2/WM8/WN1 body',
    measured_stage_reference='R570 saved current first2K SSM153.688426ms/12.709%; full256K10.610%; not a measurement of this candidate',
    bandwidth_ceiling_measured=False,actual_device_transport_qualified=False,
    no_model_payload_read=True,no_weight_mirror=True,no_CK_dependency=True,
    retained_objects=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,
      members=[dict(path=str(p.relative_to(R)),sha256=sha(p)) for p in members]))
p=R/'docs/development/validation/qwen-ssm-q8-native-address-preparation-2026-10-29.json'
p.write_text(json.dumps(record,indent=2)+'\n');(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
table=[]
for role in ('native','matched-native64','global32','buffer32'):
  r=resources[role];m=r['metadata']
  table.append(f"| {role} | {m['.vgpr_count']} | {m['.sgpr_count']} | {m['.group_segment_fixed_size']} | {m['.private_segment_fixed_size']} | {r['ISA']['instruction_packets']} |")
text='''<!-- SPDX-License-Identifier: MIT -->
# Native SSM Q8 address variants — R576

Actual original-Q8 SSM numerical body, not the minimal R575 copy probe.
The sole axis is original weight address delivery: native pointer64,
bounded offset32/global load, bounded offset32/buffer load. No packing,
weight mirror, precision change, matrix-order change or B-staging change.
The original projection, four-tap convolution, tails and history stay intact.

All arms retain the original160byte/12argument frame. Matched native64 has
byte-identical complete device instructions to selected native. All24existing
device bodies/fullmetadata and12public host entries are exact to R568.
Seventeen existing preprocessing modes stay token-exact; eight incompatible
qualification combinations refuse. No normal default changes.

| Actual complete shader | VGPR | SGPR | LDS bytes | Scratch bytes | Static packets |
| --- | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+'''

All arms keep64WMMA packets and two K-stage CTA barrier sites, with zero
register spills. Global32 genuinely emits scalar-base/32bit lane-offset
weight reads; buffer32 emits eight128bit plus four16bit static buffer-read
sites, including first-stage/lookahead code. These are static sites, not
dynamic load counts or measured DRAM traffic. The reduced register count is
not an occupancy or speed measurement. Buffer setup remains charged.

Four normal/ASan/UBSan/LSan CTests pass: per mode192shape/alignment/arm
bindings,3840pre-enqueue refusals,384sticky failure checks and1,310,720reached
offset expressions against both checked C17 and original64bit oracles.
The initial build exits1on invalid nullptr initialization of the compiler's
opaque resource type. Its exact source/log/exit remain; corrected construction
is eliminated from nonbuffer controls, proven by full native byte equality.
Previously compiled unaffected objects are reused; no repeated accepted test.

GPU numerical/byte-alignment/FP64/graph proof and complete-operator timing
remain pending. Local GPU visibility was masked and CPU stayed below98C.
No .157 action, model run, measured gain or selected/default change occurred.
NormalR509/R520 remain; MTP stays paused. Next is one complete numerical
qualifier for the three actual paths, before any model/default admission.

[Receipt](../../../../../development/validation/qwen-ssm-q8-native-address-preparation-2026-10-29.json).
'''
(D/'SSM-Q8-NATIVE-ADDRESS-R576.md').write_text(text)
provenance={'SPDX-License-Identifier':'MIT','Gufo_pin':'f783fedb9bea2ec7de941f6da4e02f4a4596b29e','notice':'third_party/gufo-NOTICE',
    'source':'kernels/hip/qwen_flash/f16_projection_body.inc','private_entry':'tools/qualification/ssm-q8-native-address-entry.inc',
    'scope':'Original Gufo numerical body with isolated Synapse original-Q8 address delivery; no CK dependency or copied SDK implementation',
    'qualification':str(p.relative_to(R)),'qualification_sha256':sha(p),'GPU_used':False,'default_enabled':False}
(R/'third_party/gufo/qwen-ssm-q8-native-address.json').write_text(json.dumps(provenance,indent=2)+'\n')
c=H.parent/'CURRENT.json';state=read(c)
state.update(latest_completed_block='R576actual SSM native/global32/buffer32 source-host-ISA qualification;all160byteABI;220to211VGPR,zero spills;GPU pending',
    current_work='R576actual address variants compiled;complete raw-byte/full-array/FP64/graph qualifier next',
    next=record['next'],next_action=record['next'],next_available_safe_action=record['next'],
    current_goal_turn_classification='progress:committedR575andimplemented actual native-ABI SSM offset32 arms;full24native/12host equality and four CPU tests pass',
    r576=dict(receipt=str(p.relative_to(R)),sha256=sha(p),GPU_used=False))
c.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,receipt_sha256=sha(p),CPU_peak_C=max(peaks),native_VGPR=220,candidate_VGPR=211)),flush=True)
