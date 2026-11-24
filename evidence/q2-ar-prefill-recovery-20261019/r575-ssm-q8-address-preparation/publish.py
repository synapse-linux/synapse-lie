# SPDX-License-Identifier: MIT
"""Retain the compiler/offset gate and its exact initial ABI-checker failure."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=read(H/'result.json');assert d['passed']and not d['GPU_used']
for n,w in d['source_sha256'].items():assert sha(R/n)==w,n
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'corrected-audit-thermal/result.json')['exit_code']==0
assert d['first_checker_exit_code']==1 and d['accepted_compile_and_CPU_checks_reused']
peaks=[]
for name in ['build-thermal','corrected-audit-thermal']:
 t=read(H/name/'result.json');p=read(H/name/'plan.json');paths={x['path']for x in p['sensors']if x['name']in('k10temp','coretemp')}
 peaks += [v for k,v in t['peak_c'].items()if k in paths]
assert max(peaks)<98
archive=H/'qualified-probe.tar.zst';members=[R/d['object']['path'],R/d['image']['path'],H/'probe.ll']
with archive.open('xb')as output,(H/'archive.log').open('xb')as log:
 child=subprocess.Popen(['zstd','-3','-T1','-q','-c'],stdin=subprocess.PIPE,stdout=output,stderr=log)
 with tarfile.open(fileobj=child.stdin,mode='w|')as tar:
  for p in members:tar.add(p,arcname=str(p.relative_to(R)),recursive=False)
 child.stdin.close();assert child.wait(timeout=60)==0
logs=list(H.glob('*.log'))+list(H.glob('*-thermal/command.log'))+list(H.glob('*-ISA.txt'))
(H/'logs.raw.json').write_text(json.dumps({str(p.relative_to(H)):dict(sha256=sha(p),bytes=p.stat().st_size,encoding='base64',data=base64.b64encode(p.read_bytes()).decode())for p in logs},indent=2)+'\n')
record=dict(d,schema='synapse-lie.ssm-q8-address-compiler-preparation.v1',decision='COMPILER_AND_C17_OFFSETS_QUALIFIED_DEVICE_TRANSPORT_PENDING',CPU_peak_C=max(peaks),local_CPU_limit_C=98,
 minimal_global_probe_already_uses_32bit_voffset=True,minimal_buffer_requires_extra_scalar_resource_setup=True,
 source_limit='Minimal load probe is not the actual SSM shader; no register, traffic or latency savings for SSM established',
 planned_numerical_arms=['native-pointer64','bounded-offset32-global','bounded-offset32-buffer'],
 next='Prepare matched actual SSM arms with unchanged160byteABI,all original numerical operations and64/32-bit address comparison. Charge buffer setup and validate exact whole arrays/graphs before timing; no current GPU scope.',
 retained_probe=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,members=[dict(path=str(p.relative_to(R)),sha256=sha(p))for p in members]),future_grant=False)
p=R/'docs/development/validation/qwen-ssm-q8-address-preparation-2026-10-29.json';p.write_text(json.dumps(record,indent=2)+'\n');(H/'published-result.json').write_text(json.dumps(record,indent=2)+'\n')
(D/'SSM-Q8-ADDRESS-R575.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 addressing compiler gate — R575

GPU-masked compiler/C17 checks only. No device execution, raw-byte transport,
SSM numerical modification, model inference or timing claim.

C17 enumerates all1,310,720native Q8blocks exactly once,3,932,160scale/code
loads over44,564,480bytes. Every2byte alignment phase is accepted; bounds,
capacity/overflow and13invalid coordinates refuse without partial output.
Normal and ASan/UBSan/LSan CTests pass. No model payload is read.

The installed ROCm7.2.4/AMDclang22accepts typed buffer-resource builtins.
Actual gfx1151code emits two128bit buffer loads and one16bit scale load,
without fabricated alignment or an out-of-bounds trick. No CK library is
included or linked; read-only installed SDK reference headers are hash-bound.
The descriptor flags are0x31004000and the extent is the exact original tensor.

| Minimal raw-byte copy probe | Global | Buffer |
| --- | ---: | ---: |
| VGPR | 10 | 10 |
| SGPR | 4 | 8 |
| Instruction packets | 22 | 26 |
| Scratch/LDS | 0 | 0 |

The minimal global probe already emits a scalar64bit base plus32bit lane
offset. The buffer form adds resource setup. These are compiler-only copy
probes,not SSM latency or register results. The actual retained SSM uses
vector64bit addresses at its weight reads. The next comparison must therefore
include native-pointer64,offset32-global and offset32-buffer arms;forcing a
buffer instruction alone does not establish an addressing gain.

The first checker exits1because it assumed16explicit pointer bytes were the
whole kernel argument frame. Metadata actually has16explicit plus256HIP
implicit bytes because the probe reads runtime blockDim. Both full272byte
frames and all15metadata argument records are now checked. Initial source,
failed exit and logs remain. The correction reuses the same immutable object,
LLVM IR and accepted CPU checks; no recompilation or repeat test.

Actual raw-byte/2byte-alignment transport,original SSM arrays/FP64,actual graph
arguments and complete-operator timing remain pending. NormalR509/R520 and
MTPpause stay;no newGPU admission or futuregrant.

[Receipt](../../../../../development/validation/qwen-ssm-q8-address-preparation-2026-10-29.json).
''')
provenance={'SPDX-License-Identifier':'MIT','scope':'Independent compiler API usage over original Gufo Q8 layout; no new CK dependency or copied library source',
 'Gufo_pin':'f783fedb9bea2ec7de941f6da4e02f4a4596b29e','notice':'third_party/gufo-NOTICE',
 'SDK_version':d['SDK_version'],'SDK_reference_sha256':d['SDK_reference_sha256'],
 'candidate_header':'tools/qualification/ssm-q8-buffer-load.hpp','CPU_contract':'tools/qualification/ssm-q8-address.h',
 'qualification':str(p.relative_to(R)),'qualification_sha256':sha(p),'GPU_used':False,'performance_assessed':False,'default_enabled':False}
(R/'third_party/gufo/qwen-ssm-q8-address.json').write_text(json.dumps(provenance,indent=2)+'\n')
c=H.parent/'CURRENT.json';s=read(c);s.update(latest_completed_block='R575typed buffer compiler/C17 address gate;1.310720Mblocks/2normal-sanitizer tests;device transport/numerics/timing pending',current_work='R575compiler gate passed;prepare actual160byteABI native/global32/buffer32 SSM comparison',next_action=record['next'],next=record['next'],next_available_safe_action=record['next'],current_goal_turn_classification='progress:implemented typed original-Q8 address probes and exhaustive C17 coordinates;actual compiler lowering/implicit ABI verified',r575=dict(receipt=str(p.relative_to(R)),sha256=sha(p),GPU_used=False));c.write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,receipt_sha256=sha(p),CPU_peak_C=max(peaks))))
