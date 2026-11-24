# SPDX-License-Identifier: MIT
"""Retain shared C17/model delivery preparation; original-model test is pending."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
x=read(H/'build-receipt.json');assert x['passed'] and not x['GPU_used'] and x['other35_complete_GPU_images_exact']
for n,w in x['source_sha256'].items():assert sha(R/n)==w,n
for row in x['binaries'].values():assert sha(R/row['path'])==row['sha256']
assert '100% tests passed out of 22' in (H/'CTest.log').read_text()
peaks=[];exits={}
for name in ('CPU-thermal','model-build-thermal','corrected-model-audit-thermal','continued-model-audit-thermal','final-model-link-thermal'):
    a=read(H/name/'result.json');p=read(H/name/'plan.json');exits[name]=a['exit_code']
    sensors={s['path'] for s in p['sensors'] if s['name'] in ('k10temp','coretemp')}
    peaks += [v for p,v in a['peak_c'].items() if p in sensors]
assert exits=={'CPU-thermal':0,'model-build-thermal':1,'corrected-model-audit-thermal':1,'continued-model-audit-thermal':1,'final-model-link-thermal':0}
assert max(peaks)<98
archive=H/'qualified-model-objects.tar.zst'
members=[R/'build/q2-ssm-q8-buffer-model-r579'/p for p in ('normal-f16.hip.o','f16_projection.hip.o','core/qwen_f16_projection.c.o','matrix/qwen_f16_projection.c.o')]
members.append(R/x['candidate_image']['path'])
with archive.open('xb') as output,(H/'archive.log').open('xb') as log:
    child=subprocess.Popen(['zstd','-3','-T1','-q','-c'],stdin=subprocess.PIPE,stdout=output,stderr=log)
    with tarfile.open(fileobj=child.stdin,mode='w|') as tar:
        for p in members:tar.add(p,arcname=str(p.relative_to(R)),recursive=False)
    child.stdin.close();assert child.wait(timeout=60)==0
logs=list(H.glob('*.log'))+list(H.glob('*-thermal/command.log'))
(H/'logs.raw.json').write_text(json.dumps({str(p.relative_to(H)):dict(sha256=sha(p),encoding='base64',data=base64.b64encode(p.read_bytes()).decode()) for p in logs},indent=2)+'\n')
record=dict(x,schema='synapse-lie.ssm-q8-buffer-shared-model-preparation.v1',CPU_CTests=22,ASan_UBSan_LSan=True,
    CPU_peak_C=max(peaks),CPU_limit_C=98,raw_address_helpers_centralized_in_C17=True,
    numerical_body_shared_with_qualified_component=True,private_runtime_override='LIE_DIAG_SSM_Q8_BUFFER',
    override_unset_invalid_OFF=True,qualified_geometry=dict(rows=2048,m=16384,k=2560,channels=10240,taps=4),
    normal_fallback_preserved=True,actual_GPU_model_selected=False,
    retained_audit_exits=exits,accepted_compilation_and_tests_not_repeated=True,
    audit_corrections=['Wrapper outlines one variant call; selector is called once by that variant',
        'Existing unused R510 CPU full-token planner and O0 span helper are retained',
        'Private GPU function is proved in the complete fatbin; host link map proves C17 owner, not a GPU export'],
    retained_objects=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,
      members=[dict(path=str(p.relative_to(R)),sha256=sha(p)) for p in members]),
    next='Compare saved selected R509 control with this shared candidate at canonical PP2048/chunk2048/TG128 C1 AR/noMTP through256K; trace resolved original/buffer SSM calls separately. Include complete model overhead, memory and original frontier/output guards; no minimum-gain cutoff.')
receipt=R/'docs/development/validation/qwen-ssm-q8-buffer-model-preparation-2026-10-29.json'
receipt.write_text(json.dumps(record,indent=2)+'\n');(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
(D/'SSM-Q8-BUFFER-MODEL-PREPARATION-R579.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# Shared C17/model SSM Q8 buffer entry — R579

Integrate the positive R578 buffer-only address path into the actual shared
SSM variant entry called by the model, not a bench-only call. A pure C17
selector accepts only original native geometry at2048rows with bounded Q8
addresses; decode, ragged, alternate-tile, unaligned and unsupported callers
keep native. Original convolution/history/state and all numerical operations
remain. C17 address helpers and typed HIP loads are centralized; qualification
headers forward to the same implementation and numerical body.

Normal/ASan/UBSan/LSan22CTest cases pass: selected and diagnostic products,
unset/OFF/ON/invalid/empty overrides, actual160byte enqueue arguments,
refusals/fallbacks/sticky failures and all1,310,720reached source offsets.
Normal products ignore the private override. The opt-in model comparison is
restricted to optimized gfx1151 and defaults OFF when the override is absent.

Native24device functions/fullmetadata remain exact. The added buffer kernel
is instruction/metadata-exact to R578. Other35complete GPU images stay exact;
bench/server/captured products share one identical fatbin and the same C17
owner, with no matrix-owner duplicate extracted. All original CPU planner
functions stay exact. The pre-existing R510 CPU-only diagnostic planner is
retained unselected. No new weights, precision narrowing, model I/O or GPU run.

Three initial audit exits1are retained. Disassembly resolves the compiler's
outlined wrapper/variant call; unused historical CPU helpers are enumerated;
the private GPU symbol is verified in the fatbin rather than the host link
map. All four accepted compilations and22tests are reused unchanged after
these audit corrections. Final linking/audit0;local GPUmasked,nice10,
max2jobs,CPUpeak95.25Cunder98C. Selected R509 binaries remain immutable.

Actual model selection, context/resource behavior and PP/TG are pending.
The next comparison uses the saved selected R509 reference, canonical
PP2048/chunk2048/TG128 C1 AR/noMTP through256K, with separate device traces.
The0.689%component latency result is not a model speed claim. MTP stays paused;
no .157 admission/reservation/futuregrant is inferred from local preparation.

[Receipt](../../../../../development/validation/qwen-ssm-q8-buffer-model-preparation-2026-10-29.json).
''')
provenance=R/'third_party/gufo/qwen-ssm-q8-native-address.json';v=read(provenance)
v['shared_model_preparation']=dict(receipt=str(receipt.relative_to(R)),sha256=sha(receipt),GPU_used=False,normal_default_changed=False,
    C17_owner='src/models/qwen_f16_projection.c',HIP_entry='kernels/hip/qwen_flash/ssm_q8_model_entry.inc')
provenance.write_text(json.dumps(v,indent=2)+'\n')
current=H.parent/'CURRENT.json';s=read(current)
s.update(latest_completed_block='R579buffer SSM shared C17/model caller built;22CPUtests;old24kernels/35images exact;actual model curve pending',
    current_work='Freeze selected-R509 versus shared SSM-buffer candidate full256K canonical comparison',
    next=record['next'],next_action=record['next'],next_available_safe_action=record['next'],
    current_goal_turn_classification='progress:qualified buffer path integrated through shared C17/model bench/server,default unchanged;GPU curve next',
    r579=dict(receipt=str(receipt.relative_to(R)),sha256=sha(receipt),GPU_used=False))
current.write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,receipt_sha256=sha(receipt),CPU_peak_C=max(peaks),binaries=x['binaries'])),flush=True)
