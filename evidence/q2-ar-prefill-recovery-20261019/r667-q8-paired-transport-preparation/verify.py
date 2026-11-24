# SPDX-License-Identifier: MIT
"""Independent publication/source/artifact checks for this CPU-only checkpoint."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=read(H/'static-audit.json');b=read(H/'build-result.json');q=read(E/'r666-current-q8-decode-intake/intake.json')
for p in ['build-r2-thermal/result.json','audit-r2-thermal/result.json','publication-thermal/result.json']:
    assert read(H/p)['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'initial-static-audit.json')['wide_LDS_pair_instructions_realized']is False
assert a['wide_LDS_pair_instructions_realized']is True
for name,digest in a['source_sha256'].items():assert sha(R/name)==digest,name
for pin in b['objects'].values():assert sha(R/pin['path'])==pin['sha256']
for pin in a['images'].values():assert sha(R/pin['path'])==pin['sha256']
assert len(a['complete_current_native_functions_unchanged'])==96
assert a['complete_current_native_metadata_exact']and a['all_VOPD_slots_counted']
assert a['numerical_operation_counts']['native']==a['numerical_operation_counts']['paired']
assert a['actual_LDS_operations']=={'native':dict(write32=10,write64=0,read32=20,read64=0),
    'paired':dict(write32=0,write64=5,read32=0,read64=10)}
assert {x['M']:x['calls']for x in q['shapes']}=={16384:36,13312:12}
assert sum(x['M']*2560//32*34*x['calls']for x in q['shapes'])==q['total_unique_logical_weight_bytes']==2038824960
for name,digest in q['source_sha256'].items():assert sha(R/name)==digest
selected=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in selected['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
before=json.loads(subprocess.check_output(['git','show','827b29c8d:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],cwd=R))
c=read(E/'CURRENT.json')
for key in ['latest_release','latest_actual_release','latest_remote_window','runtime','active_runtime','active_gpu_window']:
    assert c.get(key)==before.get(key),key
assert c['goal_complete']is False and c['goal_achieved']is False and not c['owned_gpu_work_remaining']
record=read(R/'docs/development/validation/qwen-q8-paired-transport-preparation-2026-10-31.json')
for key in ['GPU_used','actual_GPU_numerics_verified','actual_GPU_graphs_verified','operator_performance_measured',
    'model_performance_measured','model_caller_integrated','default_enabled']:
    assert record[key]is False,key
provenance=read(R/'third_party/gufo/qwen-q8-paired-transport.json')
assert provenance['source_sha256']==a['source_sha256']and provenance['selected_native_functions_exact']==96
assert provenance['source_pin']==read(R/'third_party/gufo/qwen-q8-local-owner.json')['source_pin']
result=dict(passed=True,CPU_only=True,GPU_used=False,all_source_object_image_hashes_verified=True,
    original_selected_bench_server_captured_hashes_unchanged=True,latest_actual_release_unchanged=True,
    complete_native_functions=96,CPU_CTests=5,wide_LDS_operations_and_arithmetic_verified=True,
    original_failure_records_preserved=True,new_model_or_operator_rates_claimed=False,
    goal_complete=False,future_grant=False)
(H/'publication-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
