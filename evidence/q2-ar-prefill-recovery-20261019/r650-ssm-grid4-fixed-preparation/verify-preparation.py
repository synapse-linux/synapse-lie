# SPDX-License-Identifier: MIT
"""Read-only preparation evidence, including actual failures and open GPU gates."""
import hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
a=read(H/'ISA-audit-final.json');receipt=read(R/'docs/development/validation/qwen-ssm-grid4-fixed-preparation-r650-2026-10-31.json')
assert a['passed']and receipt['passed']and receipt['CPU_CTests']==5
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'audit-thermal/result.json')['exit_code']==1
assert read(H/'audit-attempt2-thermal/result.json')['exit_code']==1
assert read(H/'attempt2-thermal/result.json')['exit_code']==read(H/'audit-final-thermal/result.json')['exit_code']==0
for f,digest in receipt['evidence_sha256'].items():assert sha(R/f)==digest,f
for f,digest in a['source_sha256'].items():assert sha(R/f)==digest,f
assert sha(R/'third_party/gufo/qwen-ssm-grid4-fixed-qualification.json')==receipt['provenance_sha256']
assert sha(R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-FIXED-PREPARATION-R650.md')==receipt['report_sha256']
for kind in ['object','image']:assert sha(R/a[kind]['path'])==a[kind]['sha256']
assert a['exact_native_function_count']==len(a['native_functions'])==26
assert all(z['ISA']['full_function_byte_coverage']for z in a['resources'].values())
assert a['resources']['parent']['ISA']['byte_size']==21888
assert a['resources']['candidate']['ISA']['byte_size']==19936
spec=importlib.util.spec_from_file_location('grid4',R/'tools/qualification/ssm-grid4-fixed-compose.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
body,proof=m.compose((R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes())
assert body==(R/'build/q2-ssm-grid4-fixed-r650/ssm-grid4-fixed-body.inc').read_bytes()
assert proof['reverse_projection_exact']and proof['reversible_coordinate_edits']==1
commands=read(R/'build/q2-ssm-grid4-fixed-r650/compile_commands.json')
hip=[x for x in commands if x['file'].endswith('ssm-grid4-fixed-probe.hip')];assert len(hip)==1
for value in ['gfx1151','-std=c++20','LIE_QWEN_SSM_Q8_BUFFER_ENABLED=1','LIE_QWEN_SSM_LDS_COLOUR_ENABLED=1']:
 assert value in hip[0]['command'],value
assert len([x for x in commands if x['file'].endswith('test-ssm-grid4-fixed-map.c')and'-std=c17'in x['command']])==2
c=read(H.parent/'CURRENT.json');assert c['r650']['GPU_used']is False
assert c['selected_artifacts']['binary_sha256']=='72acd8d6267d699579eab0dbe3503d6ce377375ff1f5b2a5ef6cd98f332c5cf2'
assert c['latest_release']['label']=='lie-hc-up-panel-normal8k-20261031-r649'
assert c['owned_gpu_work_remaining']is False and c['mtp'].startswith('Paused')
assert receipt['numerical_GPU_qualified']is False and receipt['performance_assessed']is False
assert receipt['remaining_GPU_and_model_gates_open']and receipt['goal_complete']is False
out=dict(passed=True,CPU_only=True,GPU_work=False,actual_HIP_build_verified=True,
 all5CPU_CTests_and_final_audit_exit0=True,all_real_failures_preserved=True,
 source_and_composition_fingerprints_exact=True,native26functions_and_ABI_verified=True,
 numerical_GPU_and_operator_model_gates_open=True,selected_R648_unchanged=True,
 MTP_paused=True,future_grant=False,goal_complete=False)
(H/'preparation-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
