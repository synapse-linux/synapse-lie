# SPDX-License-Identifier: MIT
"""Bind the completed CPU/build checks; reject accidental GPU/performance claims."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read(H/'result.json');a=read(H/'static-audit.json');c=read(H/'capability-checks.json')
assert r['passed'] and a['passed'] and c['passed']
assert not r['GPU_used'] and not r['performance_assessed']
assert not r['actual_GPU_numerics_and_graphs_passed'] and not r['actual_GPU_operator_timing_complete']
assert r['static_audit_sha256']==sha(H/'static-audit.json')
assert r['capability_checks_sha256']==sha(H/'capability-checks.json')
assert r['private_kernarg_bytes']==a['kernarg_bytes']==100
assert a['original12_argument_prefix_exact'] and a['user_arguments']==13
assert not a['implicit_grid_arguments']
assert a['original_control_GPU_functions_exact']==42
for key in ['source_sha256','test_and_fixture_source_sha256']:
    for path,want in r[key].items():assert sha(R/path)==want,path
for name,want in r['host_test_binaries'].items():assert sha(R/'build/q2-grid4-r657'/name)==want
assert sha(R/r['binary']['path'])==r['binary']['sha256']
for name in ['configure','build-explicit','host-tests-explicit','audit-explicit','capabilities']:
    assert read(H/(name+'-thermal/result.json'))['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'audit-thermal/result.json')['exit_code']==1
assert [x['actual_exit_code'] for x in c['commands']]==[0,1,1,1]
assert (H/'host-tests-explicit-thermal/command.log').read_text().count('Passed')==5
assert r==read(R/'docs/development/validation/qwen-q2-grid4-preparation-r657-2026-10-31.json')
out=dict(passed=True,CPU_only=True,new_GPU_work=False,
    source_tests_and_actual_binaries_bound=True,private100byte_typed_frame_verified=True,
    all42_native_functions_and_metadata_exact=True,real_initial_failures_preserved=True,
    GPU_numerics_and_timing_explicitly_pending=True,normal_default_changed=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
