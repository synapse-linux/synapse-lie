# SPDX-License-Identifier: MIT
"""Independent private-model build/source/selection proof, no GPU execution."""
import hashlib,json,re,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read(H/'result.json');b=read(H/'build-receipt.json');binding=read(H/'binding-checks.json')
assert r==read(R/'docs/development/validation/qwen-q2-reuse4-model-preparation-r661-2026-10-31.json')
assert r['passed']and not r['GPU_used']and not r['actual_model_launch_verified']and not r['performance_assessed']
assert r['build_receipt_sha256']==sha(H/'build-receipt.json')
assert r['integration_tests_sha256']==sha(H/'integration-tests.json')and r['binding_checks_sha256']==sha(H/'binding-checks.json')
assert sha(H/'model-executor.cpp')==r['actual_compiled_executor_sha256']==r['canonical_private_executor_sha256']==binding['executor_source_sha256']
private=(H/'model-executor.cpp').read_text()
manifest=read(R/'adapters/gufo-state/qwen-q2-reuse4-model-entry-edits.json')
for edit in reversed(manifest['edits']):
    assert private.count(edit['new'])==1
    private=private.replace(edit['new'],edit['old'],1)
assert hashlib.sha256(private.encode()).hexdigest()==b['normal_source_parent_sha256']
for name,want in r['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*r['binaries'].values(),*r['archives'].values(),r['qualified_object'],r['candidate_image']]:
    assert sha(R/pin['path'])==pin['sha256'],pin['path']
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
assert r['archives']['core']==parent['archives']['core']and r['archives']['matrix']==parent['archives']['matrix']
for role,pin in r['binaries'].items():
    path=R/pin['path'];symbols=subprocess.check_output(['nm','--defined-only',path],text=True)
    for symbol in ['lie_qwen_q2_reuse4_model_submit','lie_qualify_q2_reuse4','lie_hip_qwen_q2_reuse4_resident']:
        assert sum(row.split()[-1]==symbol for row in symbols.splitlines()if row.split())==1,(role,symbol)
    with path.open('rb')as f:
        assert hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()==r['hip_fatbin_sha256']
assert read(H/'integration-thermal/result.json')['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==0 and read(H/'binding-final-thermal/result.json')['exit_code']==0
assert all(row['actual_exit_code']==0 for row in b['commands'])
assert sum(row['expected_exit_code']==1 and row['actual_exit_code']==1 for row in binding['commands'])==5
assert read(H/'binding-thermal/result.json')['exit_code']==read(H/'binding-corrected-thermal/result.json')['exit_code']==1
assert len(read(H/'integration-tests.json')['tests'])==3
for role,row in binding['selected_compile_commands'].items():
    assert 'LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1'in row['command']
    if role=='C17_submit':assert '-std=c17'in row['command']
    if role=='residency':assert '--offload-host-only'in row['command']
before=read(H/'campaign-state-before-R661.json');sync=read(H/'campaign-state-reconciliation.json')
state_path=E/'CURRENT.json';state=read(state_path)
old_bytes=subprocess.check_output(['git','show',before['source_commit']+':'+str(state_path.relative_to(R))],cwd=R)
assert hashlib.sha256(old_bytes).hexdigest()==before['sha256']==sync['previous_sha256']
assert sha(state_path)==sync['current_sha256']
old=json.loads(old_bytes)
assert {k for k in old.keys()|state.keys()if old.get(k)!=state.get(k)}==set(sync['changed_top_level_keys'])
for key in ['selected_build','selected_normal_build','latest_release','latest_remote_window','goal_achieved']:
    assert state[key]==old[key],key
assert not state['goal_achieved']and state['active_runtime']is None and state['active_gpu_window']is None
doc=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-REUSE4-MODEL-PREPARATION-R661.md'
for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):assert(doc.parent/target).exists(),target
out=dict(passed=True,CPU_only=True,GPU_used=False,source_and_linked_bytes_verified=True,
    one_C17_submit_definition_per_client=True,three_clients_same_fatbin=True,
    actual_runtime_leaf_binding_verified=True,numerical_object_rebuild=False,
    prior_normal_selection_and_latest_GPU_release_preserved=True,model_GPU_gate_open=True,
    setup_failures_preserved=True,goal_complete=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
