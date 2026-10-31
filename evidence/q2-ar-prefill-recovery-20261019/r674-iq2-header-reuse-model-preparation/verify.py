# SPDX-License-Identifier: MIT
"""Check actual source/archive/client bytes, not merely the preparation flags."""
from collections import Counter
import hashlib,json,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read(H/'result.json');b=read(H/'build-receipt.json');binding=read(H/'binding-checks.json')
assert r==read(R/'docs/development/validation/qwen-iq2-header-reuse-model-preparation-r674-2026-10-31.json')
assert r['passed']and not r['GPU_used']and not r['actual_model_launch_verified']and not r['performance_assessed']
for key,name in [('build_receipt_sha256','build-receipt.json'),('integration_tests_sha256','integration-tests.json'),('binding_checks_sha256','binding-checks.json')]:assert r[key]==sha(H/name)
assert sha(H/'model-executor.cpp')==r['actual_compiled_executor_sha256']==binding['executor_source_sha256']
private=(H/'model-executor.cpp').read_text()
for edit in reversed(read(R/r['model_source_recipe'])['edits']):
    assert private.count(edit['new'])==1
    private=private.replace(edit['new'],edit['old'],1)
assert hashlib.sha256(private.encode()).hexdigest()==b['normal_source_parent_sha256']
for name,want in r['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*r['binaries'].values(),*r['archives'].values(),r['qualified_object'],r['candidate_image']]:assert sha(R/pin['path'])==pin['sha256'],pin['path']
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
assert r['archives']['core']==parent['archives']['core']and r['archives']['matrix']==parent['archives']['matrix']
old_archive=R/parent['archives']['model']['path'];new_archive=R/r['archives']['model']['path']
oldnames=subprocess.check_output(['ar','t',old_archive],text=True).splitlines()
assert subprocess.check_output(['ar','t',new_archive],text=True).splitlines()==oldnames+r['archives']['model']['added_members']
for name in oldnames:
    if name!='executor.cpp.o':assert subprocess.check_output(['ar','p',old_archive,name])==subprocess.check_output(['ar','p',new_archive,name]),name
for role,pin in r['binaries'].items():
    path=R/pin['path'];symbols=subprocess.check_output(['nm','--defined-only',path],text=True)
    for symbol in ['lie_qwen_iq2_header_reuse_model_submit','lie_qualify_iq2_feature_header_reuse','lie_hip_qwen_iq2_header_reuse_resident']:
        assert sum(row.split()[-1]==symbol for row in symbols.splitlines()if row.split())==1,(role,symbol)
    with path.open('rb')as f:assert hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()==r['hip_fatbin_sha256']
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'verify-parent-images')
after=extract_codeobjects(R/r['binaries']['bench']['path'],H/'verify-candidate-images')
assert len(before)==37 and len(after)==38
assert Counter(map(sha,after))==Counter(map(sha,before))+Counter([r['candidate_image']['sha256']])
for phase in ['thermal-integration-r3','thermal-model-build-resume','thermal-binding']:assert read(H/phase/'result.json')['exit_code']==0
for phase in ['thermal-integration','thermal-integration-final','thermal-model-build']:assert read(H/phase/'result.json')['exit_code']==1
assert len(read(H/'integration-tests.json')['tests'])==3
for role,row in binding['selected_compile_commands'].items():
    assert 'LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC=1'in row['command']
    if role=='C17_submit':assert '-std=c17'in row['command']
    if role=='residency':assert '--offload-host-only'in row['command']
before=read(H/'campaign-state-before-R674.json');sync=read(H/'campaign-state-reconciliation.json');path=E/'CURRENT.json';state=read(path)
raw=subprocess.check_output(['git','show',before['source_commit']+':'+str(path.relative_to(R))],cwd=R);old=json.loads(raw)
assert hashlib.sha256(raw).hexdigest()==sync['previous_sha256']==before['sha256']and sha(path)==sync['current_sha256']
assert {k for k in old.keys()|state.keys()if old.get(k)!=state.get(k)}==set(sync['changed_top_level_keys'])
for key in ['selected_build','selected_normal_build','latest_release','latest_remote_window','goal_achieved']:assert state[key]==old[key],key
assert not state['goal_achieved']and state['runtime']is None and state['active_runtime']is None and state['active_gpu_window']is None
out=dict(passed=True,CPU_only=True,GPU_used=False,source_and_actual_linked_bytes_verified=True,
    one_C17_submit_definition_per_client=True,three_clients_same_fatbin=True,
    actual_runtime_leaf_binding_verified=True,all37_native_images_and_exact_R673_candidate_verified=True,
    numerical_object_rebuild=False,normal_selection_and_last_GPU_release_preserved=True,
    model_GPU_gate_open=True,all_setup_failures_preserved=True,goal_complete=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
