# SPDX-License-Identifier: MIT
"""Verify this source/build milestone without claiming a normal GPU launch."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read(H/'result.json');b=read(H/'build-receipt.json')
assert r['passed'] and r['CTests']['total']==80 and not r['GPU_used']
assert not r['actual_normal_GPU_launch_verified'] and not r['selected_normal_artifact_changed']
for name,want in r['source_sha256'].items():assert sha(R/name)==want,name
for p in [*r['archives'].values(),*r['binaries'].values()]:assert sha(R/p['path'])==p['sha256']
assert sha(H/'build-receipt.json')==r['build_receipt_sha256']
assert sha(H/'compatibility-result.json')==r['compatibility_receipt_sha256']
assert sha(H/'compiler-version.log')==r['compiler_version_log_sha256']
old=read(H.parent/'r584-ssm-q8-buffer-normal-preparation/build-receipt.json')
for p in old['binaries'].values():assert sha(R/p['path'])==p['sha256']
for flag in ('old25_GPU_full_functions_and_metadata_exact','qualified_R623_candidate_full_function_and_metadata_exact','other35_complete_GPU_images_exact','normal_has_no_private_environment_override','private_model_entry_wrapper_absent','shared_bench_server_captured_fatbin','common_C17_selector_linked_once'):
    assert b[flag],flag
proof=read(H/'source-body-projection.json')
original=subprocess.check_output(['git','show',proof['original_body_commit']+':kernels/hip/qwen_flash/f16_projection_body.inc'],cwd=R)
assert hashlib.sha256(original).hexdigest()==proof['original_body_sha256']
assert sha(R/'kernels/hip/qwen_flash/f16_projection_body.inc')==proof['current_body_sha256']
pack=read(H/'retained-artifacts.raw.json')['files']
for name,record in pack.items():
    raw=base64.b64decode(record['base64']);assert raw==(H/name).read_bytes()
    assert len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==record['sha256']
assert '100% tests passed out of 55' in (H/'ctest.log').read_text()
assert '100% tests passed out of 5' in (H/'numerical-qualifier-ctest.log').read_text()
assert '100% tests passed out of 20' in (H/'historical-owner-ctest.log').read_text()
assert read(H/'compatibility-result.json')['qualifier_all26_full_GPU_functions_and_metadata_exact']
binding=read(H/'build-binding-result.json')
assert len(binding['cases'])==10 and sum(x.get('expected_refusal',False) for x in binding['cases'])==4
for name in ('host-commands.json','build-commands.json','compatibility-commands.json'):
    assert all(x['actual_exit_code']==0 for x in read(H/name))
for folder in ('CPU-thermal','model-build-thermal','compatibility-thermal'):
    result=read(H/folder/'result.json')
    assert result['exit_code']==result['child_exit_code']==0 and result['reason'] is None
    assert max(result['peak_c'].values())<98
record=R/'docs/development/validation/qwen-ssm-lds-layout-normal-preparation-r627-2026-10-30.json'
assert record.read_bytes()==(H/'result.json').read_bytes()
links=0
for p in (D/'SSM-LDS-LAYOUT-NORMAL-PREPARATION-R627.md',D/'LATEST-EXPERIMENT-TESTS.md'):
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if '://' in target or target.startswith('#'):continue
        assert (p.parent/target.split('#')[0]).exists(),(p,target)
        links+=1
state=read(H.parent/'CURRENT.json')
assert state['selected'].startswith('R584 ') and state['active_runtime'] is None
assert state['active_gpu_window'] is None and state['latest_release']['label']=='lie-hc-down-buffer-20261030-r626'
assert state['r627']['receipt_sha256']==sha(record)
out=dict(passed=True,GPU_used=False,CPU_CTests=80,exact_retained_files=len(pack),links_checked=links,
    numerical_code_and_all_original_paths_preserved=True,normal_source_and_shared_build_integrated=True,
    actual_normal_GPU_delivery_pending=True,selected_R584_unchanged=True,future_grant=False)
(H/'preparation-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
