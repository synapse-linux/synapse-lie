# SPDX-License-Identifier: MIT
"""Check complete composition/source retention without GPU execution."""
import base64,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-receipt.json');result=read(H/'result.json')
assert b['passed']and result['passed']and not result['GPU_used']
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*[x for v in b['binaries'].values()for x in v.values()],*b['archives']['models'].values(),b['archives']['core'],b['archives']['matrix'],*b['objects'].values(),*b['images'].values()]:assert sha(R/pin['path'])==pin['sha256'],pin
assert read(H/'host-thermal/result.json')['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'resume-build-thermal/result.json')['exit_code']==0
assert read(H/'publication-thermal/result.json')['exit_code']==0
assert result['unique_CTests_passed']==58 and result['compile_refusals']==5
assert result['full_shared_GPU_fatbin_identical_for_all_6_products']
assert not result['emitted_complete_native_image_equal_to_R590']and result['complete_image_gate_not_weakened']
layout=read(H/'linked-host-layout-all-clients.json');assert layout['passed']
for v in layout['clients'].values():assert v['changed_functions']==['lie_hip_qwen_iq2_feature_wide128']and v['remaining_functions_addresses_sizes_bytes_exact']
archive=read(H/'retained-inventory.json');assert len(archive['files'])==14 and all(x['archive_stream_verified']for x in archive['files'].values())
assert sha(R/archive['archive']['path'])==archive['archive']['sha256']
for name,item in read(H/'final-sources.raw.json')['files'].items():
 raw=base64.b64decode(item['base64']);assert raw==(R/name).read_bytes()and hashlib.sha256(raw).hexdigest()==item['sha256']
parent=read(E/'r590-iq2-global32-normal-preparation/build-receipt.json')
for name,want in parent['source_sha256'].items():
 if name not in ['tests/test_iq2_global32_model_entry.cpp','tools/qualification/iq2_global32_model/CMakeLists.txt']:assert sha(R/name)==want,name
c=read(E/'CURRENT.json');assert c['selected_normal_build']['build_root']=='build/q2-ssm-q8-buffer-normal-r584'
assert c['active_runtime']is None and c['active_gpu_window']is None and not c['goal_complete']
assert c['latest_actual_release']['label']=='lie-iq2-global32-normal8k-20261030-r591'
assert sha(R/c['r592']['receipt'])==c['r592']['sha256']
q=read(R/'third_party/gufo/qwen-iq2-weight-address.json')['composition_control_preparation']
assert q['sha256']==c['r592']['sha256']and not q['model_selected']
subprocess.run(['git','diff','--check'],cwd=R,check=True)
out=dict(passed=True,GPU_used=False,CTests=58,compile_refusals=5,same_37images_six_products=True,
 unrelated_host_functions_and_addresses_exact_all_clients=True,initial_CUID_assertion1_retained=True,
 production_source_unchanged=True,model_comparison_pending=True,selected_normal_R584_retained=True,
 archived_product_streams_verified=14,future_grant=False,broader_goal_complete=False)
(H/'final-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
