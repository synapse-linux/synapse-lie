# SPDX-License-Identifier: MIT
"""Final retained-evidence closure; performance guard remains open."""
import base64,csv,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json');a=read(H/'analysis.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
assert v['passed']and v['external_passed']and v['artifact_hashes_verified']==148
assert read(H/'external-initial-exit.json')['actual_exit_code']==1
assert read(H/'external-corrected-exit.json')['actual_exit_code']==0
assert (H/'external-check.json').read_bytes()==b''
original=(H/'external-check.py').read_bytes();corrected=(H/'external-check-r591.py').read_bytes()
assert original.replace(b'lie-iq2-global32-model8k-20261030-r589',p['label'].encode())==corrected
assert sha(H/'external-check.py')==p['external_checker_sha256']
external=read(H/'external-check-r591.json');assert external['passed']and len(external['scans'])==2
strong=read(r/'strong-closure.json');release=read(r/'release.json')
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert release['passed']and release['future_grant']is False
for name,want in strong['artifact_hashes'].items():
 file=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else r/name
 assert sha(file)==want,name
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
assert read(H/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
for name in ['method','freeze-check','replay','analysis','publication']:
 assert read(H/(name+'-thermal/result.json'))['exit_code']==0,name
assert a['aggregate']['PP']['delta_percent']>0 and all(x>0 for x in a['whole_curve_pair_delta_percent']['PP'].values())
assert a['aggregate']['AR']['delta_percent']<0 and all(x<0 for x in a['whole_curve_pair_delta_percent']['AR'].values())
assert len(list(csv.DictReader((H/'samples.csv').open())))==24
c=read(E/'CURRENT.json');assert c['selected_normal_build']['build_root']=='build/q2-ssm-q8-buffer-normal-r584'
assert c['active_runtime']is None and c['active_gpu_window']is None and not c['owned_gpu_work_remaining']
assert not c['goal_complete']and c['r591']['AR_guard_pending']and not c['r591']['selected_normal_changed']
for key in ['latest_actual_release','latest_release','latest_remote_window']:
 assert c[key]['label']==p['label']and c[key]['release_sha256']==v['release_sha256'],key
assert sha(R/c['r591']['receipt'])==c['r591']['sha256']
q=read(R/'third_party/gufo/qwen-iq2-weight-address.json')['normal_GPU_qualification']
assert q['sha256']==c['r591']['sha256']and not q['model_selected']
assert sha(H/'collected.tar.zst')==v['collection_transport']['archive_sha256']
for name,item in read(H/'final-sources.raw.json')['files'].items():
 raw=base64.b64decode(item['base64']);assert raw==(H/name).read_bytes()and hashlib.sha256(raw).hexdigest()==item['sha256'],name
subprocess.run(['git','diff','--check'],cwd=R,check=True)
out=dict(passed=True,all148artifacts_reverified=True,frozen_sources_and_review_unchanged=True,
 actual_automatic_functional_gate_passed=True,small_PP_positive_retained=True,AR_guard_pending=True,
 original_external_wrong_path_exit1_preserved=True,separate_base_path_only_checker_exit0=True,
 selected_normal_R584_retained=True,current_owned_GPU_work_remaining=False,future_grant=False,broader_goal_complete=False)
(H/'final-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
