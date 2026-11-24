# SPDX-License-Identifier: MIT
"""Freeze one actual GPU comparison after the closed host-only qualifier."""
import ast,hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=E/'r740-q8-subwave-pairs-ordered-build';OLD=E/'r721-hc-up-subwave-component'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not(H/'window-plan.json').exists()
p=read(H/'method-draft.json');c=read(H/'method-checks.json')
assert c['passed']and c['CPU_only']and not c['GPU_used']and c['plan_sha256']==sha(H/'method-draft.json')
assert set(c['unchanged_owned_helpers'])=={'stat', 'proc_start', 'observe', 'run_command', 'digest', 'precheck', 'now', 'thermal', 'receive_plan', 'save', 'group_members', 'owned_kfd_snapshot', 'abort_signal', 'kfd', 'event', 'retire_group', 'main', 'sha_file', 'proc_group'} and c['actual_nonzero_child_exit_preserved']and c['remote_masked_preflight_required']and not c['local_HIP_preflight_executed']
assert read(H/'method-thermal/result.json')['exit_code']==0
post=read(B/'post-release-audit.json');assert post['passed'] and post['compile_and_link_passed'] and not post['frozen_window_passed'] and len(post['actual_CTests'])==5
for n,want in c['source_sha256'].items():assert sha(H/n)==want,n
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n]and(R/path).stat().st_size==p['staged_sizes'][n],n
for n,want in p['source_sha256'].items():assert sha(R/n)==want,n
prior=read(B/'masked-build-plan.json');verified=read(B/'verification.json');ext=read(B/'external-check.json');driver=read(B/'actual-masked-build-driver-result.json')
assert not verified['passed']and verified['external_passed']and ext['passed']and driver['actual_child_exit_code']==1 and not driver['timeout']and driver['error']is None
run=B/prior['label'];strong=read(run/'strong-closure.json');release=read(run/'release.json')
assert not strong['passed']and not release['passed']and not release['future_grant']and strong['commands']==[dict(role=role,actual_exit_code=0)for role in ['build']]+[dict(role='review',actual_exit_code=1)]
assert sha(run/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
assert sha(run/'release.json')==verified['release_sha256']==ext['release_sha256']
assert len(ext['scans'])==2 and all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in ext['scans'])
for n,want in strong['artifact_hashes'].items():assert sha(run/n)==want,n
proof=read(run/'workspace/build-receipt.json');assert proof['passed'] and proof['numerical_translation_units_compiled']==1 and proof['candidate_recompiled'] and proof['actual_CTests']==5
assert p['staged_sha256']['fixture-numerical']==proof['binary']['sha256']
spec=importlib.util.spec_from_file_location('shared_fresh',OLD/'freeze-plan.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
tree=ast.parse((OLD/'freeze-plan.py').read_bytes());tails=[n.value for n in ast.walk(tree)if isinstance(n,ast.Constant)and isinstance(n.value,str)and n.value.startswith("\nraw=Path(p['registry_path'])")];assert len(tails)==1
code=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]+'\nimport shutil\nsignal.alarm(30)\np='+repr(p)+tails[0]
q=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=45)
(H/'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=q.returncode,stdout=q.stdout.decode(errors='replace'),stderr=q.stderr.decode(errors='replace')),indent=2)+'\n');assert q.returncode==0,q.stderr.decode(errors='replace')
live=json.loads(q.stdout);m.accept_live(p,prior,verified,live)
p.pop('predecessor_pending');p.update(method_only_draft=False,previous_registry_event=live['tail'],previous_registry_sha256=live['registry_sha256'],
 predecessor=dict(label=prior['label'],plan_sha256=sha(B/'masked-build-plan.json'),strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],workload_passed=False,post_release_artifact_audit_passed=True,independent_retirement_verified=True),
 method_checks_sha256=sha(H/'method-checks.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),analysis_source_sha256={str(x.relative_to(R)):sha(x)for x in H.glob('*.py')})
spec=importlib.util.spec_from_file_location('current_keeper',H/'window-runner.py');keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper);keeper.validate_scope(p,H/'not-created')
with(H/'window-plan.json').open('x')as f:json.dump(p,f,sort_keys=True,indent=2);f.write('\n')
(H/'window-plan.sha256').write_text(sha(H/'window-plan.json')+'\n');(H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_started=False,plan_sha256=sha(H/'window-plan.json'),predecessor=prior['label'])))
