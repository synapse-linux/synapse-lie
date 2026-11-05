# SPDX-License-Identifier: MIT
"""Freeze a host-only model composition after the complete R730 GPU closure."""
import ast,hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;P=E/'r732-attention-chunk2048-model-link-fix';Q=E/'r718-attention-tagged-normal-preparation'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not(H/'masked-build-plan.json').exists()
assert read(H/'source-closure.json')['passed']
exp=read(H/'workspace-export.json');assert exp['passed']and exp['host_model_build_only']and not exp['numerical_recompile_planned']
assert sha(H/'workspace.tar.gz')==exp['archive_sha256']and sha(H/'workspace-inputs.json')==exp['manifest_sha256']
for n,want in exp['source_sha256'].items():assert sha(R/n)==want,n
prior=read(P/'masked-build-plan.json');verified=read(P/'verification.json');ext=read(P/'external-check.json');driver=read(P/'actual-masked-build-driver-result.json')
assert verified['passed']is False and verified['external_passed']and ext['passed']and read(E/'r730-attention-chunk2048-component/final-delivery-checks.json')['passed']
assert driver['actual_child_exit_code']==1 and not driver['timeout']and driver['error']is None
root=P/prior['label'];s=read(root/'strong-closure.json');release=read(root/'release.json')
assert s['passed']is False and release['passed']is False and s['commands']==[dict(role='build',actual_exit_code=1)]
assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==verified['release_sha256']==ext['release_sha256']
assert len(ext['scans'])==2 and all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in ext['scans'])
assert len(s['artifact_hashes'])==572 and verified['artifact_hashes_verified']==572
for n,want in s['artifact_hashes'].items():
 if n!='numerical/arrays.bin':assert sha(root/n)==want,n
spec=importlib.util.spec_from_file_location('model_build_owner',H/'build-controller.py');controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
tree=ast.parse((Q/'prepare-build-plan.py').read_bytes());queries=[n.value for n in ast.walk(tree)if isinstance(n,ast.Constant)and isinstance(n.value,str)and n.value.startswith('from pathlib import Path\n')and'CPU_mc=thermal()'in n.value];assert len(queries)==1
code=queries[0].replace('PATHS',repr(controller.INSTALLED)).replace('REGISTRY',repr(prior['registry_path'])).replace('BOOT',repr(prior['boot_id'])).replace('ASSETS',repr(prior['model_assets']))
q=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=90)
(H/'masked-build-preflight.stdout.json').write_bytes(q.stdout);(H/'masked-build-preflight.stderr').write_bytes(q.stderr);(H/'masked-build-preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=q.returncode))+'\n');assert q.returncode==0,q.stderr.decode(errors='replace')
live=json.loads(q.stdout);assert live['passed']and live['previous_registry_event']['label']==prior['label']and live['previous_registry_event']['receipt_sha256']==verified['release_sha256']and live['previous_registry_event']['strong_closure_sha256']==verified['strong_sha256']
for pin in exp['read_only_existing_linker_inputs']:assert pin in live['installed_files']
local={n:str((H/n).relative_to(R))for n in sorted(controller.STAGED)}
p=dict(schema='synapse-lie.attention-chunk2048-model-masked-build.v1',label=controller.LABEL,lease_policy='owner-waived-five-fds',leases=[],ports=[],GPU_masked=True,model_inference=False,model_payload_access=False,remote_installation=False,normal_artifact_promoted=False,future_grant=False,cpu_limit_mc=100000,build_seconds=1800,review_seconds=300,whole_seconds=2400,min_memory_available_kib=8*1024**2,runtime_min_memory_available_kib=4*1024**2,min_disk_free_bytes=8*1024**3,boot_id=live['boot_id'],registry_path=prior['registry_path'],previous_registry_event=live['previous_registry_event'],previous_registry_sha256=live['previous_registry_sha256'],installed_files=live['installed_files'],model_assets=live['model_assets'],local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},runner_source_sha256=sha(H/'build-controller.py'),authorization='Standing user .157 authorization,CPU100C,owner-waived leases/ports. Host-only C17/model composition and GPU-masked CTests;read-only exact105parent link inputs;import actual R730numerical object unchanged,no executor/numerical rebuild/model payload/install/tuning/cleanup/deployment/future grant.',diagnostic_predecessor=dict(label=prior['label'],plan_sha256=sha(P/'masked-build-plan.json'),workload_passed=False,independent_retirement_verified=True,strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256']),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),local_dirty_source_inventory_sha256=sha(H/'workspace-inputs.json'))
controller.validate(p)
with(H/'masked-build-plan.json').open('x')as f:json.dump(p,f,sort_keys=True,indent=2);f.write('\n')
(H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n');print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),GPU_work_started=False,retained_parent_inputs=105)))
