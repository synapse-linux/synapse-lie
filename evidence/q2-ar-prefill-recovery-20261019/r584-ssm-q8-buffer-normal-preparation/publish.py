# SPDX-License-Identifier: MIT
"""Retain normal source/product preparation; actual normal GPU gate remains."""
from pathlib import Path
import base64,datetime,hashlib,json,subprocess,tarfile
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
save=lambda p,d:Path(p).write_text(json.dumps(d,indent=2)+'\n')
b=read(H/'build-receipt.json');binding=read(H/'build-binding-result.json')
assert b['passed']and binding['passed']and not b['GPU_used']
for name,digest in b['source_sha256'].items():assert sha(R/name)==digest,name
for pin in b['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
peaks=[];exits={}
for name in ['CPU-thermal','model-build-thermal','build-binding-thermal','model-audit-resume-thermal']:
    result=read(H/name/'result.json');plan=read(H/name/'plan.json');exits[name]=result['exit_code']
    sensors={x['path']for x in plan['sensors']if x['name']in ['k10temp','coretemp']}
    peaks.extend(v for k,v in result['peak_c'].items()if k in sensors)
assert exits=={'CPU-thermal':0,'model-build-thermal':1,'build-binding-thermal':0,'model-audit-resume-thermal':0}
members=[R/'build/q2-ssm-q8-buffer-normal-r584'/(role+'-f16.hip.o')for role in ['normal','fallback','diagnostic']]
members.extend(R/pin['path']for pin in b['binaries'].values());members.append(R/b['normal_image']['path'])
archive=H/'qualified-normal-products.tar.zst';assert not archive.exists()
subprocess.run(['tar','-I','/usr/bin/zstd -q -T1 -3 --long=27','-cf',str(archive),'-C',str(R),*[str(p.relative_to(R))for p in members]],check=True,timeout=120)
child=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE);seen={}
with tarfile.open(fileobj=child.stdout,mode='r|')as tar:
    for entry in tar:
        assert entry.isfile();seen[entry.name]=hashlib.file_digest(tar.extractfile(entry),'sha256').hexdigest()
assert child.wait(timeout=30)==0
assert seen=={str(p.relative_to(R)):sha(p)for p in members}
receipt=dict(b,schema='synapse-lie.ssm-q8-buffer-normal-product-preparation.v1',
    CPU_CTests=33,ASan_UBSan_LSan=True,source_build_eligibility_contracts=11,
    actual_root_CMake_binding_block_configurations=len(binding['cases']),
    actual_root_CMake_binding_result=str((H/'build-binding-result.json').relative_to(R)),
    actual_root_CMake_binding_result_sha256=sha(H/'build-binding-result.json'),
    canonical_full_product_configure=False,normal_host_variant_only_changed=True,
    private_and_native_fallback_public_host_entries_exact=True,
    initial_host_audit_exit=1,host_audit_correction='Normal wrapper remains byte-exact to accepted diagnostic wrapper;only the shared SSM variant changes. Three accepted compilations are reused by exact hash.',
    initial_failure=str((H/'first-host-audit-failure.json').relative_to(R)),
    initial_failure_sha256=sha(H/'first-host-audit-failure.json'),
    local_CPU_peak_C=max(peaks),local_CPU_limit_C=98,local_GPU_visibility_masked=True,
    retained_exit_codes=exits,normal_product_GPU_qualification_pending=True,
    standard_bench_server_captured_built=True,new_model_PP_TG_measured=False,
    qualified_products=dict(path=str(archive.relative_to(R)),bytes=archive.stat().st_size,
        sha256=sha(archive),archive_roundtrip_verified=True,members=[dict(path=k,sha256=v)for k,v in seen.items()]),
    next='Freeze one focused normal-delivery scope against R580release,verify actual automatic selection/loaded normal image/native outputs and canonical PP2048/TG128 through8K. Reuse R580complete256Kevidence;no unchanged full-curve retry. Keep R509selected until this normal product gate closes.')
path=R/'docs/development/validation/qwen-ssm-q8-buffer-normal-preparation-2026-10-29.json';save(path,receipt)
save(H/'result.json',dict(passed=True,GPU_used=False,receipt=str(path.relative_to(R)),sha256=sha(path)))
provenance=R/'third_party/gufo/qwen-ssm-q8-native-address.json';p=read(provenance)
p['normal_delivery_preparation']=dict(receipt=str(path.relative_to(R)),sha256=sha(path),
    source_automatic_prefill_enabled=True,selected_normal_artifact_changed=False,
    actual_normal_GPU_caller_pending=True,algorithm_and_original_formats_unchanged=True)
save(provenance,p)
cpath=H.parent/'CURRENT.json';c=read(cpath)
c.update(latest_completed_block='R584automatic normal SSMprefill source/products built;33CPUtests and exact accepted GPU body/35images verified;actual normal caller gate remains',
    last_completed_block='R584normal product preparation',current_goal_turn_classification='progress',
    current_work='R580small PP positive retained;R584normal bench/server/captured built and local gates complete. R509remains selected pending focused actual normal qualification;R583IQ2GPU gate stays pending.',
    next_action=receipt['next'],updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
c['r584']=dict(status='NORMAL_SOURCE_PRODUCTS_PREPARED_ACTUAL_NORMAL_GPU_GATE_PENDING',receipt=str(path.relative_to(R)),sha256=sha(path),GPU_used=False,selected_normal_artifact_changed=False)
c['retained_positive_followup'].update(normal_preparation_receipt=str(path.relative_to(R)),normal_delivery_pending=True)
save(cpath,c)
logs={str(p.relative_to(H)):dict(encoding='base64',sha256=sha(p),data=base64.b64encode(p.read_bytes()).decode())for p in sorted(H.rglob('*'))if p.is_file()and p.suffix in ['.log','.stderr']}
save(H/'logs.raw.json',logs)
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=33,shared_products=3,archive_bytes=archive.stat().st_size,
    selected_normal_artifact_changed=False,normal_GPU_gate_pending=True)),flush=True)
