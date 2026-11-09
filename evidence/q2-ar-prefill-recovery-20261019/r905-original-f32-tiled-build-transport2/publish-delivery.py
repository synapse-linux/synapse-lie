# SPDX-License-Identifier: MIT
"""Publish the actual masked build and byte-checked ISA, not GPU success."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];C=H.parent/'r905-original-f32-tiled-build-retry'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');b=read(root/'build-result.json');isa=read(H/'isa-audit.json')
assert v['passed']and v['external_passed']and b['passed']and isa['passed']
assert read(H/'actual-numerical-driver-result.json')['actual_child_exit_code']==0
assert read(C/'actual-numerical-driver-result.json')['actual_child_exit_code']==255
assert sha(H/'window-plan.json')==sha(C/'window-plan.json')
assert b['new_image_sha256']==isa['module_sha256']
obs=read(root/'fixture.observations.json');temps=[value for x in obs for key,value in x['sensors'].items()if key.startswith('k10temp/temp')and key.endswith('_input')]
assert temps and max(temps)<=100000
value=dict(passed=True,schema='lie.original-f32-tiled-masked-build-delivery.v1',plan_sha256=sha(H/'window-plan.json'),source_commit=p['source_commit'],
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],artifact_hashes_verified=v['artifact_hashes_verified'],external_retirement_passed=True,
 compile_units=2,client_links=2,new_module_bytes=isa['module_bytes'],new_module_sha256=b['new_image_sha256'],
 clients={role:{k:x[k]for k in ('path','sha256','bytes')}for role,x in b['clients'].items()},
 original_numerical_images_preserved=True,client_image_counts={role:len(x['embedded_image_sha256'])for role,x in b['clients'].items()},
 ISA_function_bytes_coverage_verified=True,static_ISA_sha256=sha(H/'isa-audit.json'),
 shader_profiles=[{k:x[k]for k in ('metadata','F32_FMA_operations_including_VOPD','wide128_global_load_packets','static_barrier_packets','byte_size')}for x in isa['kernels']],
 remote_CPU_peak_C=max(temps)/1000,initial_local_E2BIG_R904_preserved=True,initial_SSH_timeout_255_R905_preserved=True,
 successful_transport_reuses_same_frozen_plan_and_sources=True,GPU_masked=True,actual_GPU_launch=False,model_inference=False,
 numerical_GPU_qualified=False,speed_measured=False,normal_default_changed=False,leases=[],ports=[],future_grant=False)
value['public_report_sha256']=sha(R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-TILED-BUILD-R905.md')
value['publisher_source_sha256']=sha(Path(__file__))
(H/'delivery.json').write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps({k:value[k]for k in ('passed','artifact_hashes_verified','compile_units','client_links','client_image_counts','new_module_bytes','remote_CPU_peak_C','actual_GPU_launch','numerical_GPU_qualified','speed_measured')}))
