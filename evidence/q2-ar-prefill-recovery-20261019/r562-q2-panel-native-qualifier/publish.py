# SPDX-License-Identifier: MIT
"""Freeze the local scalar qualifier; do not report unexecuted GPU checks."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tarfile

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda x:json.dumps(x,indent=2)+'\n'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
build=read(H/'build-result.json')
assert build['passed'] and build['attempt']==3 and not build['GPU_used']
for name,digest in build['source_sha256'].items():assert sha(R/name)==digest,name
for pin in build['objects'].values():assert sha(R/pin['path'])==pin['sha256']
assert sha(R/build['fixture']['path'])==build['fixture']['sha256']
assert all(c['actual_exit_code']==c['expected_exit_code']==0 for c in build['commands'])
assert read(H/'build-refusals.json')['passed']
for r in read(H/'build-refusals.json')['cases']:assert r['actual_exit_code']==r['expected_exit_code']==1
assert read(H/'reader2-thermal/result.json')['exit_code']==0
assert 'Ran 5 tests' in (H/'reader2-thermal/command.log').read_text()
assert (H/'reader2-thermal/command.log').read_text().rstrip().endswith('OK')
thermal=[read(H/n/'result.json') for n in ('build-thermal','build2-thermal','build3-thermal','reader-thermal','reader2-thermal','build-refusals-thermal')]
assert all(r['exit_code']==r['child_exit_code']==0 and r['reason']is None for r in thermal)
peak=max(v for r in thermal for v in r['peak_c'].values());assert peak<98
logs={}
for p in sorted(H.rglob('*.log')):
    raw=p.read_bytes();logs[str(p.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'logs.raw.json').write_text(body(dict(encoding='base64-original-bytes',GPU_used=False,logs=logs)))
archive=H/'qualified-fixture.tar.zst'
if not archive.exists():
    subprocess.run(['tar','-I','zstd -3 -T1','-cf',str(archive),'-C',str((R/build['fixture']['path']).parent),'lie-q2-panel-native-qualify'],check=True)
p=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
with tarfile.open(fileobj=p.stdout,mode='r|') as tar:
    seen=[]
    for item in tar:
        assert item.name=='lie-q2-panel-native-qualify' and item.isfile()
        seen.append(hashlib.file_digest(tar.extractfile(item),'sha256').hexdigest())
assert p.wait()==0 and seen==[build['fixture']['sha256']]
spec=importlib.util.spec_from_file_location('native_review',R/'tools/qualification/review-q2-panel-native.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
new_sources=['tools/qualification/q2-panel-native-gpu.cpp','tools/qualification/q2-panel-native-graph.h',
    'tools/qualification/test-q2-panel-native-graph.c','tools/qualification/capture-loaded-three-main.cpp',
    'tools/qualification/q2_panel_native_gpu/CMakeLists.txt','tools/qualification/review-q2-panel-native.py',
    'tools/qualification/test-q2-panel-native-review.py','tools/qualification/q8-qualification-common.hpp',
    'tools/qualification/capture-loaded-hip-code.hpp','tools/qualification/review-q2-weight-panel.py',
    'tools/qualification/review-q2-code-reuse.py','tools/qualification/q2-array-oracle.py',
    'tools/qualification/review-attention-mask-union-run.py','src/models/qwen_moe_vector.c',
    'src/models/qwen_hc_state.c','src/models/qwen_routed.c']
record=dict(passed=True,state='EXACT_OBJECT_SCALAR_QUALIFIER_HOST_REVIEW_READY_GPU_PENDING',
    GPU_used=False,model_inference=False,quality_assessed=False,normal_default_changed=False,
    fixture=build['fixture'],numerical_objects_recompiled=False,objects=build['objects'],
    complete_linked_images_exact=True,images=build['images'],image_role_purpose=build['image_role_purpose'],
    actual_CTests=2,normal_and_ASan_UBSan_LSan=True,actual_graph_refusals_per_test=40,
    actual_reader_tests=5,actual_wrong_build_refusals=3,
    planned_GPU=dict(full_array_pairs=729,timed_full_array_pairs=672,encoded_FP64_witnesses=4560,
        full_pack_pairs=1,changed_graph_replays=3,graphs=3,kernel_nodes=99,edges=96,
        captured_raw_arguments=1374,source_patches=3,raw_array_uncompressed_bytes=review.RAW_BYTES,
        timing_graph_calls=48,repeats=4,conditioning_graphs=2,warmup_pairs=2,measured_pairs=12,
        source_bytes=330301440,normal_cases=6,refused_launches=4),
    GPU_full_outputs_qualified=False,GPU_graph_qualified=False,GPU_timing_measured=False,
    full_model_memory_saving_bytes=0,MTP_optimization_paused=True,
    CPU_peak_c=peak,CPU_limit_c=98,GPU_visibility='masked',max_jobs=2,nice=10,
    source_sha256={n:sha(R/n) for n in new_sources},
    build_record_sha256=sha(H/'build-result.json'),logs_sha256=sha(H/'logs.raw.json'),
    archive=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,stream_verified=True),
    next='A separately frozen bounded GPU fixture with live ownership/resource checks, complete independent CPU review and strong closure/release; no model run.',future_grant=False)
dest=R/'docs/development/validation/qwen-q2-panel-native-qualifier-2026-10-29.json'
dest.write_text(body(record))
current=H.parent/'CURRENT.json';state=read(current)
state['latest_completed_block']='R562 exact-object scalar Q2panel qualifier built:3fullimages/2graph CTests/5rejecting reader tests/3wrongbuild refusals. Full729GPU pairs/4560FP64/changedgraphs/48bank timing remain pending;no GPUwindow admitted.'
state['r562']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),GPU_used=False,full_model_memory_saving_bytes=0)
current.write_text(body(state))
print(json.dumps(dict(passed=True,fixture=record['fixture'],archive_bytes=archive.stat().st_size,
    planned_raw_bytes=review.RAW_BYTES,CPU_peak_c=peak,GPU_used=False)),flush=True)
