# SPDX-License-Identifier: MIT
"""Retain the original source/object/host checks without claiming GPU evidence."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tarfile

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda value:json.dumps(value,indent=2)+'\n'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
build,isa,q=(read(H/n) for n in ('build-result.json','ISA-proof.json','qualifier-result.json'))
assert all(r['passed'] and not r['GPU_used'] for r in (build,isa,q))
assert isa['source_and_build_receipt_sha256']==sha(H/'build-result.json')
for n,d in q['source_sha256'].items():assert sha(R/n)==d,n
for pin in q['objects'].values():assert sha(R/pin['path'])==pin['sha256']
assert sha(R/q['fixture']['path'])==q['fixture']['sha256']
assert all(c['actual_exit_code']==c['expected_exit_code']==0 for c in q['commands'])
assert read(H/'build-refusals.json')['passed']
assert all(c['actual_exit_code']==c['expected_exit_code']==1 for c in read(H/'build-refusals.json')['cases'])
thermal=[read(H/n/'result.json') for n in ('build2-thermal','build3-thermal','qualifier-thermal','refusals-thermal')]
assert all(r['exit_code']==r['child_exit_code']==0 and r['reason'] is None for r in thermal)
assert read(H/'build-thermal/result.json')['exit_code']==1
peak=max(v for r in thermal for v in r['peak_c'].values());assert peak<98
logs={}
for p in sorted(H.rglob('*.log')):
    raw=p.read_bytes();logs[str(p.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'logs.raw.json').write_text(body(dict(encoding='base64-original-bytes',GPU_used=False,logs=logs)))
archive=H/'qualified-fixture.tar.zst'
assert not archive.exists()
subprocess.run(['tar','-I','zstd -3 -T1','-cf',str(archive),'-C',str((R/q['fixture']['path']).parent),'lie-q2-panel-native-qualify'],check=True)
p=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
with tarfile.open(fileobj=p.stdout,mode='r|') as tar:
    seen=[]
    for item in tar:
        assert item.isfile() and item.name=='lie-q2-panel-native-qualify'
        seen.append(hashlib.file_digest(tar.extractfile(item),'sha256').hexdigest())
assert p.wait()==0 and seen==[q['fixture']['sha256']]
spec=importlib.util.spec_from_file_location('native_review',R/'tools/qualification/review-q2-panel-native.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
record=dict(passed=True,state='ROW_COORDINATE_HOST_ISA_AND_EXACT_OBJECT_QUALIFIER_GPU_PENDING',
    GPU_used=False,model_inference=False,quality_assessed=False,normal_default_changed=False,
    hypothesis='Encode original expert/row coordinates outside the unchanged K loop; preserve exact code/scale/half2 addresses and original Q2/Q8 arithmetic.',
    parent_measured_scope=dict(run='lie-q2-panel-native-20261029-r563',native_us=44.24585194878472,panel_us=47.0040614453125,
        panel_latency_delta_percent=6.233826166847134,favorable_pairs=0,pairs=12),
    fixture=q['fixture'],objects=q['objects'],images=q['images'],image_role_purpose=q['image_role_purpose'],
    resources=isa['resources'],actual_native_panel_images_exact=isa['actual_original_native_and_panel_images_exact'],
    scalar_math_opcode_counts_identical=True,unchanged_other_functions=isa['unchanged_other_functions'],
    original_fourteen_argument_ABI=True,original_K_loop_reduction_tail_inactive_math_unchanged=True,
    actual_CTests=6,normal_and_ASan_UBSan_LSan=True,graph_refusals_per_test=40,
    full_tensor_address_fields_per_map_case=188743680,actual_three_loader_argument_sets_per_map_case=737280,
    wrong_field_mutants_per_map_case=3,actual_reader_tests=5,actual_wrong_build_refusals=3,
    typed_original_blocks_constructed=True,original_test_sources_retained=True,
    source_composition=q['source_composition'],source_sha256=q['source_sha256'],
    planned_GPU=dict(full_array_pairs=729,timed_full_array_pairs=672,encoded_FP64_witnesses=4560,full_pack_pairs=1,
        changed_graph_replays=3,graphs=3,kernel_nodes=99,edges=96,captured_raw_arguments=1374,source_patches=3,
        raw_array_uncompressed_bytes=review.RAW_BYTES,timing_graph_calls=48,repeats=4,conditioning_graphs=2,
        warmup_pairs=2,measured_pairs=12,source_bytes=330301440,normal_cases=6,refused_launches=4),
    GPU_full_outputs_qualified=False,GPU_graph_qualified=False,GPU_timing_measured=False,
    full_model_memory_saving_bytes=0,MTP_optimization_paused=True,CPU_peak_c=peak,CPU_limit_c=98,
    GPU_visibility='masked',max_jobs=2,nice=10,initial_missing_include_build_failure_retained=True,
    build_record_sha256=sha(H/'build-result.json'),ISA_record_sha256=sha(H/'ISA-proof.json'),
    qualifier_record_sha256=sha(H/'qualifier-result.json'),logs_sha256=sha(H/'logs.raw.json'),
    archive=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,stream_verified=True),
    achieved_bandwidth=None,performance_measured=False,normal_selected='R509/R520',future_grant=False)
dest=R/'docs/development/validation/qwen-q2-panel-row-coordinate-preparation-2026-10-29.json'
dest.write_text(body(record))
current=H.parent/'CURRENT.json';state=read(current)
state['latest_completed_block']='R564 row-coordinate-only Q2panel preparation:6normal/sanitizer CTests/5rejecting reader tests/3wrongbuild refusals;exact original addresses/math,ISA527to515packets/VGPR79to83. Exact-object qualifier ready;GPU numerics/timing pending,normalR509/R520/MTPpause unchanged.'
state['r564']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),GPU_used=False,full_model_memory_saving_bytes=0)
state['next']='Existing P03:qualify R564 complete native/row-coordinate GPU outputs/graphs and matched48bank timing,then decide on single-layout compatibility;no model retry before component evidence.'
current.write_text(body(state))
print(json.dumps(dict(passed=True,fixture=record['fixture'],archive_bytes=archive.stat().st_size,
    resources=record['resources'],CPU_peak_c=peak,GPU_used=False)),flush=True)
