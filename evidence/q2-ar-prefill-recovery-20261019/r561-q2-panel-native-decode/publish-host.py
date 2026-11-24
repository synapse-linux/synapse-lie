# SPDX-License-Identifier: MIT
"""Freeze the tested private loader and publish only executed host/ISA evidence."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda x:json.dumps(x,indent=2)+'\n'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


assert all(os.environ.get(k)=='-1' for k in (
    'HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
cpu,hip,isa,parent=(read(H/n) for n in ('CPU-receipt.json','HIP-receipt.json','ISA-proof.json','selected-parent-binding.json'))
assert all(x['passed'] and not x['GPU_used'] for x in (cpu,hip,isa,parent))
assert hip['CPU_receipt_sha256']==sha(H/'CPU-receipt.json')
assert isa['source_and_build_receipt_sha256']==sha(H/'HIP-receipt.json')
assert isa['audit_script_sha256']==sha(H/'audit-ISA.py')
for name,digest in hip['source_sha256'].items():
    assert sha(R/name)==digest,name
log=(H/'CPU-attempt4/CTest.log').read_text()
events=[json.loads(line) for line in re.findall(r'^\d+: (\{.*\})$',log,re.M)]
assert len(events)==4 and all(e['passed'] and not e['GPU_used'] for e in events)
for e in events:
    if 'full_tensor_address_checks' in e:
        assert e['full_tensor_address_checks']==70778880 and e['actual_native_loader_input_pairs']==737280
        assert e['wrong_field_mutants']==3 and not e['numeric_reduction_tested']
    else:
        assert e['actual_entry_launches']==8 and e['refusals']==48 and e['exact_kernel_arguments']==14
raw={}
for p in sorted(H.rglob('*.log')):
    data=p.read_bytes()
    raw[str(p.relative_to(H))]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                                  base64=base64.b64encode(data).decode())
(H/'CPU-and-compiler-logs.raw.json').write_text(body(dict(
    encoding='base64-original-bytes',logs=raw,failed_attempts_preserved=True,GPU_used=False)))

files=[R/o['path'] for o in hip['objects'].values()]
files += [R/e['image_path'] for e in isa['entries'].values()]
B=R/hip['build']
files += [B/n for n in ('q2-panel-native-dot-body.inc','q2-panel-rowmajor-dot-body.inc','q2-panel-dot-source.json')]
files += [H/'candidate-images/co00.hsaco',R/'build/q2-panel-native-decode-r561-hip1/q2-panel-native-dot-body.inc']
archive=H/'native-loader-objects.tar.zst'
assert not archive.exists(), 'Preserve the previous frozen archive'
manifest={str(p.relative_to(R)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
subprocess.run(['tar','-I','zstd -3 -T1','-cf',str(archive),'-C',str(R),'--',*manifest],check=True)
p=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
seen=set()
with tarfile.open(fileobj=p.stdout,mode='r|') as tar:
    for member in tar:
        assert member.isfile() and member.name in manifest and member.name not in seen
        stream=tar.extractfile(member)
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
        assert member.size==manifest[member.name]['bytes'] and digest==manifest[member.name]['sha256']
        seen.add(member.name)
assert p.wait()==0 and seen==set(manifest)
frozen=dict(passed=True,GPU_used=False,path=str(archive.relative_to(R)),sha256=sha(archive),
            bytes=archive.stat().st_size,members=manifest,stream_verified=True,model_payload=False)
(H/'frozen-objects.json').write_text(body(frozen))

thermal_names=['CPU-thermal/result.json','CPU-attempt2-thermal/result.json',
               'CPU-attempt3-thermal/result.json','CPU-attempt4-thermal/result.json',
               'HIP-attempt1-thermal/result.json','HIP-attempt2-thermal/result.json',
               'ISA-thermal/result.json','ISA-attempt2-thermal/result.json',
               'ISA-compact-thermal/result.json','ISA-final-thermal/result.json',
               'parent-binding-thermal/result.json']
temperatures=[read(H/n) for n in thermal_names]
assert [r['exit_code'] for r in temperatures]==[1,1,0,0,0,0,1,0,0,0,0]
peak=max(v for r in temperatures for v in r['peak_c'].values())
assert peak<98
resources={role:{k:e['metadata'][v] for k,v in (
    ('VGPR','.vgpr_count'),('SGPR','.sgpr_count'),('LDS','.group_segment_fixed_size'),
    ('scratch','.private_segment_fixed_size'),('wave','.wavefront_size'),
    ('kernarg','.kernarg_segment_size'))}|dict(packets=e['ISA']['instruction_packets'])
    for role,e in isa['entries'].items()}
assert resources['control']['packets']==473 and resources['candidate']['packets']==527
record=dict(passed=True,state='PRIVATE_NATIVE_LOADER_HOST_AND_ISA_QUALIFIED_GPU_PENDING',
    hypothesis='Read original scalar Q2/Q8 operands directly from the existing lossless weight panel without changing the dot/reduction body.',
    target='gfx1151',language=dict(core='C17',numeric='C++20/HIP'),
    real_shape=dict(experts=512,active_slots=10,model_rows=1,stored_k=768,logical_k=640,m=2560,input_Q8_block_stride=32),
    source_contract=dict(stored_weights='Q2_K',activation='Q8_1',weight_block_bytes=84,
                         original_blocks_per_row=3,source_bytes=330301440,
                         fields='Raw code words, affine scales and original half2 bits; no requantization'),
    source_adaptation=dict(original_dot='kernels/hip/quantized_dot.hpp::vec_dot_q2_K_q8_1',
                          original_kernel='kernels/hip/qwen_flash/moe_vector.hpp::Q2DownRowsKernel<10,4,false>',
                          original_launcher='kernels/hip/qwen_flash/moe_vector.hip::launch',
                          candidate='tools/qualification/q2-panel-native-decode-probe.hip',
                          current_model_caller='Experts -> lie_hip_qwen_moe_vector -> fixed Q2 down',
                          private_entry_selected_by_model=False,upstream_ggml_pin='5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a'),
    CPU_tests=4,CPU_address_checks_per_case=70778880,CPU_loader_input_pairs_per_case=737280,
    wrong_field_mutants_per_case=3,refusals_per_entry_test=48,launches_per_entry_test=8,
    actual_arguments=14,actual_C17_planner=True,host_dot_arithmetic_replaced_by_argument_recorder=True,
    normal_and_ASan_UBSan_LSan_passed=True,selected_parent_scalar_machine_body_exact=True,
    complete_original_image_bound_to_R558_measured_client=True,
    same_static_arithmetic_operations_including_both_VOPD_slots=True,
    resources=resources,generic_map_packets=1742,compact_map_packets=527,
    failed_attempts=['Host compiler rejected unchanged HIP pragma',
                     'Host fixture omitted original HC planner dependency',
                     'Initial ISA checker counted one VOPD operation slot instead of both'],
    CPU_limit_c=98,CPU_peak_c=peak,GPU_visibility='masked',max_jobs=2,nice=10,
    GPU_used=False,GPU_numerics_qualified=False,GPU_graph_qualified=False,
    GPU_runtime_timing_measured=False,bandwidth_measured=False,model_inference=False,
    numerical_accuracy_or_quality_change=False,model_memory_saving_bytes=0,
    normal_default_changed=False,MTP_optimization_paused=True,
    next=['Full GPU output/encoded FP64 and rejecting oracle qualification',
          'Captured graph arguments, changed activations/routes/weights and retirement/failure checks',
          'Matched complete native/panel consumer timings and loaded image proof',
          'Other reached Q2 consumers before single-copy upload, lifetime and shared-plan admission'],
    receipts={n:dict(path=str((H/n).relative_to(R)),sha256=sha(H/n)) for n in (
        'CPU-receipt.json','HIP-receipt.json','ISA-proof.json','selected-parent-binding.json',
        'CPU-and-compiler-logs.raw.json','frozen-objects.json')},
    source_sha256=hip['source_sha256'],future_grant=False)
dest=R/'docs/development/validation/qwen-q2-panel-native-decode-preparation-2026-10-29.json'
dest.write_text(body(record))
current=H.parent/'CURRENT.json'
state=read(current)
assert state['latest_release']['label']=='lie-q2-panel-short-model256k-20261029-r559'
state['latest_completed_block']='R561 actual native Q2 loader host/HIP/ISA prepared:4normal/sanitizer tests,70.778880Maddresses/737280argument pairs;selected scalar body/metadata exact,compact panel527vs473packets,no spills. GPUfull-output/graph/timing and single-copy model upload remain pending.'
state['next']='Existing P03:full GPU native-panel scalar numerics/graphs/refresh/refusals/timing with rejecting oracles and loaded-image proof;then other reached Q2consumers before bounded single-copy upload/common-plan admission. NormalR509/R520 unchanged,MTPpaused,no GPUwindow admitted.'
state['r561']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),
                   GPU_used=False,GPU_numerics_qualified=False,model_memory_saving_bytes=0)
current.write_text(body(state))
print(json.dumps(dict(passed=True,record=str(dest.relative_to(R)),sha256=sha(dest),
                     frozen_archive_bytes=frozen['bytes'],CPU_peak_c=peak,GPU_used=False)))
