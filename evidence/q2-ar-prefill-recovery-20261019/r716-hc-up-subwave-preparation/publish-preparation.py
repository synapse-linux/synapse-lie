# SPDX-License-Identifier: MIT
"""Retain preparation evidence without calling it GPU or performance proof."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
sys.path.insert(0, str(R / 'tools/qualification'))
from amdgpu_function_isa import count_function
from hip_codeobjects import extract_codeobjects
read = lambda path: json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
mapping, audit = read(H / 'schedule-checks.json'), read(H / 'static-audit.json')
final = read(H / 'imported-control-audit.json')
entry = read(H / 'entry-checks.json')
assert mapping['passed'] and audit['passed'] and final['passed']
assert entry['passed'] and entry['record']['actual_object_launches_intercepted'] == 16
assert entry['record']['refusals_before_enqueue'] == 54
assert final['actual_selected_native_object_imported'] and final['full_native_image_exact']
assert final['candidate_full_functions_and_metadata_unchanged'] and final['actual_host_link_exit'] == 0
for name, digest in mapping['source_sha256'].items():
    assert sha(R / name) == digest
for name, digest in entry['source_sha256'].items():
    assert sha(R / name) == digest
entry_images = {}
expected_images = sorted(item['sha256'] for item in final['images'].values())
for mode in ('normal', 'sanitized'):
    binary = R / ('build/hc-up-subwave-entry-r716/hc-up-subwave-entry-' + mode)
    folder = H / ('entry-' + mode + '-images')
    images = sorted(folder.glob('*.hsaco')) if folder.exists() else extract_codeobjects(binary, folder)
    assert len(images) == 2 and sorted(sha(path) for path in images) == expected_images
    entry_images[mode] = dict(binary=str(binary.relative_to(R)), sha256=sha(binary),
        full_images=[dict(path=str(path.relative_to(R)), sha256=sha(path)) for path in images])
assert (H / 'native-control.inc').read_bytes() == (R / 'tools/qualification/hc_pair/reference_up.inc').read_bytes()
native_image = R / final['images']['native']['path']
actual_native = {}
for row in audit['native_controls']:
    symbol = row['symbol']
    role = 'witness' if 'ILb1E' in symbol else 'normal'
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '--mcpu=gfx1151', '-d',
        '--disassemble-symbols=' + symbol, str(native_image)], text=True)
    (H / ('selected-' + role + '-ISA.txt')).write_text(text)
    actual_native[role] = count_function(native_image, symbol, text)
    assert actual_native[role]['full_function_byte_coverage']
sources = ['tools/qualification/hc-up-subwave-map.h', 'tools/qualification/test-hc-up-subwave-map.c',
    'tools/qualification/hc_up_subwave/CMakeLists.txt', 'tools/qualification/hc-up-subwave-compose.py',
    'tools/qualification/hc-up-subwave-probe.hip', 'tools/qualification/hc_up_subwave_kernel/CMakeLists.txt',
    'tools/qualification/hc-up-subwave-binding.h', 'tools/qualification/hc-up-subwave-entry.c',
    'tools/qualification/test-hc-up-subwave-entry.cpp', 'tools/qualification/hc_up_subwave_entry/CMakeLists.txt',
    'kernels/hip/qwen_flash/scalar.hpp', 'tools/qualification/hc_pair/reference_up.inc']
sources += [str(path.relative_to(R)) for path in H.glob('*.py')]
result = dict(passed=True, stage='private_numerical_preparation', CPU_only=True, GPU_used=False,
    source_run=audit['source_run'], source_review_sha256=audit['source_review_sha256'],
    current_reached_operator='HcScalarUpMixKernel<false>', retained_pricing=audit['retained_operator_pricing'],
    hypothesis='Two physical 16-lane output owners retain two original lane chains and the native first XOR16 addition',
    reference_source='tools/qualification/hc_pair/reference_up.inc',
    reference_source_sha256=sha(H / 'native-control.inc'),
    candidate_source='tools/qualification/hc-up-subwave-compose.py',
    actual_qualification_entry='lie_qualify_hcu_submit', HIP_bridge='lie_qualify_hcu_subwave', actual_model_caller=None,
    format_difference='None: original F16 weights and F32 low/norm/injection values',
    C17_coordinate_and_ordered_addition_tree_checks=2,
    private_HIP_build_passed=True, native_control_imported_without_recompilation=True,
    standalone_recompiled_control_not_used=True, complete_native_image_verified=True,
    candidate_metadata=audit['ISA']['candidate-normal']['full_metadata'],
    candidate_ISA=audit['ISA']['candidate-normal']['ISA'], selected_normal_ISA=actual_native['normal'],
    actual_host_link_passed=True, link_only_proof_executable_executed=False,
    actual_host_entry_executables_executed=True, entry_checks=entry, entry_full_images=entry_images,
    enqueue_argument_interception_pending=False, complete_GPU_oracle_pending=True,
    actual_GPU_launch_verified=False, GPU_operator_times_measured=False, model_PP_TG_measured=False,
    source_sha256={name: sha(R / name) for name in sources},
    normal_model_default_changed=False, current_R715_frozen_sources_unchanged=True,
    MTP_optimization_paused=True, future_grant=False, goal_complete=False)
(H / 'preparation.json').write_text(json.dumps(result, indent=2) + '\n')
(R / 'docs/development/validation/qwen-hc-up-subwave-preparation-r716-2026-11-01.json').write_bytes((H / 'preparation.json').read_bytes())
old = result['selected_normal_ISA']['instruction_packets']
new = result['candidate_ISA']['instruction_packets']
text = f'''<!-- SPDX-License-Identifier: MIT -->
# R716: private C1 HC-up/mix subwave preparation

A distinct private numerical instance is implemented and compiled for gfx1151.
Four focused normal/ASan/UBSan/LSan tests,source composition,actual host link,
compiled-entry interception and complete native-image import pass. GPU numerics,launches,complete operator
timing and original-model PP/TG remain untested. Normal R654 is unchanged;
the independent R715 full256K model comparison continues under its own plan.

## Measured priority and exact source

Closed R702's ordinary-AR trace reaches97 HcScalarUpMixKernel calls per actual
decode step:3.210715ms in OFF and3.204765ms in ON. This is about8.62% of OFF
kernel time,not a new throughput measurement or bandwidth ceiling. Original
F16 weight shape is10240x320,with F32 low320 and normalized4x2560 values.
The current HcMixPrepared caller is already fused;no new fusion is claimed.
It is distinct from R707's negative HC-down row-pair and the existing R2..R8
MTP input-row batching,which are not retried here.

Reference source is the exact first-party Gufo-derived scalar fusion retained
at tools/qualification/hc_pair/reference_up.inc,SHA256
`{result['reference_source_sha256']}`;it matches the selected R714 source.
MIT attribution remains in the source and third_party/gufo-NOTICE. No DS4 or
sibling-workspace code is imported. Candidate generation is reversible and
keeps the injection suffix byte-identical.

## One scheduling hypothesis

Native:320 blocks x256 threads,one output per32-lane wave.
Candidate:160 blocks x256 threads,two outputs per32-lane wave.
Each16-lane group retains separate low/high original lane accumulators:

    low_lane = physical_lane % 16
    high_lane = low_lane + 16
    low  = original ordered FMA chain for low_lane
    high = original ordered FMA chain for high_lane
    sum = rounded_f32(low + high)
    sum = XOR8, XOR4, XOR2, XOR1 additions within this16-lane group

The first add is exactly the original lower lane's XOR16 add. The synthetic
C17 proof covers819200 coordinates,all2560 single output/injection owners,
all16 ordered32-leaf reduction trees and the partial final K group. Low/high
FMA chains retain their12/8 values. Original F16 weights,F32 accumulation,
four-stream sigmoid/mix order and the ten-block injection path stay unchanged.
No new weight mirror,quantization,F32-to-F16 narrowing or allocation is added.
This is an index/tree proof,not an executed GPU numerical oracle.

## Actual static gate and its limit

The initial standalone control recompilation differs from the selected
functions by24 bytes with identical full metadata. That initial source,
objects,images,logs and mismatch remain. It is not used as the comparator.
The corrected link imports the actual R654 hc_scalar_up_mix.hip.o unchanged;
both full embedded images match their expected bytes. The private candidate's
complete functions/metadata remain identical between the two builds. The
link-only proof executable was not executed. Separate normal/sanitized entry
executables now intercept16 actual-object launches per mode,checking all seven
pointer positions,the real function keys,320/160-block grids,256threads and
the same stream. Enqueue failures propagate. The C17 span owner refuses54
bad bindings per mode before launch,covering missing/short/misaligned/
overflowed/overlapping spans and disabled optional outputs. GPU launch/config/
last-error calls are intercepted;no kernel executes. This does not replace
GPU numerics or actual device-argument/graph verification.

| Complete normal function | Actual native | Private candidate |
|---|---:|---:|
| Static instruction packets | {old} | {new} |
| Used VGPR | 44 | 67 |
| LDS bytes | 128 | 128 |
| Private scratch / spills | 0 | 0 |
| Fixed launch blocks | 320 | 160 |
| Threads per block | 256 | 256 |

Higher per-thread register use and half as many physical waves can change
scheduling or memory delivery. Neither static counts nor fewer blocks prove
a speedup,occupancy benefit,less physical traffic or a hardware ceiling.

## Remaining gates

- Completed:actual compiled seven-pointer entry/refusal/enqueue-error recorder
  on CPU,including ASan/UBSan/LSan. Device-side launch/arguments remain unverified.
- Full native/candidate/gate/injection arrays,FP64 witnesses,guards,tails,
  changed-input graphs and complete loaded-image checks in a bounded GPU fixture.
- Matched complete-operator ABBA over distinct F16 weight banks,preserving all
  warmups and slow samples;no model-rate prediction from component times.
- Only after a supported operator result:shared C17 C1-AR caller,actual model
  dispatch and unchanged PP2048/TG128 corpus-walk. Prefill,MTP and other shapes
  keep their native route. No model selector or future GPU window is granted.

R715 is still active;no R716 remote stage,job,FD,waiter,reservation or GPU run
has occurred. This preparation does not close P01/P05 or2300PP/37ordinaryAR.
'''
(D / 'HC-UP-SUBWAVE-PREPARATION-R716.md').write_text(text)
print(json.dumps(dict(passed=True, private_implemented=True, GPU_used=False,
    actual_model_caller=False, performance_assessed=False, selected_packets=old, candidate_packets=new)), flush=True)
