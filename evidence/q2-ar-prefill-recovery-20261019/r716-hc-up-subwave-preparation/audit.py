# SPDX-License-Identifier: MIT
"""Price the reached HC operator and compare complete selected function bytes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def metadata(path):
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    return {entry['.name']: entry for entry in yaml.safe_load(
        text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}


assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
assert read(H / 'schedule-checks.json')['passed']
build = read(H / 'kernel-build.json')
assert build['passed'] and not build['GPU_used']
prior = read(H.parent / 'r706-hc-down-rowpair-preparation/static-audit.json')
assert prior['passed'] and prior['source_run'] == 'lie-ssm-group8-model256k-20261101-r702'
closed = H.parent / 'r702-ssm-group8-model256k'
plan = read(closed / 'window-plan.json')
root = closed / plan['label']
strong = read(root / 'strong-closure.json')
assert read(closed / 'publication-verification.json')['passed']
assert sha(root / 'independent-review.json') == prior['source_review_sha256'] == strong['artifact_hashes']['independent-review.json']
prices = [row for row in prior['current_operator_prices'] if row['operator'] == 'HcScalarUpMixKernel']
assert len(prices) == 2 and all(row['calls_per_actual_step'] == 97 for row in prices)
archive = R / 'build/ssm-grid4-normal-r654/libgufo_qwen38_flash_next.a'
assert sha(archive) == '88938a63b0cadfb6b41de1c598fea82ce40cbd468f568d40a6755103b46158d2'
selected = H / 'selected-hc_scalar_up_mix.hip.o'
if not selected.exists():
    selected.write_bytes(subprocess.check_output(['ar', 'p', str(archive), 'hc_scalar_up_mix.hip.o']))
objects = {'selected': selected}
assert len(build['objects']) == 1
for name, digest in build['objects'].items():
    assert sha(R / name) == digest
    objects['private'] = R / name
images, md = {}, {}
for role, path in objects.items():
    folder = H / (role + '-images')
    found = sorted(folder.glob('*.hsaco')) if folder.exists() else extract_codeobjects(path, folder)
    assert len(found) == 1
    images[role] = found[0]
    md[role] = metadata(found[0])
actual_normal = H.parent / 'r654-ssm-grid4-normal-preparation/normal-complete-images/co12.hsaco'
assert sha(actual_normal) == sha(images['selected'])
assert len(md['selected']) == 2 and len(md['private']) == 4
native = []
for symbol, info in md['selected'].items():
    assert symbol in md['private'] and 'HcScalarUpMixKernel' in symbol
    _, length, raw = function_extent(images['selected'], symbol)
    _, other_length, other_raw = function_extent(images['private'], symbol)
    native.append(dict(symbol=symbol, complete_bytes_equal=length == other_length and raw == other_raw,
        full_metadata_equal=info == md['private'][symbol],
        selected_bytes=length, private_control_bytes=other_length,
        selected_sha256=hashlib.sha256(raw).hexdigest(), private_control_sha256=hashlib.sha256(other_raw).hexdigest()))
isa = {}
for symbol in md['private']:
    role = ('candidate-' if 'HcSubwaveUpMixKernel' in symbol else 'control-') + ('witness' if 'ILb1E' in symbol else 'normal')
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '--mcpu=gfx1151', '-d',
        '--disassemble-symbols=' + symbol, str(images['private'])], text=True)
    (H / (role + '-ISA.txt')).write_text(text)
    item = count_function(images['private'], symbol, text)
    assert item['full_function_byte_coverage'] and md['private'][symbol]['.wavefront_size'] == 32
    isa[role] = dict(ISA=item, full_metadata=md['private'][symbol])
unchanged = all(row['complete_bytes_equal'] and row['full_metadata_equal'] for row in native)
record = dict(passed=True, CPU_only=True, GPU_used=False, actual_model_requests=0,
    source_run=plan['label'], source_review_sha256=sha(root / 'independent-review.json'),
    retained_operator_pricing=prices, pricing_is_not_a_new_timing=True,
    selected_archive_sha256=sha(archive), native_controls=native,
    selected_native_full_functions_and_metadata_exact=unchanged,
    objects={role: dict(path=str(path.relative_to(R)), sha256=sha(path)) for role, path in objects.items()},
    images={role: dict(path=str(path.relative_to(R)), sha256=sha(path)) for role, path in images.items()},
    ISA=isa, C17_schedule_checks=read(H / 'schedule-checks.json'),
    private_kernel_implemented=True, model_caller_implemented=False,
    actual_private_GPU_launch_verified=False, GPU_numerics_verified=False,
    complete_operator_time_measured=False, model_PP_TG_measured=False,
    new_precision_narrowing=False, physical_bandwidth_or_occupancy_measured=False,
    normal_default_changed=False, future_grant=False,
    next='Require the actual selected native object if standalone parity differs; then finish binding/graph/FP64/full-output qualification before a separately admitted GPU comparison.')
(H / 'static-audit.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, native_function_parity=unchanged,
    functions={role: dict(packets=value['ISA']['instruction_packets'],
        VGPR=value['full_metadata']['.vgpr_count'], LDS=value['full_metadata']['.group_segment_fixed_size'],
        scratch=value['full_metadata']['.private_segment_fixed_size']) for role, value in isa.items()},
    performance_assessed=False)), flush=True)
