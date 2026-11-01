# SPDX-License-Identifier: MIT
"""Bind current HC AR costs, the real native object, and private compilation."""
import collections
import csv
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
Q = E / 'r702-ssm-group8-model256k'
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metadata(path):
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    return {x['.name']: x for x in yaml.safe_load(
        text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}


assert all(os.environ.get(k) == '-1' for k in
           ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
assert read(H / 'build-thermal/result.json')['exit_code'] == 0
assert read(H / 'tests-thermal/result.json')['exit_code'] == 0
assert read(Q / 'verification.json')['passed']
assert read(Q / 'publication-verification.json')['passed']
assert read(Q / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
plan = read(Q / 'window-plan.json')
run = Q / plan['label']
strong = read(run / 'strong-closure.json')
assert sha(run / 'independent-review.json') == strong['artifact_hashes']['independent-review.json']
review = read(run / 'independent-review.json')
intake = read(Q / 'intake.json')
assert review['passed'] and intake['all_trace_rows_accounted'] and intake['unclassified_ns'] == 0
source_digests = {}
targets = {'HcDownF16VecKernel': (97, (163840, 1, 1, 512, 1, 1)),
           'HcScalarUpMixKernel': (97, (81920, 1, 1, 256, 1, 1))}
shape_fields = ('Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z',
                'Workgroup_Size_X', 'Workgroup_Size_Y', 'Workgroup_Size_Z')
prices = []
for profile in review['profiles']:
    arm = 'ON' if profile['candidate'] else 'OFF'
    trace = run / profile['path']
    assert sha(trace) == profile['sha256'] == strong['artifact_hashes'][profile['path']]
    source_digests[str(trace.relative_to(R))] = sha(trace)
    steps, chunks = 0, 0
    seen, sums = collections.Counter(), collections.Counter()
    with trace.open() as stream:
        for row in csv.DictReader(stream):
            if '::EmbedKernel(' in row['Kernel_Name']:
                tokens = int(row['Grid_Size_X']) // 256
                assert int(row['Grid_Size_X']) % 256 == 0 and tokens in (1, 2048)
                if tokens == 1: steps += 1
                else:
                    assert not steps
                    chunks += 1
            if not steps:
                continue
            for name, (_, geometry) in targets.items():
                if name in row['Kernel_Name']:
                    assert tuple(int(row[k]) for k in shape_fields) == geometry
                    seen[name] += 1
                    sums[name] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
    assert steps == 1 and chunks == 128
    raw = run / ('1-profile-candidate-262144.jsonl' if profile['candidate']
                 else '0-profile-control-262144.jsonl')
    assert sha(raw) == strong['artifact_hashes'][raw.name]
    source_digests[str(raw.relative_to(R))] = sha(raw)
    catalogs = []
    with raw.open() as stream:
        for line in stream:
            value = json.loads(line)
            if value.get('event') == 'kernel_dispatch': catalogs.append(value['kernel_plan'])
    assert len(catalogs) == 1 and catalogs[0]['host_dispatch_observed']
    down = [v for v in catalogs[0]['entries'] if v['phase'] == 'decode'
            and v['storage_type'] == 1 and v['m'] == 320 and v['k'] == 10240
            and v['dispatch_count']]
    assert {v['name']: v['dispatch_count'] for v in down} == {
        'hc.attn.down': 48, 'hc.ffn.down': 48, 'head.down': 1}
    assert all(v['observed_route_mask'] == '0000000000000002' for v in down)
    for name, (count, _) in targets.items():
        assert seen[name] == count
        measured = next(v for v in intake['kernels'] if v['arm'] == arm and
                        v['phase'] == 'decode' and v['short_name'] == name)
        assert measured['calls'] == count and abs(measured['ms_per_unit'] - sums[name] / 1e6) < 1e-10
        weights = 320 * 10240 * 2
        inputs = 320 * 10240 * 4 if name == 'HcDownF16VecKernel' else 2560 * 320 * 4
        prices.append(dict(arm=arm, operator=name, calls_per_actual_step=count,
            elapsed_ns=sums[name], original_F16_weight_bytes_per_call=weights,
            original_F16_weight_bytes_per_step=weights * count,
            logical_F32_input_requests_per_call=inputs,
            source_weight_bytes_per_interval_GB_s=weights * count / sums[name],
            physical_DRAM_counter=False, physical_bandwidth_bound_verdict='UNVERIFIED'))

archive = R / 'build/ssm-grid4-normal-r654/libgufo_qwen38_flash_next.a'
assert sha(archive) == '88938a63b0cadfb6b41de1c598fea82ce40cbd468f568d40a6755103b46158d2'
selected_object = H / 'selected-small.hip.o'
if not selected_object.exists():
    selected_object.write_bytes(subprocess.check_output(['ar', 'p', str(archive), 'small.hip.o']))
objects = {'selected': selected_object}
database = read(R / 'build/hc-down-rowpair-r706/compile_commands.json')
for role, tail in [('original', '/qwen_flash/small.hip'), ('rowpair', '/hc-down-rowpair-probe.hip')]:
    item = next(v for v in database if v['file'].endswith(tail))
    args = item.get('arguments') or shlex.split(item['command'])
    objects[role] = Path(item['directory']) / args[args.index('-o') + 1]
images, md = {}, {}
for role, obj in objects.items():
    directory = H / (role + '-images')
    found = sorted(directory.glob('*.hsaco')) if directory.exists() else extract_codeobjects(obj, directory)
    assert len(found) == 1
    images[role] = found[0]
    md[role] = metadata(found[0])
assert md['selected'] == md['original']
assert set(md['selected']) < set(md['rowpair'])
added = set(md['rowpair']) - set(md['selected'])
assert len(added) == 1
candidate = next(iter(added))
assert 'HcDownRowPairF16Kernel' in candidate
native = next(name for name in md['selected'] if 'HcDownF16VecKernel' in name)
preserved = []
for name, info in md['selected'].items():
    assert md['rowpair'][name] == info
    _, size, raw = function_extent(images['selected'], name)
    for role in ('original', 'rowpair'):
        _, other_size, other_raw = function_extent(images[role], name)
        assert size == other_size and raw == other_raw, (role, name)
    preserved.append(dict(symbol=name, bytes=size, sha256=hashlib.sha256(raw).hexdigest()))
selected_image_pins = [v for v in
    (E / 'r654-ssm-grid4-normal-preparation/normal-complete-images').glob('*.hsaco')
    if sha(v) == sha(images['selected'])]
assert len(selected_image_pins) == 1
isa = {}
for role, symbol in [('native', native), ('rowpair', candidate)]:
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '--mcpu=gfx1151',
        '-d', '--disassemble-symbols=' + symbol, str(images['rowpair'])], text=True)
    (H / (role + '-ISA.txt')).write_text(text)
    isa[role] = count_function(images['rowpair'], symbol, text)
    assert isa[role]['full_function_byte_coverage']
    info = md['rowpair'][symbol]
    assert info['.wavefront_size'] == 32 and info['.private_segment_fixed_size'] == 0
    assert info['.vgpr_spill_count'] == info['.sgpr_spill_count'] == 0
    assert info['.group_segment_fixed_size'] == (64 if role == 'native' else 128)
    assert len(info['.args']) == 3 and info['.kernarg_segment_size'] == 24
    assert isa[role]['instructions'].get('s_barrier', 0) == 1

tests = (R / 'build/hc-down-rowpair-r706/Testing/Temporary/LastTest.log').read_text()
assert tests.count('Test Passed.') == 2
records = [json.loads(line) for line in tests.splitlines() if line.startswith('{')]
assert len(records) == 2 and records[0] == records[1]
assert records[0]['actual_entry_launches'] == 2 and records[0]['ordered_K_elements_per_row'] == 10240
assert records[0]['enqueue_error_preserved'] and records[0]['all_320_rows_covered']
machine = read(H / 'machine-order.json')
assert machine['passed'] and machine['actual_machine_loop_operands_checked']
assert machine['negative_machine_controls'] == 24
assert machine['source_sha256'] == sha(H / 'machine-order.py')
for role, digest in machine['source_assembly_sha256'].items():
    assert sha(H / (role + '-ISA.txt')) == digest
up_source = R / 'build/ssm-group8-model-r698/source/src/models/qwen38_flash_next/kernels/rocm/q2_hc_scalar_up_mix.inc'
assert up_source.read_bytes() == (R / 'tools/qualification/hc_pair/reference_up.inc').read_bytes()
assert 'constexpr unsigned kHidden = 2560, kRank = 320, kStreams = 4;' in up_source.read_text()
source_digests[str(up_source.relative_to(R))] = sha(up_source)
paths = ['kernels/hip/qwen_flash/small.hip', 'kernels/hip/qwen_flash/scalar.hpp',
    'kernels/hip/qwen_flash/hc_down_rowpair_entry.inc',
    'include/lie/qwen_hc_down_rowpair.h', 'src/models/qwen_hc_down_rowpair.c',
    'src/models/qwen_hc.c', 'tools/qualification/hc-down-rowpair-probe.hip',
    'tools/qualification/hc_down_rowpair/CMakeLists.txt', 'tests/test_qwen_hc_down_rowpair.cpp']
source_digests.update({name: sha(R / name) for name in paths})
record = dict(passed=True, CPU_only=True, GPU_used=False, actual_model_requests=0,
    source_run=plan['label'], source_plan_sha256=sha(Q / 'window-plan.json'),
    source_review_sha256=sha(run / 'independent-review.json'), sources_sha256=source_digests,
    source_step_divisor_from_embed=1, current_host_catalog_down_count=97,
    source_callers={'down': 'Executor::HcMixPrepared -> Dense -> SmallGemm, plus output head',
                    'up': 'Executor::HcMixPrepared -> HcScalarUpMix (already fused) with fixed callee geometry'},
    current_operator_prices=prices, original_weight_bytes_per_step_both_projections=1271398400,
    private_variant='hc.down.ar.rowpair.v1', selected_normal='R654', default_enabled=False,
    implemented=True, native_original_source_changed=False,
    model_caller_connected=False, model_caller_compiled=False,
    candidate_GPU_launch_verified=False, GPU_numerics_verified=False,
    complete_operator_time_measured=False, model_PP_TG_measured=False,
    CTests=2, CPU_record=records[0],
    objects={role: dict(path=str(obj.relative_to(R)), sha256=sha(obj)) for role, obj in objects.items()},
    images={role: dict(path=str(image.relative_to(R)), sha256=sha(image)) for role, image in images.items()},
    selected_normal_image=str(selected_image_pins[0].relative_to(R)),
    symbols=dict(native=native, candidate=candidate), native_functions_exact=preserved,
    resources={role: md['rowpair'][symbol] for role, symbol in [('native', native), ('rowpair', candidate)]},
    ISA=isa, machine_arithmetic_order_audit_complete=True,
    machine_order_sha256=sha(H / 'machine-order.json'), negative_machine_controls=24,
    hypothesis='Two independent OUTPUT rows share each original F32 input load in registers; all original F16 weights, per-row F32 arithmetic and wave/16-wave reduction are retained.',
    source_requests=dict(native_grid=320, candidate_grid=160, threads_both=512,
        weight_bytes_both=6553600, input_bytes_native=13107200, input_bytes_candidate=6553600,
        output_bytes_both=1280, physical_DRAM_traffic_measured=False),
    next='Qualify full GPU arrays/FP64/changed-input graphs and matched complete-operator timings before any model integration; no new model-rate or default claim from this CPU/static checkpoint.',
    expected_speedup=None, MTP_optimization_paused=True, future_grant=False)
if (H / 'static-audit.json').exists() and not (H / 'static-audit-initial.json').exists():
    (H / 'static-audit-initial.json').write_bytes((H / 'static-audit.json').read_bytes())
(H / 'static-audit.json').write_text(json.dumps(record, indent=2) + '\n')
with (H / 'source-prices.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(prices[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(prices)
print(json.dumps(dict(passed=True, CPU_only=True, CTests=2,
    native_functions_exact=len(preserved), candidate_GPU_launch_verified=False,
    resources={role: {key: value for key, value in info.items() if key in
        ('.vgpr_count', '.sgpr_count', '.group_segment_fixed_size', '.private_segment_fixed_size')}
        for role, info in record['resources'].items()})))
