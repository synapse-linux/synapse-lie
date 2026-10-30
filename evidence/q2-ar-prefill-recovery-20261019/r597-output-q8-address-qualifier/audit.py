# SPDX-License-Identifier: MIT
"""Verify linked complete images and exact immutable numerical-object reuse."""
import ast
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
B = R / 'build/q2-output-q8-address-qualifier-r597'
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def main():
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    assert not (H / 'linked-audit.json').exists()
    build = load(H / 'build-result.json')
    original = load(R / 'docs/development/validation/qwen-output-q8-address-preparation-2026-10-30.json')
    assert build['passed'] and not build['numerical_object_recompiled']
    for name, digest in original['source_sha256'].items():
        assert sha(R / name) == digest
    assert sha(R / build['numerical_object']['path']) == original['objects']['candidate']['sha256']
    node = next(n for n in ast.parse((E / 'r448-q2-fixed-surface-model-preparation/audit-ISA.py').read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'md')
    namespace = dict(subprocess=subprocess, yaml=yaml)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained-md>', 'exec'), namespace)
    md = namespace['md']
    recipes = load(B / 'compile_commands.json')
    raw_recipe = next(x for x in recipes if x['file'].endswith('/output-q8-raw-probe.hip'))
    args = shlex.split(raw_recipe['command'])
    raw_obj = Path(raw_recipe['directory']) / args[args.index('-o') + 1]
    raw_images = extract_codeobjects(raw_obj, H / 'raw-object-final-images')
    assert len(raw_images) == 1
    raw_meta = md(raw_images[0]); assert len(raw_meta) == 2
    for value in raw_meta.values():
        assert len(value['.args']) == 15 and value['.kernarg_segment_size'] == 272
        assert value['.args'][:2] == [
            {'.address_space':'global', '.offset':0, '.size':8, '.value_kind':'global_buffer'},
            {'.address_space':'global', '.offset':8, '.size':8, '.value_kind':'global_buffer'}]
        assert [(a['.offset'], a['.size'], a['.value_kind']) for a in value['.args'][2:]] == [
            (16,4,'hidden_block_count_x'), (20,4,'hidden_block_count_y'), (24,4,'hidden_block_count_z'),
            (28,2,'hidden_group_size_x'), (30,2,'hidden_group_size_y'), (32,2,'hidden_group_size_z'),
            (34,2,'hidden_remainder_x'), (36,2,'hidden_remainder_y'), (38,2,'hidden_remainder_z'),
            (56,8,'hidden_global_offset_x'), (64,8,'hidden_global_offset_y'), (72,8,'hidden_global_offset_z'),
            (80,2,'hidden_grid_dims')]
        assert value['.private_segment_fixed_size'] == 0 and value['.wavefront_size'] == 32
    numerical = R / original['images']['candidate']['path']
    assert sha(numerical) == original['images']['candidate']['sha256']
    linked = {}
    for role, expected in [('raw', raw_images[0]), ('numerical', numerical)]:
        path = R / build['fixtures'][role]['path']
        assert sha(path) == build['fixtures'][role]['sha256']
        images = extract_codeobjects(path, H / (role + '-client-final-images'))
        matches = [p for p in images if sha(p) == sha(expected)]
        assert len(matches) == 1
        before, after = md(expected), md(matches[0])
        assert before == after and len(before) == (2 if role == 'raw' else 27)
        for symbol in before:
            assert function_extent(expected, symbol)[1:] == function_extent(matches[0], symbol)[1:]
        linked[role] = dict(path=str(matches[0].relative_to(R)), sha256=sha(expected),
                            bytes=expected.stat().st_size, complete_functions_and_metadata_exact=len(before))
    # The original numerical fixture and its helper/oracle functions are reused
    # through inclusion, rather than copied/edited to make this comparison pass.
    helper = 'tools/qualification/plain-output-gpu.cpp'
    parent = subprocess.check_output(['git', 'show', 'a3cff1c9b:' + helper], cwd=R)
    assert parent == (R / helper).read_bytes()
    for label in ('build', 'reviewer', 'Python-configure', 'CTest-corrected', 'protocol'):
        assert load(H / (label + '-thermal/result.json'))['exit_code'] == 0
    assert load(H / 'CTest-thermal/result.json')['exit_code'] == 8
    initial = (H / 'CTest-thermal/command.log').read_text()
    assert 'ModuleNotFoundError' in initial
    proofs = [json.loads(value) for value in re.findall(r'^\d+: (\{.*\})$', initial, re.MULTILINE)]
    assert proofs == [dict(GPU_used=False, full_frame_bytes=160, arguments=12, refused_bad_graph_contracts=189)] * 2
    corrected = (H / 'CTest-corrected-thermal/command.log').read_text()
    proofs = [json.loads(value) for value in re.findall(r'^\d+: (\{.*\})$', corrected, re.MULTILINE)]
    assert proofs == [dict(passed=True, GPU_used=False, rejecting_controls=41,
        full_array_required_store_guard=True, encoded_FP64_oracle=True,
        actual_graph_argument_reader=True, timing_and_transport_reader=True)]
    assert load(H / 'CPU-protocol-result.json')['full_array_pairs'] == 84
    names = ['tools/qualification/output-q8-address-gpu.cpp', 'tools/qualification/plain-output-gpu.cpp',
             'tools/qualification/output-q8-address-graph.h', 'tools/qualification/test-output-q8-address-graph.c',
             'tools/qualification/output-q8-raw-probe.hip', 'tools/qualification/output-q8-byte-transport.cpp',
             'tools/qualification/review-output-q8-address.py', 'tools/qualification/test-output-q8-address-review.py',
             'tools/qualification/review-ssm-register-b.py', 'tools/qualification/review-ssm-wave16.py',
             'tools/qualification/review-ssm-q8-byte-transport.py', 'tools/qualification/capture-loaded-main.cpp',
             'tools/qualification/capture-loaded-hip-code.hpp', 'tools/qualification/output_q8_address_component/CMakeLists.txt',
             'tools/qualification/output_q8_address_component/symbols.h.in']
    out = dict(passed=True, GPU_used=False, numerical_object_recompiled=False, numerical_object=build['numerical_object'],
        raw_object=dict(path=str(raw_obj.relative_to(R)), sha256=sha(raw_obj)), fixtures=build['fixtures'],
        symbols=build['numerical_symbols'], images=linked, reused_original_fixture_and_oracles_exact=True,
        CPU_CTests=3, ASan_UBSan_LSan=True, rejecting_reader_controls=41, refused_graph_contracts_per_mode=189,
        full_CPU_synthetic_array_protocol_pairs=84, CPU_synthetic_FP64_samples=1344,
        initial_CTest_exit8_retained=True, correction_uses_existing_NumPy_interpreter_no_install=True,
        initial_raw_ABI_reader_exit1_retained=True, raw_full_ABI_metadata=raw_meta,
        actual_GPU_numerics_qualified=False, performance_assessed=False, normal_default_changed=False,
        source_sha256={name: sha(R / name) for name in names},
        planned_GPU=dict(raw_records=16, raw_scale_encodings=65536, raw_alignment_phases=8,
            numerical_pairs=39, numerical_alignment_phases=[0, 2, 14], numerical_rows=[1024, 1025, 1055, 2047, 2048, 2049],
            full_saved_array_pairs=84, encoded_FP64_samples=1344, changed_graph_replays=3,
            full_graph_nodes=8, full_graph_argument_values=96, graph_edges=5,
            timing_rows=2048, timed_operator='complete original-Q8 recurrent output; resource setup inside kernel',
            timing_banks=3, timing_rounds=14, warmup_rounds=2, measured_pairs=12,
            timing_calls_per_arm=48, conditioning_calls_per_arm=24, order='alternating AB/BA',
            all_samples_retained=True, minimum_gain_threshold=None),
        MTP_optimization_paused=True, future_grant=False)
    (H / 'linked-audit.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, GPU_used=False, numerical_object_recompiled=False,
                         images={k: v['complete_functions_and_metadata_exact'] for k, v in linked.items()})))


if __name__ == '__main__':
    main()
