# SPDX-License-Identifier: MIT
"""Bind private original-Q8 output variants to the selected native producer."""
import ast
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
B = R / 'build/q2-output-q8-address-r596'
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def reader(path, name, namespace):
    node = next(n for n in ast.parse(Path(path).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained-reader>', 'exec'), namespace)
    return namespace[name]


def metadata_without_symbol(value):
    return {k: v for k, v in value.items() if k not in ('.name', '.symbol')}


def main():
    assert not (H / 'ISA-audit.json').exists()
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    # Every previous preprocessor mode retains its original tokens. The only
    # additions are three completely guarded private output-address blocks.
    path = 'kernels/hip/qwen_flash/f16_projection_body.inc'
    parent = subprocess.check_output(['git', 'show', '5e315009e:' + path], cwd=R)
    current = (R / path).read_text().splitlines(keepends=True)
    restored, depth, blocks = [], 0, 0
    for line in current:
        if depth:
            if line.startswith(('#if ', '#ifdef ', '#ifndef ')):
                depth += 1
            elif line.startswith('#endif'):
                depth -= 1
        elif line.startswith('#if defined(LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER)'):
            depth = 1
            blocks += 1
        else:
            restored.append(line)
    assert blocks == 3 and depth == 0 and ''.join(restored).encode() == parent
    md = reader(E / 'r448-q2-fixed-surface-model-preparation/audit-ISA.py', 'md',
                dict(subprocess=subprocess, yaml=yaml))
    functions = reader(E / 'r155-ssm-input-late/isa-compare.py', 'functions', dict(struct=struct))
    # CMake object paths depend on whether a source is relative or absolute;
    # resolve exactly one reached producer from the generated compile database.
    recipes = load(B / 'compile_commands.json')
    import shlex
    objects = {}
    for role, suffix in [('original', '/attention_fixed_surface.hip'), ('candidate', '/output-q8-address-probe.hip')]:
        entries = [x for x in recipes if x['file'].endswith(suffix)]
        assert len(entries) == 1
        argv = shlex.split(entries[0]['command'])
        objects[role] = Path(entries[0]['directory']) / argv[argv.index('-o') + 1]
        assert objects[role].is_file()
    normal_obj, candidate_obj = objects['original'], objects['candidate']
    images = {}
    for role, obj in objects.items():
        found = extract_codeobjects(obj, H / (role + '-corrected-images'))
        assert len(found) == 1
        images[role] = found[0]
    normal, candidate = md(images['original']), md(images['candidate'])
    selected = E / 'r584-ssm-q8-buffer-normal-preparation/normal-images/co00.hsaco'
    receipt = load(E / 'r584-ssm-q8-buffer-normal-preparation/build-receipt.json')
    assert sha(selected) == receipt['normal_image']['sha256']
    assert md(selected) == normal and set(normal) <= set(candidate)
    unchanged = []
    for symbol, value in normal.items():
        assert value == candidate[symbol]
        assert function_extent(selected, symbol)[1:] == function_extent(images['original'], symbol)[1:]
        assert function_extent(selected, symbol)[1:] == function_extent(images['candidate'], symbol)[1:]
        unchanged.append(symbol)
    parent_host, child_host = functions(normal_obj), functions(candidate_obj)
    public = [s for s in parent_host if s.startswith('lie_hip_qwen_')]
    assert len(public) >= 12
    for name in public:
        assert parent_host[name] == child_host[name]
    additions = sorted(set(candidate) - set(normal))
    assert len(additions) == 2
    symbols = list(candidate)
    names = subprocess.check_output(['c++filt'], input='\n'.join(symbols) + '\n', text=True).splitlines()
    demangled = dict(zip(symbols, names, strict=True))
    target_pattern = 'DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, false, false, false, false, false, false, false>'
    parents = [s for s in normal if target_pattern in demangled[s]]
    assert len(parents) == 1
    parent_symbol = parents[0]
    arms = {}
    for mode, label in ((0, 'matched-native64'), (1, 'buffer32')):
        found = [s for s in additions if f'DenseF16OutputQ8AddressKernel<{mode},' in demangled[s]]
        assert len(found) == 1
        symbol = found[0]
        text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '-d',
                                       '--disassemble-symbols=' + symbol, str(images['candidate'])], text=True)
        (H / (label + '-ISA.txt')).write_text(text)
        isa = count_function(images['candidate'], symbol, text)
        m = candidate[symbol]
        assert m['.kernarg_segment_size'] == 160 and len(m['.args']) == 12
        assert m['.group_segment_fixed_size'] == 49152 and m['.wavefront_size'] == 32
        assert m['.private_segment_fixed_size'] == m['.sgpr_spill_count'] == m['.vgpr_spill_count'] == 0
        assert isa['instructions']['v_wmma_f32_16x16x16_f16'] == 64
        assert isa['instructions']['s_barrier'] == 2
        if mode == 0:
            assert metadata_without_symbol(m) == metadata_without_symbol(normal[parent_symbol])
            assert function_extent(images['candidate'], symbol)[1:] == function_extent(selected, parent_symbol)[1:]
            assert not any(k.startswith('buffer_load_') for k in isa['instructions'])
        else:
            assert isa['instructions'].get('buffer_load_b128', 0) == 8
            assert isa['instructions'].get('buffer_load_u16', 0) == 4
        arms[label] = dict(symbol=symbol, demangled=demangled[symbol], metadata=m, ISA=isa)
    source_names = ['kernels/hip/qwen_flash/f16_projection_body.inc', 'tools/qualification/output-q8-address.h',
                    'tools/qualification/output-q8-buffer.hpp', 'tools/qualification/output-q8-address-probe.h',
                    'tools/qualification/output-q8-address-probe.hip', 'tools/qualification/output-q8-address-entry.inc',
                    'tools/qualification/output_q8_address/CMakeLists.txt', 'tools/qualification/test-output-q8-address-entry.cpp',
                    'tools/qualification/test-output-q8-address-offset.c', 'src/models/qwen_f16_projection.c']
    result = dict(passed=True, GPU_used=False, model_inference=False, performance_assessed=False,
                  numerical_GPU_qualified=False, normal_default_changed=False,
                  hypothesis='P01 original-Q8 recurrent-output bounded buffer32 weight address delivery',
                  parent_tokens_preserved_all_existing_preprocessor_modes=True,
                  existing_GPU_functions_exact_to_selected=len(unchanged), full_existing_metadata_exact=True,
                  public_host_entries_exact=len(public), original_native_matched_function_bytes_exact=True,
                  original_160byte_12argument_frame=True, original_CTA_barriers_and_WMMA_preserved=True,
                  original_Q8_codes_scales_and_F16_reconstruction_order_preserved=True,
                  new_weight_precision_narrowing=False, no_weight_mirror=True,
                  source_sha256={p: sha(R / p) for p in source_names},
                  objects={role: dict(path=str(obj.relative_to(R)), sha256=sha(obj)) for role, obj in objects.items()},
                  images={role: dict(path=str(p.relative_to(R)), sha256=sha(p)) for role, p in images.items()},
                  selected_native_symbol=parent_symbol, arms=arms,
                  selected_normal_build='build/q2-ssm-q8-buffer-normal-r584', MTP_optimization_paused=True,
                  next='Full numerical/alignment/FP64/graph/loaded-image and complete-operator qualification before any model admission',
                  future_grant=False)
    (H / 'ISA-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, existing_functions=len(unchanged), public_host_entries=len(public),
                         arms={k: dict(packets=v['ISA']['instruction_packets'], VGPR=v['metadata']['.vgpr_count'],
                                       SGPR=v['metadata']['.sgpr_count']) for k, v in arms.items()})))


if __name__ == '__main__':
    main()
