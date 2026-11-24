# SPDX-License-Identifier: MIT
"""Inspect separate native/CU SSM code objects; never execute a GPU kernel."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from amdgpu_function_isa import count_function
from hip_codeobjects import extract_codeobjects

PREFIX = 'DenseF16Ssm'
NATIVE = 'Grid4FixedKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E'
CANDIDATE = 'CuModeKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def metadata(image, readelf):
    import yaml
    text = subprocess.check_output([str(readelf), '--notes', str(image)], text=True)
    marker = 'amdhsa.kernels:'
    if text.count(marker) != 1:
        raise ValueError('Missing or ambiguous AMDGPU kernel metadata')
    parsed = yaml.safe_load(text[text.index(marker):].split('\n...')[0])
    rows = parsed['amdhsa.kernels']
    if not isinstance(rows, list) or not rows:
        raise ValueError('Empty AMDGPU kernel metadata')
    if len({row['.name'] for row in rows}) != len(rows):
        raise ValueError('Duplicate AMDGPU kernel identity')
    return {row['.name']: row for row in rows}


def roles(rows, *, candidate):
    needles = dict(projection=PREFIX + (CANDIDATE if candidate else NATIVE),
                   boundary='SsmCuModeBoundaryKernel' if candidate else 'SsmConvBoundaryKernel')
    found = {}
    for role, needle in needles.items():
        matches = [row for name, row in rows.items() if needle in name]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous SSM ' + role)
        row = matches[0]
        if row['.symbol'] != row['.name'] + '.kd':
            raise ValueError('SSM descriptor identity differs')
        found[role] = row
    if candidate and {r['.name'] for r in found.values()} != set(rows):
        raise ValueError('Private SSM module contains unexpected kernels')
    return found


def validate_pair(native, candidate):
    assert set(native) == set(candidate) == {'projection', 'boundary'}
    abi = ('.args', '.kernarg_segment_align', '.kernarg_segment_size',
           '.wavefront_size', '.max_flat_workgroup_size', '.uniform_work_group_size')
    result = {}
    for role in ('projection', 'boundary'):
        before, after = native[role], candidate[role]
        assert before['.name'] != after['.name']
        assert type(before['.workgroup_processor_mode']) is int and before['.workgroup_processor_mode'] == 1
        assert type(after['.workgroup_processor_mode']) is int and after['.workgroup_processor_mode'] == 0
        assert before['.wavefront_size'] == after['.wavefront_size'] == 32
        assert all(before[key] == after[key] for key in abi), 'SSM full explicit/implicit ABI differs'
        explicit = [r for r in before['.args'] if not r['.value_kind'].startswith('hidden_')]
        assert len(explicit) == (12 if role == 'projection' else 7)
        assert before['.kernarg_segment_size'] == (160 if role == 'projection' else 304)
        assert before['.max_flat_workgroup_size'] == (256 if role == 'projection' else 1024)
        assert before['.group_segment_fixed_size'] == (49152 if role == 'projection' else 0)
        assert before['.kernarg_segment_align'] == 8
        assert not before['.uses_dynamic_stack'] and not after['.uses_dynamic_stack']
        resources = {}
        for label, row in (('native', before), ('candidate', after)):
            keys = ('.vgpr_count', '.sgpr_count', '.vgpr_spill_count', '.sgpr_spill_count',
                    '.private_segment_fixed_size', '.group_segment_fixed_size')
            assert all(type(row[key]) is int and row[key] >= 0 for key in keys)
            resources[label] = {key: row[key] for key in keys}
        result[role] = dict(explicit_arguments=len(explicit),
                            hidden_arguments=len(before['.args']) - len(explicit),
                            kernarg_bytes=before['.kernarg_segment_size'],
                            exact_explicit_and_implicit_ABI=True, resources=resources,
                            physical_occupancy_or_bandwidth_measured=False)
    return result


def audit(native_object, candidate_object, contract, output, readelf, objdump):
    native_object, candidate_object, output = map(Path, (native_object, candidate_object, output))
    assert sha(native_object.read_bytes()) == contract['native_object_sha256']
    output.mkdir(parents=True, exist_ok=False)
    images, selected = {}, {}
    for role, obj in (('native', native_object), ('candidate', candidate_object)):
        found = extract_codeobjects(obj, output / (role + '-images'))
        assert len(found) == 1
        images[role] = found[0]
        selected[role] = roles(metadata(found[0], readelf), candidate=role == 'candidate')
    assert sha(images['native'].read_bytes()) == contract['native_image_sha256']
    assert sha(images['native'].read_bytes()) != sha(images['candidate'].read_bytes())
    pair = validate_pair(selected['native'], selected['candidate'])
    isa = {}
    for arm in ('native', 'candidate'):
        isa[arm] = {}
        for role, row in selected[arm].items():
            name = row['.name']
            text = subprocess.check_output([str(objdump), '--mcpu=gfx1151',
                '--disassemble-symbols=' + name, '-d', str(images[arm])], text=True)
            (output / (arm + '-' + role + '-ISA.txt')).write_text(text)
            counted = count_function(images[arm], name, text)
            wmma = {op: n for op, n in counted['instructions'].items() if op.startswith('v_wmma')}
            assert sum(wmma.values()) == (64 if role == 'projection' else 0)
            if role == 'projection':
                assert all(op.startswith('v_wmma_f32_16x16x16_f16') for op in wmma)
                assert counted['instructions'].get('s_barrier', 0) == 2
            if arm == 'native':
                assert counted['code_sha256'] == contract['native_function_sha256'][role]
            isa[arm][role] = dict(full_metadata=row, ISA=counted, WMMA=wmma)
    assert isa['native']['projection']['WMMA'] == isa['candidate']['projection']['WMMA']
    result = dict(passed=True, GPU_used=False, model_inference=False,
                  performance_measured=False, numerical_GPU_qualified=False,
                  native_object_sha256=sha(native_object.read_bytes()),
                  candidate_object_sha256=sha(candidate_object.read_bytes()),
                  image_sha256={arm: sha(path.read_bytes()) for arm, path in images.items()},
                  function_symbols=dict(parent=selected['native']['projection']['.name'],
                                        candidate=selected['candidate']['projection']['.name'],
                                        boundary=selected['native']['boundary']['.name'],
                                        candidate_boundary=selected['candidate']['boundary']['.name']),
                  mode_pair={'native': 1, 'candidate': 0}, ABI=pair, objects=isa,
                  machine_instructions_identical_claimed=False,
                  source_provenance_and_actual_compile_commands_checked_separately=True)
    (output / 'ISA-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-object', type=Path, required=True)
    p.add_argument('--candidate-object', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--readelf', type=Path, required=True)
    p.add_argument('--objdump', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.native_object, args.candidate_object,
                   json.loads(args.contract.read_bytes()), args.output,
                   args.readelf, args.objdump)
    print(json.dumps(dict(passed=result['passed'], GPU_used=False,
                         numerical_GPU_qualified=False, performance_measured=False)))
