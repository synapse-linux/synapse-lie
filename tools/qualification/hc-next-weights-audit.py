# SPDX-License-Identifier: MIT
"""Bound the complete unchanged HC control and private same-F32 buffer function."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

from amdgpu_function_isa import count_function, function_extent
from hip_codeobjects import extract_codeobjects

_spec = importlib.util.spec_from_file_location('retained_hc_elf_decoder',
    Path(__file__).with_name('hc-down-unroll4-audit.py'))
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
metadata, descriptor = _shared.metadata, _shared.descriptor
NATIVE = '_ZN3lie8qwen_hip2hc25HcMoeHalfIssueFenceKernelEPfPK6__halfPKfS7_S7_jjS7_jS7_S2_jfPS3_S7_S2_'
CANDIDATE = NATIVE.replace('25HcMoeHalfIssueFenceKernel', '28HcMoeNextWeightsBufferKernel')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_pair(parent, candidate):
    assert parent['.name'] == NATIVE and candidate['.name'] == CANDIDATE
    keys = ('.args', '.kernarg_segment_align', '.kernarg_segment_size', '.wavefront_size',
            '.max_flat_workgroup_size', '.uniform_work_group_size', '.group_segment_fixed_size',
            '.workgroup_processor_mode', '.uses_dynamic_stack')
    assert all(parent[k] == candidate[k] for k in keys), 'Complete native HC ABI/resources changed'
    assert len(parent['.args']) == 16 and parent['.kernarg_segment_size'] == 112
    assert [x['.offset'] for x in parent['.args']] == [0,8,16,24,32,40,44,48,56,64,72,80,84,88,96,104]
    assert [x['.size'] for x in parent['.args']] == [8,8,8,8,8,4,4,8,4,8,8,4,4,8,8,8]
    for row in (parent, candidate):
        assert row['.symbol'] == row['.name'] + '.kd'
        assert row['.kernarg_segment_align'] == 8 and row['.wavefront_size'] == 32
        assert row['.max_flat_workgroup_size'] == 1024 and row['.uniform_work_group_size'] == 1
        assert row['.workgroup_processor_mode'] == 1 and row['.group_segment_fixed_size'] == 20992
        assert row['.uses_dynamic_stack'] is False
        for k in ('.vgpr_count', '.sgpr_count', '.vgpr_spill_count', '.sgpr_spill_count',
                  '.private_segment_fixed_size', '.group_segment_fixed_size'):
            assert type(row[k]) is int and row[k] >= 0
        assert row['.vgpr_count'] > 0
        assert row['.private_segment_fixed_size'] == row['.vgpr_spill_count'] == row['.sgpr_spill_count'] == 0
        for arg in row['.args']:
            assert type(arg['.offset']) is type(arg['.size']) is int
    return dict(explicit_arguments=16, hidden_arguments=0, kernarg_bytes=112,
                same_complete_ABI=True, same_LDS_bytes=20992, no_scratch_or_spills=True,
                actual_GPU_numerics=False, occupancy_measured=False)


def audit(obj, reference, reference_sha, function_sha, output, readelf, objdump):
    obj, reference, output = map(Path, (obj, reference, output))
    assert sha(reference) == reference_sha
    output.mkdir(parents=True, exist_ok=False)
    images = extract_codeobjects(obj, output / 'images')
    matches = [(p, metadata(p, readelf)) for p in images]
    matches = [(p, rows) for p, rows in matches if NATIVE in rows and CANDIDATE in rows]
    assert len(matches) == 1
    image, rows = matches[0]
    original = metadata(reference, readelf)[NATIVE]
    assert rows[NATIVE] == original, 'Native control metadata changed'
    assert function_extent(image, NATIVE)[2] == function_extent(reference, NATIVE)[2]
    assert hashlib.sha256(function_extent(image, NATIVE)[2]).hexdigest() == function_sha
    before, after = descriptor(reference, NATIVE), descriptor(image, NATIVE)
    assert before[:16] + before[24:] == after[:16] + after[24:]
    pair = validate_pair(rows[NATIVE], rows[CANDIDATE])
    resources = {}
    for role, name in (('parent', NATIVE), ('candidate', CANDIDATE)):
        text = subprocess.check_output([str(objdump), '--mcpu=gfx1151',
            '--disassemble-symbols=' + name, '-d', str(image)], text=True)
        (output / (role + '-ISA.txt')).write_text(text)
        isa = count_function(image, name, text)
        assert isa['full_function_byte_coverage'] and isa['instructions'].get('s_barrier') == 4
        assert any(k.startswith('global_store') for k in isa['instructions'])
        kd = descriptor(image, name)
        resources[role] = dict(metadata=rows[name], ISA=isa, descriptor_hex=kd.hex(),
            disassembly_header_path=str(image),
            disassembly_body_sha256=hashlib.sha256(text.replace(str(image), '<IMAGE>').encode()).hexdigest())
    assert resources['parent']['ISA']['instructions'].get('buffer_load_b128', 0) == 0
    assert resources['candidate']['ISA']['instructions'].get('buffer_load_b128', 0) > 0
    assert resources['candidate']['ISA']['instructions'].get('buffer_store_b128', 0) == 0
    assert resources['parent']['ISA']['code_sha256'] != resources['candidate']['ISA']['code_sha256']
    out = dict(passed=True, GPU_used=False, native_complete_function_metadata_descriptor_exact=True,
        pair=pair, image=dict(path=str(image), sha256=sha(image), bytes=image.stat().st_size),
        reference_image_sha256=sha(reference), object_sha256=sha(obj),
        function_symbols=dict(parent=NATIVE, candidate=CANDIDATE), resources=resources,
        candidate_raw_b128_present=True, original_F32_weights_retained=True,
        actual_GPU_numerics=False, physical_bandwidth_or_stalls_measured=False,
        normal_default_changed=False)
    (output / 'audit.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('object', 'reference', 'output', 'readelf', 'objdump'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('reference-sha256', 'function-sha256'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    x = audit(a.object, a.reference, a.reference_sha256, a.function_sha256, a.output, a.readelf, a.objdump)
    print(json.dumps(dict(passed=x['passed'], GPU_used=False, actual_GPU_numerics=False)))
