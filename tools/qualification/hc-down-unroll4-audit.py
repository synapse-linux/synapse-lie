# SPDX-License-Identifier: MIT
"""Bound complete native/private HC functions; static evidence, never GPU speed."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess

from amdgpu_function_isa import count_function, function_extent
from hip_codeobjects import extract_codeobjects

# Reuse the already strict, generic ELF-note decoder without copying its parser.
_spec = importlib.util.spec_from_file_location('hc_unroll4_metadata',
    Path(__file__).with_name('ssm-cu-mode-audit.py'))
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
metadata = _shared.metadata

NATIVE = '_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownFixedSurfaceKernelEPKtS4_PfP6__half'
CANDIDATE = NATIVE.replace('24HcDownFixedSurfaceKernel', '19HcDownUnroll4Kernel')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_pair(native, candidate):
    assert native['.name'] == NATIVE and candidate['.name'] == CANDIDATE
    abi = ('.args', '.kernarg_segment_align', '.kernarg_segment_size',
           '.wavefront_size', '.max_flat_workgroup_size', '.uniform_work_group_size')
    assert all(native[k] == candidate[k] for k in abi), 'Complete HC argument frame differs'
    assert native['.kernarg_segment_size'] == 32 and native['.kernarg_segment_align'] == 8
    assert len(native['.args']) == 4
    assert [a['.offset'] for a in native['.args']] == [0, 8, 16, 24]
    assert all(a['.size'] == 8 and a['.value_kind'] == 'global_buffer' and
               a['.address_space'] == 'global' for a in native['.args'])
    assert [a['.actual_access'] for a in native['.args']] == ['read_only'] * 2 + ['write_only'] * 2
    for row in (native, candidate):
        for key in ('.kernarg_segment_align', '.kernarg_segment_size', '.wavefront_size',
                    '.max_flat_workgroup_size', '.uniform_work_group_size'):
            assert type(row[key]) is int
        for arg in row['.args']:
            assert type(arg['.offset']) is int and type(arg['.size']) is int
        assert row['.symbol'] == row['.name'] + '.kd'
        assert row['.wavefront_size'] == 32 and row['.max_flat_workgroup_size'] == 256
        assert type(row['.workgroup_processor_mode']) is int and row['.workgroup_processor_mode'] == 1
        assert row['.group_segment_fixed_size'] == 50688 and row['.uses_dynamic_stack'] is False
        for key in ('.vgpr_count', '.sgpr_count', '.vgpr_spill_count', '.sgpr_spill_count',
                    '.private_segment_fixed_size', '.group_segment_fixed_size'):
            assert type(row[key]) is int and row[key] >= 0
        assert row['.vgpr_count'] > 0
        assert row['.private_segment_fixed_size'] == row['.vgpr_spill_count'] == row['.sgpr_spill_count'] == 0
    return dict(explicit_arguments=4, hidden_arguments=0, kernarg_bytes=32,
                unchanged_full_ABI=True, same_static_LDS_bytes=50688,
                occupancy_measured=False, physical_bandwidth_measured=False)


def descriptor(path, name):
    # Same descriptor identity/entry-displacement validation used by the retained
    # HC audit; the loader's relocation is separate from its resource bytes.
    from elftools.elf.elffile import ELFFile
    with Path(path).open('rb') as stream:
        elf = ELFFile(stream)
        symtab = elf.get_section_by_name('.symtab')
        descriptors = symtab.get_symbol_by_name(name + '.kd')
        functions = symtab.get_symbol_by_name(name)
        assert len(descriptors) == len(functions) == 1
        d, f = descriptors[0], functions[0]
        assert d['st_size'] == 64
        section = elf.get_section(d['st_shndx'])
        start = d['st_value'] - section['sh_addr']
        assert 0 <= start <= section['sh_size'] - 64
        raw = section.data()[start:start + 64]
        assert d['st_value'] + struct.unpack_from('<q', raw, 16)[0] == f['st_value']
        return raw


def audit(obj, reference, expected_reference_sha, expected_function_sha, output, readelf, objdump):
    obj, reference, output = map(Path, (obj, reference, output))
    assert sha(reference) == expected_reference_sha
    output.mkdir(parents=True, exist_ok=False)
    image, = extract_codeobjects(obj, output / 'images')
    old, new = metadata(reference, readelf), metadata(image, readelf)
    assert set(old) == {NATIVE} and set(new) == {NATIVE, CANDIDATE}
    assert old[NATIVE] == new[NATIVE], 'Retained native metadata changed'
    assert function_extent(reference, NATIVE)[2] == function_extent(image, NATIVE)[2]
    assert hashlib.sha256(function_extent(image, NATIVE)[2]).hexdigest() == expected_function_sha
    before, after = descriptor(reference, NATIVE), descriptor(image, NATIVE)
    assert before[:16] + before[24:] == after[:16] + after[24:]
    pair = validate_pair(new[NATIVE], new[CANDIDATE])
    resources = {}
    for role, name in (('parent', NATIVE), ('candidate', CANDIDATE)):
        text = subprocess.check_output([str(objdump), '--mcpu=gfx1151',
            '--disassemble-symbols=' + name, '-d', str(image)], text=True)
        path = output / (role + '-ISA.txt')
        path.write_text(text)
        isa = count_function(image, name, text)
        assert isa['full_function_byte_coverage']
        ops = isa['instructions']
        wmma = {n:v for n,v in ops.items() if n.startswith('v_wmma')}
        assert wmma and all(n == 'v_wmma_f32_16x16x16_f16' for n in wmma)
        assert ops.get('s_barrier') == 3
        for op in ('global_load_b128', 'ds_load_b128', 'ds_store_b128',
                   'v_exp_f32_e32', 'v_cvt_f16_f32_e32', 'global_store_b32', 'global_store_b16'):
            assert ops.get(op, 0) > 0, 'Missing expected original operation: ' + op
        kd = descriptor(image, name)
        reserved = ((struct.unpack_from('<I', kd, 48)[0] & 63) + 1) * 8
        assert reserved >= new[name]['.vgpr_count']
        resources[role] = dict(metadata=new[name], ISA=isa, descriptor_hex=kd.hex(),
            descriptor_reserved_VGPR=reserved, disassembly_sha256=sha(path))
    assert resources['parent']['ISA']['code_sha256'] != resources['candidate']['ISA']['code_sha256'], 'Unchanged machine function'
    result = dict(passed=True, GPU_used=False, native_full_function_metadata_descriptor_exact=True,
        pair=pair, image=dict(path=str(image), sha256=sha(image), bytes=image.stat().st_size),
        object=dict(path=str(obj), sha256=sha(obj)), reference_image_sha256=sha(reference),
        function_symbols=dict(parent=NATIVE, candidate=CANDIDATE), resources=resources,
        static_counts_are_not_dynamic_stalls=True, numerical_GPU_qualified=False,
        model_or_operator_throughput_claimed=False, normal_default_changed=False)
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('object', 'reference', 'output', 'readelf', 'objdump'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--reference-sha256', required=True)
    p.add_argument('--function-sha256', required=True)
    a = p.parse_args()
    result = audit(a.object, a.reference, a.reference_sha256, a.function_sha256,
                   a.output, a.readelf, a.objdump)
    print(json.dumps(dict(passed=result['passed'], GPU_used=False,
                         function_symbols=result['function_symbols'])))
