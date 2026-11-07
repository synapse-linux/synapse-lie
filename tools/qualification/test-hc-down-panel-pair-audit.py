# SPDX-License-Identifier: MIT
"""Real retained native bytes plus explicit metadata/descriptor fault fixtures.

Candidate note/descriptor mutations are CPU tests, not compiled paired kernels.
No GPU is used and this test cannot establish candidate resource allocation.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_panel_audit', HERE/'hc-down-panel-pair-audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def run(reference, readelf, objdump, output):
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def command(label, argv):
        child = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=60)
        (output/(label+'.txt')).write_text(child.stdout)
        (output/(label+'.stderr')).write_text(child.stderr)
        commands.append(dict(argv=list(map(str, argv)), actual_exit_code=child.returncode,
                             stdout_sha256=audit.sha(output/(label+'.txt'))))
        assert child.returncode == 0, label
        return child.stdout

    text = command('reference-notes', [readelf, '--notes', reference])
    original = audit.read_kernel_notes(text, audit.NATIVE)
    fixture_text = text.replace(audit.NATIVE, audit.CANDIDATE)
    candidate = audit.read_kernel_notes(fixture_text, audit.CANDIDATE)
    pair = audit.validate_pair(original, candidate)
    assert pair['complete_ABI_and_nonresource_properties_equal']
    native_descriptor = audit.kernel_descriptor(reference, audit.NATIVE)[1]
    native_reserved = ((struct.unpack_from('<I', native_descriptor, 48)[0] & 63)+1)*8
    assert native_reserved == 248
    assert audit.validate_descriptors(native_descriptor, native_descriptor, original, candidate) == [native_reserved]*2
    inventory_text = command('reference-ISA', [objdump, '--mcpu=gfx1151',
        '--disassemble-symbols='+audit.NATIVE, '-d', reference])
    inventory = audit.inspect_function(reference, audit.NATIVE, inventory_text)
    assert inventory['code_sha256'] == '2c4f0be9f6476db57b290f216f741a658c6dde68f255e66801c12631557267f1'
    assert inventory['byte_size'] == 3652 and inventory['instruction_packets'] == 598
    rejected = []

    def reject(label, call):
        try:
            call()
        except (ValueError, AssertionError, KeyError, TypeError, struct.error):
            rejected.append(label)
        else:
            raise AssertionError('Invalid HC machine audit fixture accepted: '+label)

    for key, value in [('.name', audit.NATIVE), ('.symbol', 'wrong.kd'),
                       ('.kernarg_segment_size', 40), ('.kernarg_segment_align', 16),
                       ('.wavefront_size', 64), ('.max_flat_workgroup_size', 128),
                       ('.uniform_work_group_size', 0), ('.workgroup_processor_mode', 0),
                       ('.workgroup_processor_mode', True), ('.group_segment_fixed_size', 0),
                       ('.uses_dynamic_stack', True), ('.uses_dynamic_stack', 0),
                       ('.private_segment_fixed_size', 4), ('.vgpr_spill_count', 1),
                       ('.sgpr_spill_count', 1), ('.vgpr_count', 0), ('.vgpr_count', 257),
                       ('.vgpr_count', 138.0), ('.sgpr_count', -1), ('.sgpr_count', 129),
                       ('.kernarg_segment_size', 32.0), ('.max_flat_workgroup_size', 256.0)]:
        bad = copy.deepcopy(candidate)
        bad['fields'][key] = value
        reject('typed-'+key, lambda: audit.validate_pair(original, bad))
    for anchor, replacement in [('.offset:         0', '.offset:         8'),
                                ('.size:           8', '.size:           4'),
                                ('.actual_access:  write_only', '.actual_access:  read_write'),
                                ('.address_space:  global', '.address_space:  private'),
                                ('.value_kind:     global_buffer', '.value_kind:     by_value'),
                                ('.language:       OpenCL C', '.language:       unsupported'),
                                ('.language_version:\n      - 2', '.language_version:\n      - 3')]:
        assert fixture_text.count(anchor) >= 1
        bad_text = fixture_text.replace(anchor, replacement, 1)
        reject('argument-or-mode-'+anchor,
               lambda: audit.validate_pair(original, audit.read_kernel_notes(bad_text, audit.CANDIDATE)))
    for label, bad_text in [
        ('wrong-target', fixture_text.replace('gfx1151', 'gfx1201')),
        ('missing-symbol', fixture_text.replace(audit.CANDIDATE, 'wrong')),
        ('duplicate-metadata', fixture_text+fixture_text),
        ('boolean-resource', fixture_text.replace('.vgpr_count:     138', '.vgpr_count:     true')),
        ('unknown-property', fixture_text.replace('    .language:', '    .unknown_property: 1\n    .language:'))]:
        reject(label, lambda: audit.validate_pair(original, audit.read_kernel_notes(bad_text, audit.CANDIDATE)))

    # Register allocation, code prefetch and a relocated entry are allowed fields;
    # this is a synthesized positive boundary test, not a new GPU observation.
    changed = audit.read_kernel_notes(fixture_text.replace('.vgpr_count:     138', '.vgpr_count:     155'), audit.CANDIDATE)
    audit.validate_pair(original, changed)
    allocated = bytearray(native_descriptor)
    rsrc = struct.unpack_from('<I', allocated, 48)[0]
    struct.pack_into('<I', allocated, 48, (rsrc & ~63) | 19)  # 160 VGPR reserved
    prefetch = struct.unpack_from('<I', allocated, 44)[0]
    struct.pack_into('<I', allocated, 44, (prefetch & ~0x3f0) | (63 << 4))
    allocated[16:24] = bytes(8)
    assert audit.validate_descriptors(native_descriptor, bytes(allocated), original, changed) == [native_reserved, 160]
    for offset in [0, 4, 8, 12, 24, 32, 40, 44, 49, 50, 51, 52, 56, 60, 63]:
        bad = bytearray(native_descriptor)
        # offset49 bit0 is an allowed SGPR-allocation bit; flip a mode bit.
        bad[offset] ^= 16 if offset == 49 else 1
        reject('descriptor-'+str(offset), lambda: audit.validate_descriptors(
            native_descriptor, bytes(bad), original, candidate))
    insufficient = bytearray(native_descriptor)
    value = struct.unpack_from('<I', insufficient, 48)[0]
    struct.pack_into('<I', insufficient, 48, value & ~63)
    reject('descriptor-too-few-VGPR', lambda: audit.validate_descriptors(
        native_descriptor, bytes(insufficient), original, candidate))
    reject('descriptor-short', lambda: audit.validate_descriptors(
        native_descriptor, native_descriptor[:-1], original, candidate))
    sgpr_reserved = bytearray(native_descriptor)
    sgpr_reserved[48] |= 64
    reject('GFX11-reserved-SGPR-allocation', lambda: audit.validate_descriptors(
        native_descriptor, bytes(sgpr_reserved), original, candidate))
    reject('wrong-function-name', lambda: audit.inspect_function(reference, audit.CANDIDATE, inventory_text))
    word = re.search(r'//[ \t]*[0-9A-Fa-f]+:[ \t]*([0-9A-Fa-f]{8})', inventory_text)
    assert word is not None
    corrupted = (inventory_text[:word.start(1)] + f'{int(word[1], 16)^1:08X}' +
                 inventory_text[word.end(1):])
    assert corrupted != inventory_text
    reject('changed-instruction-byte', lambda: audit.inspect_function(reference, audit.NATIVE, corrupted))
    end = re.search(r'(?m)^[ \t]*s_endpgm\b', inventory_text)
    assert end is not None
    reject('truncated-function', lambda: audit.inspect_function(reference, audit.NATIVE,
        inventory_text[:end.start()]))
    result = dict(passed=True, CPU_only=True, GPU_used=False,
        real_native_image_sha256=audit.sha(reference), actual_native_function=inventory,
        actual_native_note_VGPR=original['fields']['.vgpr_count'],
        actual_native_descriptor_reserved_VGPR=native_reserved,
        reference_metadata_and_descriptor_qualified=True, commands=commands,
        candidate_metadata_and_descriptor_are_CPU_fixtures=True,
        actual_candidate_resources_tested=False, numerical_GPU_qualified=False,
        negative_controls=rejected, negative_control_count=len(rejected),
        source_sha256=audit.sha(Path(__file__)), future_grant=False)
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['reference', 'readelf', 'objdump', 'output']:
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.reference, args.readelf, args.objdump, args.output)
    print(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False,
                         negative_control_count=result['negative_control_count'])))
