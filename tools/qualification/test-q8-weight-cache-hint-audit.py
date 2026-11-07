# SPDX-License-Identifier: MIT
"""Real retained CU function plus labelled CPU candidate/control fault fixtures.

No hinted HIP kernel is compiled or executed by this test. Synthesized candidate
notes/descriptor/records test the auditor, not numerical or resource acceptance.
"""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('q8_hint_audit', HERE / 'q8-weight-cache-hint-audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def run(reference, readelf, objdump, output):
    reference, output = Path(reference), Path(output)
    assert audit.sha(reference) == audit.REFERENCE_SHA256
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def command(name, argv):
        p = subprocess.run(list(map(str, argv)), capture_output=True, timeout=60)
        (output / (name + '.stdout')).write_bytes(p.stdout)
        (output / (name + '.stderr')).write_bytes(p.stderr)
        commands.append(dict(argv=list(map(str, argv)), actual_exit_code=p.returncode,
                             stdout_sha256=audit.sha(output / (name + '.stdout'))))
        (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        assert p.returncode == 0
        return p.stdout.decode()

    notes_text = command('native-notes', [readelf, '--notes', reference])
    notes = audit.read_kernel_notes(notes_text, audit.NATIVE)
    audit.validate_notes(notes, audit.NATIVE)
    descriptor = audit.kernel_descriptor(reference, audit.NATIVE)[1]
    allocation = audit.validate_descriptor(descriptor, notes)
    assert allocation['descriptor_reserved_VGPR'] == 40
    assert notes['fields']['.vgpr_count'] == 36 and notes['fields']['.sgpr_count'] == 11
    isa_text = command('native-ISA', [objdump, '--mcpu=gfx1151',
        '--disassemble-symbols=' + audit.NATIVE, '-d', reference])
    isa = audit.inspect_function(reference, audit.NATIVE, isa_text)
    assert isa['code_sha256'] == audit.REFERENCE_FUNCTION_SHA256
    assert isa['byte_size'] == 1032 and isa['instruction_packets'] == 175
    function = audit.function_extent(reference, audit.NATIVE)[2]
    native = dict(notes=notes, descriptor=descriptor, function=function, ISA=isa)
    candidate_text = notes_text.replace(audit.NATIVE, audit.CANDIDATE)
    candidate = dict(notes=audit.read_kernel_notes(candidate_text, audit.CANDIDATE),
        descriptor=descriptor, function=b'CPU candidate fixture, not compiled machine code',
        ISA=dict(cache_flagged_global_load_lines=['CPU fixture global_load_b32 ... slc dlc']))
    audit.compare_records(native, copy.deepcopy(native), candidate)
    rejected = []

    def reject(label, call):
        try:
            call()
        except (ValueError, AssertionError, KeyError, TypeError, struct.error):
            rejected.append(label)
        else:
            raise AssertionError('Invalid Q8 audit fixture accepted: ' + label)

    # Both tool versions must accept the same byte-checked signed-dot packets.
    # Change disassembly spelling only, preserving the encoded ELF bytes.
    signed_alias = re.sub(r'(?m)^(\s*)v_dot4_i32_i8\b(.*?)(\s*//.*)$',
        r'\1v_dot4_i32_iu8\2 neg_lo:[1,1,0]\3', isa_text)
    alias_isa = audit.inspect_function(reference, audit.NATIVE, signed_alias)
    assert alias_isa['code_sha256'] == isa['code_sha256']
    assert alias_isa['instruction_packets'] == isa['instruction_packets']
    assert alias_isa['instructions']['v_dot4_i32_iu8'] == 10
    reject('unsigned-dot-operand', lambda: audit.inspect_function(reference,
        audit.NATIVE, signed_alias.replace('neg_lo:[1,1,0]', 'neg_lo:[0,1,0]', 1)))
    reject('missing-dot-sign', lambda: audit.inspect_function(reference,
        audit.NATIVE, signed_alias.replace('neg_lo:[1,1,0]', '', 1)))

    for key, value in [('.name', audit.NATIVE), ('.symbol', 'wrong.kd'),
            ('.group_segment_fixed_size', 0), ('.private_segment_fixed_size', 4),
            ('.kernarg_segment_size', 32), ('.kernarg_segment_align', 16),
            ('.wavefront_size', 64), ('.max_flat_workgroup_size', 32),
            ('.uniform_work_group_size', 0), ('.workgroup_processor_mode', 1),
            ('.workgroup_processor_mode', False), ('.uses_dynamic_stack', True),
            ('.uses_dynamic_stack', 0), ('.sgpr_spill_count', 1), ('.vgpr_spill_count', 1),
            ('.vgpr_count', 0), ('.vgpr_count', 257), ('.vgpr_count', 36.0),
            ('.sgpr_count', 0), ('.sgpr_count', 129), ('.kernarg_segment_size', 24.0)]:
        bad = copy.deepcopy(candidate)
        bad['notes']['fields'][key] = value
        reject('typed-' + key, lambda: audit.compare_records(native, native, bad))
    for key, value in [('target', 'amdgcn-amd-amdhsa--gfx1201'), ('kernel_count', 2),
                       ('kernel_count', True), ('kernel_count', 1.0)]:
        bad = copy.deepcopy(candidate)
        bad['notes'][key] = value
        reject(key + '-' + repr(value), lambda: audit.compare_records(native, native, bad))
    for anchor, after in [('.offset:         0', '.offset:         8'),
            ('.size:           8', '.size:           4'),
            ('.actual_access:  write_only', '.actual_access:  read_write'),
            ('.address_space:  global', '.address_space:  private'),
            ('.value_kind:     global_buffer', '.value_kind:     by_value'),
            ('.language:       OpenCL C', '.language:       unsupported'),
            ('.language_version:\n      - 2', '.language_version:\n      - 3')]:
        assert anchor in candidate_text
        changed = candidate_text.replace(anchor, after, 1)
        bad = dict(candidate, notes=audit.read_kernel_notes(changed, audit.CANDIDATE))
        reject('argument/property-' + anchor, lambda: audit.compare_records(native, native, bad))
    for label, text in [('duplicate-notes', candidate_text + candidate_text),
            ('target-note', candidate_text.replace('gfx1151', 'gfx1201')),
            ('missing-symbol', candidate_text.replace(audit.CANDIDATE, 'wrong')),
            ('boolean-resource', candidate_text.replace('.vgpr_count:     36', '.vgpr_count:     true'))]:
        reject(label, lambda: audit.read_kernel_notes(text, audit.CANDIDATE))
    bad = copy.deepcopy(candidate)
    bad['notes']['complete_selected_block'] += '\n    .new_property: 1'
    reject('unexpected-metadata-property', lambda: audit.compare_records(native, native, bad))
    for offset, bit in [(0,1), (4,1), (8,1), (12,1), (24,1), (32,1), (40,1),
                        (44,1), (48,64), (49,16), (50,1), (51,32), (52,1), (56,1), (60,1), (63,1)]:
        body = bytearray(descriptor)
        body[offset] ^= bit
        bad = dict(candidate, descriptor=bytes(body))
        reject('descriptor-' + str(offset), lambda: audit.compare_records(native, native, bad))
    body = bytearray(descriptor)
    struct.pack_into('<I', body, 48, struct.unpack_from('<I', body, 48)[0] & ~63)
    reject('insufficient-register-reservation', lambda: audit.compare_records(
        native, native, dict(candidate, descriptor=bytes(body))))
    reject('short-descriptor', lambda: audit.compare_records(
        native, native, dict(candidate, descriptor=descriptor[:-1])))
    reject('control-function-changed', lambda: audit.compare_records(
        native, dict(native, function=function[:-1] + bytes([function[-1] ^ 1])), candidate))
    reject('candidate-function-unchanged', lambda: audit.compare_records(
        native, native, dict(candidate, function=function)))
    reject('cache-flags-absent', lambda: audit.compare_records(
        native, native, dict(candidate, ISA=dict(cache_flagged_global_load_lines=[]))))

    # Allowed resource/name fields remain explicit CPU boundary fixtures. The
    # actual compiler counts will be reported, never inferred from these values.
    changed = audit.read_kernel_notes(candidate_text.replace('.vgpr_count:     36', '.vgpr_count:     40'), audit.CANDIDATE)
    audit.compare_records(native, native, dict(candidate, notes=changed))
    shifted = bytearray(descriptor)
    shifted[16:24] = bytes(8)
    assert audit.descriptor_controls(shifted) == audit.descriptor_controls(descriptor)
    reject('wrong-function-symbol', lambda: audit.inspect_function(reference, audit.CANDIDATE, isa_text))
    packet = re.search(r'//\s*[0-9A-Fa-f]+:\s*([0-9A-Fa-f]{8})', isa_text)
    assert packet
    changed = isa_text[:packet.start(1)] + f'{int(packet[1],16)^1:08X}' + isa_text[packet.end(1):]
    reject('corrupted-instruction-byte', lambda: audit.inspect_function(reference, audit.NATIVE, changed))
    end = re.search(r'(?m)^\s*s_endpgm\b', isa_text)
    assert end
    reject('truncated-function', lambda: audit.inspect_function(reference, audit.NATIVE, isa_text[:end.start()]))

    result = dict(passed=True, CPU_only=True, GPU_used=False, commands=commands,
        LLVM_signed_dot_alias_verified=True,
        real_selected_image_sha256=audit.sha(reference), real_selected_function=isa,
        native_VGPR=36, native_SGPR=11, native_allocation=allocation,
        negative_controls=rejected, negative_control_count=len(rejected),
        candidate_records_are_explicit_CPU_fixtures=True, actual_candidate_audited=False,
        actual_candidate_resources_measured=False, numerical_GPU_qualified=False,
        performance_measured=False, source_sha256={p.name:audit.sha(p) for p in
            [Path(__file__), HERE/'q8-weight-cache-hint-audit.py',
             HERE/'amdgpu_function_isa.py', HERE/'amdgpu_metadata.py', HERE/'hip_codeobjects.py']},
        tool_sha256={str(p):audit.sha(p) for p in [Path(readelf),Path(objdump)]}, future_grant=False)
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'readelf', 'objdump', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    a = p.parse_args()
    report = run(a.reference, a.readelf, a.objdump, a.output)
    print(json.dumps(dict(passed=True, CPU_only=True, negative_control_count=report['negative_control_count'])))
