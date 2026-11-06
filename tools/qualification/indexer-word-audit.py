# SPDX-License-Identifier: MIT
"""Static native/sentinel/candidate audit; never loads a GPU code object."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from amdgpu_function_isa import count_function, function_extent, kernel_descriptor
from amdgpu_metadata import read_kernel_notes
from hip_codeobjects import extract_codeobjects

NATIVE = '_ZN3lie8qwen_hip9attention16SelectMarkKernelEPjPKfPKjjjjjj'
SYMBOLS = dict(native=NATIVE,
    sentinel='_ZN3lie8qwen_hip12indexer_word29IndexerWordMarkSentinelKernelEPjPKfPKjjjjjj',
    candidate='_ZN3lie8qwen_hip12indexer_word21IndexerWordMarkKernelEPjPKfPKjjjjjj')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate_metadata(native, other, *, sentinel):
    a, b = native['fields'], other['fields']
    if a['.name'] == b['.name'] or set(a) != set(b):
        raise ValueError('Missing distinct complete mark identity')
    for row in (a, b):
        if (row['.wavefront_size'] != 32 or row['.workgroup_processor_mode'] != 1 or
                row['.private_segment_fixed_size'] != 0 or row['.uses_dynamic_stack'] or
                row['.vgpr_spill_count'] != 0 or row['.sgpr_spill_count'] != 0 or
                not 0 < row['.vgpr_count'] <= 256 or not 0 < row['.sgpr_count'] <= 128):
            raise ValueError('Mark execution resources or numerical mode differ')
    def normalized(notes):
        text = notes['complete_selected_block']
        for key, value in [('.name', '<kernel>'), ('.symbol', '<kernel>.kd')]:
            text, count = re.subn(r'(?m)^    '+re.escape(key)+r':[^\n]+$', '    '+key+': '+value, text)
            if count != 1:
                raise ValueError('Incomplete identity metadata')
        if not sentinel:
            for key in ('.vgpr_count', '.sgpr_count'):
                text, count = re.subn(r'(?m)^    '+re.escape(key)+r':[^\n]+$', '    '+key+': 0', text)
                if count != 1:
                    raise ValueError('Incomplete allocation metadata')
        # Preserve all argument attributes, ordering, implicit arguments and
        # remaining fields; LLVM's horizontal padding is not an ABI property.
        return [' '.join(line.split()) for line in text.splitlines()]
    if normalized(native) != normalized(other):
        raise ValueError('Mark full ABI/resources differ beyond permitted registers')


def descriptor_controls(native, other, *, sentinel):
    if len(native) != 64 or len(other) != 64:
        raise ValueError('Invalid mark descriptor extent')
    def normalized(raw):
        out = bytearray(raw)
        out[16:24] = b'\0'*8  # Relative entry is independently ELF-validated.
        if not sentinel:
            value = struct.unpack_from('<I', out, 48)[0]
            struct.pack_into('<I', out, 48, value & ~0x3ff)
            # AMDHSA gfx11 RSRC3 bits9:4 encode instruction prefetch size,
            # not floating-point/ABI controls. A changed function can require
            # a different compiler allocation. The sentinel remains exact.
            # https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor
            value = struct.unpack_from('<I', out, 44)[0]
            struct.pack_into('<I', out, 44, value & ~0x3f0)
        return out
    if normalized(native) != normalized(other):
        raise ValueError('Mark numerical/ABI descriptor controls differ')


def audit(a):
    a.output.mkdir(parents=True, exist_ok=False)
    contract = json.loads(a.contract.read_bytes())
    if (contract['native_symbol'] != NATIVE or
            sha(a.native_image) != contract['native_image_sha256']):
        raise ValueError('Wrong selected native mark image')
    result, bodies, descriptors, notes = {}, {}, {}, {}
    for role in ('native', 'sentinel', 'candidate'):
        source = a.native_image if role == 'native' else getattr(a, role+'_object')
        images = extract_codeobjects(source, a.output/(role+'-images'))
        if len(images) != 1:
            raise ValueError('Expected one complete mark module per input')
        image = images[0]
        if role == 'native' and sha(image) != contract['native_image_sha256']:
            raise ValueError('Imported native image bytes differ')
        text = subprocess.check_output([a.readelf, '--notes', str(image)], text=True, timeout=30)
        (a.output/(role+'-metadata.txt')).write_text(text)
        notes[role] = read_kernel_notes(text, SYMBOLS[role])
        if role != 'native' and notes[role]['kernel_count'] != 1:
            raise ValueError('Unexpected private numerical kernel')
        text = subprocess.check_output([a.objdump, '--mcpu=gfx1151',
            '--disassemble-symbols='+SYMBOLS[role], '-d', str(image)], text=True, timeout=30)
        (a.output/(role+'-ISA.txt')).write_text(text)
        isa = count_function(image, SYMBOLS[role], text)
        _, _, bodies[role] = function_extent(image, SYMBOLS[role])
        _, descriptors[role] = kernel_descriptor(image, SYMBOLS[role])
        if role == 'native' and isa['code_sha256'] != contract['native_function_sha256']:
            raise ValueError('Selected native mark function differs')
        if isa['instructions'].get('s_barrier') != contract['native_static_barrier_sites']:
            raise ValueError('Mark block barrier packets changed')
        atomic_or = sum(n for op, n in isa['instructions'].items()
                       if 'atomic_or' in op and op.startswith(('global_', 'flat_')))
        expected = 0 if role == 'candidate' else contract['native_static_atomic_or_sites']
        if atomic_or != expected:
            raise ValueError('Mark publication atomic-OR packets differ')
        result[role] = dict(input_sha256=sha(source), image_sha256=sha(image),
            full_metadata=notes[role], ISA=isa,
            instruction_prefetch_blocks_128B=(struct.unpack_from('<I', descriptors[role], 44)[0] >> 4) & 63)
    for role in ('sentinel', 'candidate'):
        validate_metadata(notes['native'], notes[role], sentinel=role == 'sentinel')
        descriptor_controls(descriptors['native'], descriptors[role], sentinel=role == 'sentinel')
    if bodies['native'] != bodies['sentinel']:
        raise ValueError('Native extraction sentinel function bytes differ')
    if bodies['native'] == bodies['candidate']:
        raise ValueError('No candidate machine-code change; no timing justified')
    out = dict(passed=True, roles=result, native_control_recompiled=False,
        extraction_sentinel_machine_bytes_exact=True, sentinel_linked=False,
        candidate_full_ABI_and_numerical_descriptor_controls_exact=True,
        candidate_register_and_instruction_prefetch_allocation_only=True,
        GPU_used=False, numerical_GPU_qualified=False, performance_measured=False,
        normal_default_changed=False, future_grant=False)
    (a.output/'ISA-audit.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(passed=True, GPU_used=False, numerical_GPU_qualified=False)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for role in ('native-image', 'sentinel-object', 'candidate-object', 'contract', 'output'):
        ap.add_argument('--'+role, type=Path, required=True)
    ap.add_argument('--readelf', default='/opt/rocm/llvm/bin/llvm-readelf')
    ap.add_argument('--objdump', default='/opt/rocm/llvm/bin/llvm-objdump')
    audit(ap.parse_args())
