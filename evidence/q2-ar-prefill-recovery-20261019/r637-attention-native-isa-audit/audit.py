# SPDX-License-Identifier: MIT
"""Bind the reached long-context attention variant to the selected native ISA."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import yaml
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
Q = E / 'r627-ssm-lds-layout-normal-preparation'
F = E / 'r636-q2-code-global32-model256k'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


current = read(E / 'CURRENT.json')
assert current['active_runtime'] is None and current['active_gpu_window'] is None
assert current['selected_build'] == 'build/q2-ssm-lds-layout-normal-r627'
assert read(F / 'publication-check.json')['passed']
assert read(F / 'long-profile-costs-final-crosscheck.json')['passed']
build = read(Q / 'build-receipt.json')
shared = read(E / 'r632-q2-code-global32-model-preparation/build-receipt.json')
assert build['other35_complete_GPU_images_exact'] and shared['all36_selected_GPU_images_exact']
assert sha(R / build['archives']['model']['path']) == build['archives']['model']['sha256']
costs = read(F / 'long-profile-costs.json')
rows = costs['profiles'][0]['kernels']
target = max(rows, key=lambda row: row['total_ns'])
assert target['kernel'] == 'WmmaCausalAttentionKernel'
assert '<4u, 16u, true, true, 2048u>' in target['full_name']
found = []
for image in sorted((Q / 'normal-complete-images').glob('*.hsaco')):
    names = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-nm', '--defined-only', str(image)], text=True)
    if 'WmmaCausalAttentionKernel' not in names:
        continue
    notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(image)], text=True)
    body = notes[notes.index('amdhsa.kernels:'):].split('\n...', 1)[0]
    metadata = {row['.name']: row for row in yaml.safe_load(body)['amdhsa.kernels']}
    demangled = subprocess.check_output(['c++filt'], input='\n'.join(metadata) + '\n', text=True).splitlines()
    for symbol, name in zip(metadata, demangled, strict=True):
        if name == target['full_name']:
            found.append((image, symbol, metadata[symbol]))
assert len(found) == 1, len(found)
image, symbol, metadata = found[0]
assert metadata['.wavefront_size'] == 32
user_args = [row for row in metadata['.args'] if not row['.value_kind'].startswith('hidden_')]
assert len(user_args) == 10
with image.open('rb') as stream:
    elf = ELFFile(stream)
    descriptors = elf.get_section_by_name('.symtab').get_symbol_by_name(metadata['.symbol'])
    assert len(descriptors) == 1
    descriptor = descriptors[0]
    section = elf.get_section(descriptor['st_shndx'])
    at = descriptor['st_value'] - section['sh_addr']
    data = section.data()[at:at + 64]
    reserved = ((struct.unpack_from('<I', data, 48)[0] & 63) + 1) * 8
sys.path.insert(0, str(R / 'tools/qualification'))
from amdgpu_function_isa import count_function
disassembly = subprocess.check_output([
    '/opt/rocm/llvm/bin/llvm-objdump', '-d', '--mcpu=gfx1151',
    '--disassemble-symbols=' + symbol, str(image)], text=True)
(H / 'native-late-v.isa.txt').write_text(disassembly)
isa = count_function(image, symbol, disassembly)
assert isa['full_function_byte_coverage']
callers = subprocess.check_output(['nm', '-A', '-u', str(R / build['archives']['model']['path'])], text=True)
callers = [row for row in callers.splitlines() if row.endswith(' lie_hip_qwen_attention_wmma')]
assert len(callers) == 1
(H / 'model-caller.txt').write_text('\n'.join(callers) + '\n')
sources = ['src/models/qwen_attention.c', 'kernels/hip/qwen_flash/attention.hip',
           'kernels/hip/qwen_flash/attention_wmma.hpp', 'tools/qualification/amdgpu_function_isa.py']
previous_native_sha = 'ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528'
result = dict(passed=True, GPU_used=False, new_model_inference=False, new_kernel=False,
              source_build_receipt_sha256=sha(Q / 'build-receipt.json'),
              current_full_context_receipt_sha256=sha(F / 'result.json'),
              current_cost_intake_sha256=sha(F / 'long-profile-costs.json'),
              source_sha256={name: sha(R / name) for name in sources},
              model_archive=build['archives']['model'], callers=callers,
              reached_name=target['full_name'], module=str(image.relative_to(R)),
              module_sha256=sha(image), symbol=symbol, metadata=metadata,
              user_argument_count=len(user_args), descriptor_reserved_VGPR=reserved,
              static_LDS_bytes=metadata['.group_segment_fixed_size'],
              ISA=isa, disassembly_sha256=sha(H / 'native-late-v.isa.txt'),
              R431_native_complete_image_sha256=previous_native_sha,
              R431_native_complete_image_exact=sha(image) == previous_native_sha,
              selected_attention_image_preserved_in_R632=True,
              runtime_attention_module_capture=False, descriptor_reservation_is_not_occupancy=True,
              bandwidth_measured=False, selected_default_changed=False,
              audit_source_sha256=sha(Path(__file__)))
(H / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, used_VGPR=metadata['.vgpr_count'], reserved_VGPR=reserved,
                      SGPR=metadata['.sgpr_count'], LDS=metadata['.group_segment_fixed_size'],
                      scratch=metadata['.private_segment_fixed_size'], user_arguments=len(user_args),
                      kernarg_bytes=metadata['.kernarg_segment_size'],
                      instruction_packets=isa['instruction_packets'],
                      R431_native_complete_image_exact=result['R431_native_complete_image_exact'],
                      runtime_attention_module_capture=False)))
