# SPDX-License-Identifier: MIT
"""Bind the largest reached Q2 prefill function to the selected normal build."""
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
Q = H.parent / 'r627-ssm-lds-layout-normal-preparation'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


costs = read(H / 'costs.json')
build = read(Q / 'build-receipt.json')
assert build['other35_complete_GPU_images_exact']
assert build['shared_bench_server_captured_fatbin']
assert sha(R / build['binaries']['captured']['path']) == costs['source']['selected_binary_sha256']
assert sha(R / build['archives']['model']['path']) == build['archives']['model']['sha256']
rows = [x for x in costs['kernels'] if x['arm'] == 'candidate']
target = max(rows, key=lambda x: x['ms_per_2048_chunk'])
assert target['short_name'] == 'RoutedQ2HalfStorageKernel'
found = []
for image in sorted((Q / 'normal-complete-images').glob('*.hsaco')):
    names = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-nm', '--defined-only', str(image)], text=True)
    if target['short_name'] not in names:
        continue
    raw = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(image)], text=True)
    body = raw[raw.index('amdhsa.kernels:'):].split('\n...', 1)[0]
    metadata = {x['.name']: x for x in yaml.safe_load(body)['amdhsa.kernels']}
    demangled = subprocess.check_output(['c++filt'], input='\n'.join(metadata) + '\n', text=True).splitlines()
    for symbol, name in zip(metadata, demangled, strict=True):
        if name == target['name']:
            found.append((image, symbol, metadata[symbol]))
assert len(found) == 1, len(found)
image, symbol, md = found[0]
assert md['.wavefront_size'] == 32
user_args = [x for x in md['.args'] if not x['.value_kind'].startswith('hidden_')]
assert len(user_args) == 12 and md['.kernarg_segment_size'] == 96
with image.open('rb') as f:
    elf = ELFFile(f)
    descriptors = elf.get_section_by_name('.symtab').get_symbol_by_name(md['.symbol'])
    assert len(descriptors) == 1
    desc = descriptors[0]
    section = elf.get_section(desc['st_shndx'])
    at = desc['st_value'] - section['sh_addr']
    data = section.data()[at:at + 64]
    reserved = ((struct.unpack_from('<I', data, 48)[0] & 63) + 1) * 8
for g in target['observed_resource_geometries']:
    block_x, block_y, block_z, _, _, _, vgpr, _, lds, scratch = g['values']
    assert (block_x, block_y, block_z) == (256, 1, 1)
    assert vgpr == reserved
    # Static metadata and the profiler's allocated LDS are distinct fields.
    # Retain the exact pair instead of incorrectly equating the two.
    assert md['.group_segment_fixed_size'] == 18560 and lds == 18944
    assert scratch == md['.private_segment_fixed_size'] == 0
assert sum(g['calls'] for g in target['observed_resource_geometries']) == 192
sys.path.insert(0, str(R / 'tools/qualification'))
from amdgpu_function_isa import count_function
disassembly = subprocess.check_output([
    '/opt/rocm/llvm/bin/llvm-objdump', '-d', '--mcpu=gfx1151',
    '--disassemble-symbols=' + symbol, str(image)], text=True)
(H / 'q2-current.isa.txt').write_text(disassembly)
isa = count_function(image, symbol, disassembly)
assert isa['full_function_byte_coverage']
callers = subprocess.check_output(['nm', '-A', '-u', str(R / build['archives']['model']['path'])], text=True)
callers = [x for x in callers.splitlines() if x.endswith(' lie_hip_qwen_routed')]
assert len(callers) == 1
(H / 'q2-model-caller.txt').write_text('\n'.join(callers) + '\n')
sources = ['src/models/qwen_routed.c', 'kernels/hip/qwen_flash/routed.hip',
           'kernels/hip/qwen_flash/routed.hpp', 'tools/qualification/amdgpu_function_isa.py']
out = dict(passed=True, GPU_used=False, new_model_inference=False, new_kernel=False,
    source_build_receipt_sha256=sha(Q / 'build-receipt.json'),
    source_sha256={name: sha(R / name) for name in sources},
    model_archive=build['archives']['model'], callers=callers, reached_name=target['name'],
    module=str(image.relative_to(R)), module_sha256=sha(image), symbol=symbol,
    metadata=md, user_argument_count=len(user_args), descriptor_reserved_VGPR=reserved,
    profiled_LDS_allocation_bytes=18944, static_LDS_bytes=18560,
    profiled_resource_geometry_count=len(target['observed_resource_geometries']),
    ISA=isa, disassembly_sha256=sha(H / 'q2-current.isa.txt'),
    runtime_Q2_module_capture=False, descriptor_reservation_is_not_occupancy=True,
    selected_default_changed=False, audit_source_sha256=sha(Path(__file__)))
(H / 'q2-current.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, user_arguments=len(user_args), used_VGPR=md['.vgpr_count'],
    reserved_VGPR=reserved, LDS=md['.group_segment_fixed_size'],
    scratch=md['.private_segment_fixed_size'], instruction_packets=isa['instruction_packets'],
    full_function_byte_coverage=True, runtime_Q2_module_capture=False)))
