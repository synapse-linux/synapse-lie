# SPDX-License-Identifier: MIT
"""Full-function native preservation and HC raw-buffer machine-code audit."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import yaml
from elftools.elf.elffile import ELFFile

R = Path(__file__).resolve().parents[3]
H = Path(__file__).resolve().parent
sys.path.insert(0, str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
def metadata(path):
    notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    raw = notes[notes.index('amdhsa.kernels:'):].split('\n...')[0]
    rows = yaml.safe_load(raw)['amdhsa.kernels']
    assert len({x['.name'] for x in rows}) == len(rows)
    return {x['.name']: x for x in rows}
def descriptor(path, symbol):
    with path.open('rb') as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name('.symtab').get_symbol_by_name(symbol+'.kd')
        assert len(symbols) == 1 and symbols[0]['st_size'] == 64
        s = symbols[0]
        section = elf.get_section(s['st_shndx'])
        offset = s['st_value']-section['sh_addr']
        raw = section.data()[offset:offset+64]
        entry, = elf.get_section_by_name('.symtab').get_symbol_by_name(symbol)
        assert s['st_value']+struct.unpack_from('<q', raw, 16)[0] == entry['st_value']
        return raw

build = json.loads((H/'build-result.json').read_bytes())
obj = R/build['object']['path']
assert build['passed'] and sha(obj) == build['object']['sha256']
intake = json.loads((H.parent/'r624-fixed-path-intake/intake.json').read_bytes())
target, = [x for x in intake['target_resources'] if 'HcDownFixedSurfaceKernel(' in x['reached_name']]
parent = R/target['module']
assert sha(parent) == target['module_sha256']
images = extract_codeobjects(obj, H/'images-audited')
assert len(images) == 1
image = images[0]
old, new = metadata(parent), metadata(image)
assert len(old) == 1 and len(new) == 2
native = target['symbol']
assert set(old) == {native} and old[native] == new[native]
assert function_extent(parent, native)[2] == function_extent(image, native)[2]
old_kd, new_kd = descriptor(parent, native), descriptor(image, native)
assert old_kd[:16]+old_kd[24:] == new_kd[:16]+new_kd[24:]
candidate, = set(new)-set(old)
assert 'HcDownBufferKernel' in candidate
resources = {}
for role, symbol in (('parent', native), ('candidate', candidate)):
    m = new[symbol]
    assert m['.args'] == new[native]['.args'] and m['.kernarg_segment_size'] == 32
    assert m['.wavefront_size'] == 32 and m['.max_flat_workgroup_size'] == 256
    assert m['.group_segment_fixed_size'] == 50688
    assert m['.private_segment_fixed_size'] == m['.vgpr_spill_count'] == m['.sgpr_spill_count'] == 0
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '--mcpu=gfx1151',
        '--disassemble-symbols='+symbol, '-d', str(image)], text=True)
    isa_path = H/(role+'-ISA.txt')
    isa_path.write_text(text)
    counted = count_function(image, symbol, text)
    assert counted['full_function_byte_coverage']
    kd = descriptor(image, symbol)
    reserved = ((struct.unpack_from('<I', kd, 48)[0] & 63)+1)*8
    assert reserved >= m['.vgpr_count']
    resources[role] = dict(symbol=symbol, metadata=m, ISA=counted,
        descriptor_hex=kd.hex(), reserved_VGPR=reserved,
        disassembly=str(isa_path.relative_to(R)), disassembly_sha256=sha(isa_path),
        occupancy_measured=False, runtime_module_captured=False)
pops = resources['parent']['ISA']['instructions']
cops = resources['candidate']['ISA']['instructions']
assert pops['global_load_b128'] == 24
assert cops['buffer_load_b128'] == 24 and cops.get('global_load_b128', 0) == 0
unchanged = ('s_barrier', 'ds_load_b128', 'ds_store_b128',
    'v_wmma_f32_16x16x16_f16', 'v_add_f32_e32', 'v_mul_f32_e32',
    'v_exp_f32_e32', 'v_rcp_f32_e32', 'v_cvt_f16_f32_e32',
    'global_store_b32', 'global_store_b16')
for name in unchanged:
    assert pops[name] == cops[name] > 0, (name, pops.get(name), cops.get(name))
assert cops['s_barrier'] == 3 and cops['v_wmma_f32_16x16x16_f16'] == 2
assert resources['parent']['ISA']['code_sha256'] != resources['candidate']['ISA']['code_sha256']
composition = json.loads((R/'build/q2-hc-down-buffer-r625/hc-down-buffer-body.composition.json').read_bytes())
assert composition['reverse_projection_exact'] and composition['reversible_edits'] == 9
compile_rows = json.loads((R/'build/q2-hc-down-buffer-r625/compile_commands.json').read_bytes())
command, = [x['command'] for x in compile_rows if x['file'].endswith('/hc-down-buffer-probe.hip')]
for flag in ('-O3', '-g', '-ffast-math', '-fno-finite-math-only', '--offload-arch=gfx1151', '-std=c++20'):
    assert flag in command, flag
record = dict(passed=True, GPU_used=False, original_native_function_and_metadata_exact=True,
    original_native_descriptor_resource_bytes_exact=True,
    original_native_code_entry_resolved_independently=True,
    original_native_descriptor_hex=old_kd.hex(),
    only_native_descriptor_relative_entry_displacement_relocated=True,
    parent_from_closed_R622_control=target,
    object=build['object'], image=dict(path=str(image.relative_to(R)), sha256=sha(image),
    bytes=image.stat().st_size), resources=resources, unchanged_instruction_classes=list(unchanged),
    resolved_HIP_command=command, composition=composition,
    numerical_GPU_qualified=False, performance_assessed=False,
    original_F16_payload_bits=True, original_two_K16_FP32_chains=True,
    no_new_quantization=True, no_new_precision_narrowing=True,
    normal_default_changed=False, selected='R584', MTP_paused=True,
    actual_runtime_caller_not_integrated=True, new_GPU_scope_admitted=False)
(H/'ISA-audit.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(dict(passed=True, GPU_used=False, exact_native_control=True,
    resources={r:dict(used_VGPR=x['metadata']['.vgpr_count'], reserved_VGPR=x['reserved_VGPR'],
        LDS=x['metadata']['.group_segment_fixed_size'], packets=x['ISA']['instruction_packets'],
        vector_carry_packets=sum(x['ISA']['instructions'].get(k, 0) for k in
            ('v_add_co_u32', 'v_add_co_ci_u32_e64')))
        for r, x in resources.items()})))
