# SPDX-License-Identifier: MIT
"""Audit both complete private functions and native reconstruction; no GPU."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metadata(path):
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    body = text[text.index('amdhsa.kernels:'):].split('\n...', 1)[0]
    return {row['.name']: row for row in yaml.safe_load(body)['amdhsa.kernels']}


build = json.loads((H / 'build-receipt.json').read_bytes())
assert build['passed'] and not build['GPU_used']
for name, wanted in build['source_sha256'].items():
    assert sha(R / name) == wanted, name
images = {}
for role, item in build['objects'].items():
    source = R / item['path']
    assert sha(source) == item['sha256']
    found = extract_codeobjects(source, H / (role + '-images'))
    assert len(found) == 1
    images[role] = found[0]
parent = R / 'evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/normal-complete-images/co20.hsaco'
assert sha(parent) == 'ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528'
old, native = metadata(parent), metadata(images['attention_native_rebuilt'])
assert set(old) == set(native), 'Native function inventory changed'
native_preservation = []
for symbol, row in old.items():
    _, _, before = function_extent(parent, symbol)
    _, _, after = function_extent(images['attention_native_rebuilt'], symbol)
    assert row == native[symbol], ('Native metadata changed', symbol)
    assert before == after, ('Native complete-function bytes changed', symbol)
    native_preservation.append(dict(symbol=symbol, function_sha256=hashlib.sha256(before).hexdigest()))
candidate_image = images['attention_wave_staging']
candidate = metadata(candidate_image)
assert len(candidate) == 2 and all('WmmaWaveOwnedKAttentionKernel' in name for name in candidate)
records = []
for symbol, row in candidate.items():
    assert row['.wavefront_size'] == 32 and row['.private_segment_fixed_size'] == 0
    assert row['.group_segment_fixed_size'] == 29744
    disassembly = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '-d', '--mcpu=gfx1151',
        '--disassemble-symbols=' + symbol, str(candidate_image)], text=True)
    late = 'ELb1ELb1ELj2048' in symbol
    path = H / ('candidate-' + ('late' if late else 'early') + '.isa.txt')
    path.write_text(disassembly)
    isa = count_function(candidate_image, symbol, disassembly)
    assert isa['full_function_byte_coverage']
    assert isa['instructions'].get('s_barrier') == 6, 'One targeted block-barrier site must be removed'
    assert isa['instructions'].get('v_wmma_f32_16x16x16_f16') == 14
    native_symbol = symbol.replace('29WmmaWaveOwnedKAttentionKernel', '25WmmaCausalAttentionKernel')
    assert native_symbol in old
    original = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '-d', '--mcpu=gfx1151',
        '--disassemble-symbols=' + native_symbol, str(parent)], text=True)
    native_isa = count_function(parent, native_symbol, original)
    assert native_isa['instructions'].get('s_barrier') == 7
    records.append(dict(symbol=symbol, late_v=late, metadata=row, ISA=isa,
                         native_symbol=native_symbol, native_metadata=old[native_symbol],
                         native_ISA=native_isa, disassembly_sha256=sha(path)))
archive = R / 'build/q2-ssm-lds-layout-normal-r627/libgufo_qwen38_flash_next.a'
parent_object = H / 'retained-native-attention.hip.o'
parent_object.write_bytes(subprocess.check_output(['ar', 'p', str(archive), 'attention.hip.o']))
assert sha(parent_object) == '6ec31f1369f68d46c189ab2a3ddcf21126c0da1d46090edef9dccc981024472b'
result = dict(passed=True, GPU_used=False, new_model_inference=False,
    candidate_complete_image=dict(path=str(candidate_image.relative_to(R)), sha256=sha(candidate_image)),
    parent_complete_image=dict(path=str(parent.relative_to(R)), sha256=sha(parent)),
    retained_parent_object=dict(path=str(parent_object.relative_to(R)), sha256=sha(parent_object)),
    native_functions_byte_and_metadata_exact=native_preservation,
    candidate_variants=records, static_block_barrier_sites=dict(native=7, candidate=6),
    no_new_precision_or_tile_order=True, scratch_zero=True, extra_LDS_bytes=0,
    actual_candidate_GPU_launch_verified=False, GPU_numerics_verified=False,
    performance_assessed=False, occupancy_measured=False, physical_bandwidth_measured=False,
    normal_default_changed=False, source_sha256=build['source_sha256'], audit_source_sha256=sha(Path(__file__)))
(H / 'isa-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, native_functions_exact=len(native_preservation),
    variants=[dict(late_v=x['late_v'], VGPR=x['metadata']['.vgpr_count'],
                   LDS=x['metadata']['.group_segment_fixed_size'],
                   scratch=x['metadata']['.private_segment_fixed_size'],
                   barriers=x['ISA']['instructions']['s_barrier'],
                   instructions=x['ISA']['instruction_packets']) for x in records])))
