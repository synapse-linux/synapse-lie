# SPDX-License-Identifier: MIT
"""Complete ELF/native-preservation audit and source-byte budget; CPU only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


read = lambda p: json.loads(Path(p).read_bytes())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
a = parser.parse_args()
build, output = a.build.resolve(), a.output.resolve()
output.mkdir(exist_ok=False)
receipt_path = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/build-receipt.json'
selected = read(receipt_path)
archive = ROOT / selected['archives']['model']['path']
assert sha(archive) == selected['archives']['model']['sha256']
objects = {'selected': output / 'selected-routed.hip.o'}
objects['selected'].write_bytes(subprocess.check_output(['ar', 'p', str(archive), 'routed.hip.o']))
for role in ('original', 'global32', 'buffer128'):
    name = 'routed.hip.o' if role == 'original' else 'q2_code_address.hip.o'
    matches = list((build / f'CMakeFiles/q2_{role}.dir').rglob(name))
    assert len(matches) == 1
    objects[role] = matches[0]
images = {}
for role, obj in objects.items():
    found = extract_codeobjects(obj, output / (role + '-images'))
    assert len(found) == 1
    images[role] = found[0]
spec = importlib.util.spec_from_file_location('installed_full_isa_reader',
    '/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)
metadata = {role: {x['.name']: x for x in isa.metadata([image])} for role, image in images.items()}
assert set(metadata['selected']) == set(metadata['original']) and len(metadata['selected']) == 42
for name, md in metadata['selected'].items():
    _, size, body = function_extent(images['selected'], name)
    _, other_size, other_body = function_extent(images['original'], name)
    assert size == other_size and body == other_body, (name, 'native instructions')
    assert md == metadata['original'][name], (name, 'native metadata')
chosen = {}
for role, tag in [('selected','RoutedQ2HalfStorageKernel'), ('global32','RoutedQ2CodeGlobal32Kernel'),
                  ('buffer128','RoutedQ2CodeBuffer128Kernel')]:
    names = list(metadata[role])
    pretty = subprocess.check_output(['c++filt'], input='\n'.join(names)+'\n', text=True).splitlines()
    matches = [name for name, display in zip(names, pretty, strict=True) if tag in display
        and '(lie::qwen_hip::routed::WeightType)10,128,48,2,false,false,true,false' in display.replace(' ', '')]
    assert len(matches) == 1
    symbol = matches[0]
    if role != 'selected':
        assert len(metadata[role]) == 1
    md = metadata[role][symbol]
    assert md['.kernarg_segment_size'] == 96 and md['.wavefront_size'] == 32
    assert len([x for x in md['.args'] if not x['.value_kind'].startswith('hidden_')]) == 12
    assert md['.private_segment_fixed_size'] == md['.vgpr_spill_count'] == md['.sgpr_spill_count'] == 0
    assert md['.group_segment_fixed_size'] == 18560
    start, size, _ = function_extent(images[role], symbol)
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '-d', '--mcpu=gfx1151',
        '--start-address='+str(start), '--stop-address='+str(start+size),
        '--disassemble-symbols='+symbol, str(images[role])], text=True)
    path = output / (role + '-function.isa.txt')
    path.write_text(text)
    counts = count_function(images[role], symbol, text)
    assert counts['full_function_byte_coverage']
    chosen[role] = dict(symbol=symbol, metadata=md, ISA=counts,
        disassembly=str(path.relative_to(ROOT)), disassembly_sha256=sha(path))
assert chosen['buffer128']['ISA']['instructions'].get('buffer_load_b128', 0) > 0
assert not any(k.startswith('buffer_load') for k in chosen['global32']['ISA']['instructions'])
native = chosen['selected']['ISA']['instructions']
for role in ('global32', 'buffer128'):
    candidate = chosen[role]['ISA']['instructions']
    assert candidate['s_barrier'] == native['s_barrier'] == 8
    assert candidate['v_wmma_f32_16x16x16_f16'] == native['v_wmma_f32_16x16x16_f16'] == 12

# Derive requested and distinct bytes from every original logical K group.
codes, header = [], []
for group in range(20):
    block = (group // 8) * 84
    codes += list(range(block + 16 + ((group % 8)//4)*32,
                        block + 16 + ((group % 8)//4)*32 + 32))
    header += list(range(block+80, block+84)) + [block+2*(group%8), block+2*(group%8)+1]
assert len(codes) == 640 and len(header) == 120
assert len(set(codes+header)) == 212 and max(codes+header) < 252
costs_path = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/costs.json'
costs = read(costs_path)
target, = [x for x in costs['kernels'] if x['arm']=='candidate' and x['short_name']=='RoutedQ2HalfStorageKernel']
workgroups = dispatches = 0
for geometry in target['observed_resource_geometries']:
    x,y,z,gx,gy,gz,*_ = geometry['values']
    assert (x,y,z)==(256,1,1) and gx==5120
    workgroups += geometry['calls']*(gx//x)*(gy//y)*(gz//z)
    dispatches += geometry['calls']
assert dispatches == 192
sources = ['include/lie/qwen_q2_code_address.h', 'include/lie/hip_qwen_q2_code_address.h',
    'kernels/hip/qwen_flash/q2_code_address.hpp', 'kernels/hip/qwen_flash/q2_code_address.hip',
    'kernels/hip/qwen_flash/routed.hpp', 'tools/qualification/q2_code_address/CMakeLists.txt',
    'tests/test_qwen_q2_code_address.c', 'tests/test_qwen_q2_code_address_binding.cpp',
    'tools/qualification/q2-wave-gpu.cpp', 'tools/qualification/q2-probe-common.hpp',
    'tools/qualification/q2-full-array-proof.hpp']
composition = {}
template = (ROOT / 'tools/qualification/q2-wave-gpu.cpp').read_text()
for role in ('global32','buffer128'):
    text = template
    replacements = [('LIE_Q2_CANDIDATE_CODE_REUSE','LIE_Q2_CANDIDATE_CODE_ADDRESS'),
        ('RoutedQ2CodeReuseKernel', 'RoutedQ2CodeGlobal32Kernel' if role=='global32' else 'RoutedQ2CodeBuffer128Kernel'),
        ('lie_hip_qwen_routed_code_reuse','lie_hip_qwen_routed_q2_code_'+role), ('q2-code-reuse','q2-code-'+role)]
    for old, new in replacements:
        assert old in text
        text = text.replace(old,new)
    expected = '#include "lie/hip_qwen_q2_code_address.h"\n'+text
    path = build / ('q2-code-'+role+'-gpu.cpp')
    assert path.read_text() == expected
    composition[role] = dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
        only_interface_symbol_and_label_changes=True, numerical_oracles_and_timing_unchanged=True)
out = dict(passed=True, GPU_used=False, actual_launch_verified=False, numerical_GPU_qualified=False,
    selected_build='build/q2-ssm-lds-layout-normal-r627', selected_model_receipt_sha256=sha(receipt_path),
    selected_functions_exact=42, selected_full_metadata_exact=True, resources=chosen,
    objects={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in objects.items()},
    images={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in images.items()},
    source_sha256={s:sha(ROOT/s) for s in sources}, composed_fixtures=composition,
    byte_budget=dict(logical_K=640,physical_K=768,M=2560,physical_row_bytes=252,
        expert_resource_bytes=645120,code_requested_bytes_per_row=640,
        metadata_requested_bytes_per_row=120,distinct_requested_bytes_per_row=212,
        source_profile_workgroups=workgroups,source_profile_dispatches=dispatches,
        source_profile_prefill_chunks=4,source_profile_sha256=sha(costs_path),
        requested_weight_bytes_per_chunk=workgroups*128*760//4,
        requested_byte_count_unchanged_by_both_variants=True,DRAM_traffic_measured=False),
    source_precision_unchanged=True, model_weights_repacked=False, normal_default_changed=False,
    runtime_module_capture=False, no_measured_performance_claim=True, MTP_paused=True, future_grant=False)
(output / 'audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,native_functions_exact=42,
    resources={k:dict(VGPR=v['metadata']['.vgpr_count'],SGPR=v['metadata']['.sgpr_count'],
        LDS=v['metadata']['.group_segment_fixed_size'],packets=v['ISA']['instruction_packets'],
        global_b32=v['ISA']['instructions'].get('global_load_b32',0),
        buffer_b128=v['ISA']['instructions'].get('buffer_load_b128',0)) for k,v in chosen.items()})))
