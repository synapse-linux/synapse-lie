# SPDX-License-Identifier: MIT
"""Bind the actual fixed6144 object to the selected control; no GPU execution."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function

assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
read = lambda path: json.loads(path.read_bytes())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(path):
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    return {x['.name']: x for x in yaml.safe_load(
        text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}


build = read(H / 'build-result.json')
assert build['passed'] and build['CPU_CTests'] == 6
images = {}
for role, pin in build['objects'].items():
    obj = R / pin['path']
    assert sha(obj) == pin['sha256']
    directory = H / (role + '-uniform-images')
    if directory.exists():
        hits = list(directory.glob('*.hsaco'))
    else:
        hits = extract_codeobjects(obj, directory)
    assert len(hits) == 1
    images[role] = hits[0]
old = metadata(images['original'])
new = metadata(images['fixed6144'])
prior = read(E / 'r667-q8-paired-transport-preparation/static-audit.json')
current_pin = prior['current_normal_vector_image']
current = R / current_pin['path']
assert sha(current) == current_pin['sha256']
assert metadata(current) == old
assert len(old) == 96 and len(new) == 97
added = set(new) - set(old)
assert len(added) == 1
candidate = next(iter(added))
assert 'mul_mat_vec_q8_fixed6144' in candidate
unchanged = []
for name, info in old.items():
    assert info == new[name]
    _, size, raw = function_extent(images['original'], name)
    for image in [images['fixed6144'], current]:
        _, actual_size, actual = function_extent(image, name)
        assert actual_size == size and actual == raw, name
    unchanged.append(dict(symbol=name, bytes=size, sha256=hashlib.sha256(raw).hexdigest()))
demangled = subprocess.check_output(['c++filt'], input='\n'.join(old) + '\n', text=True).splitlines()
native_hits = [n for n, text in zip(old, demangled)
               if 'mul_mat_vec_q8<1, false, 1, false, false, true, 1, false>' in text]
assert len(native_hits) == 1, native_hits
native = native_hits[0]
isa, resources = {}, {}
texts = {}
for role, symbol in [('native', native), ('fixed6144', candidate)]:
    image = images['fixed6144']
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump', '--mcpu=gfx1151',
        '-d', '--disassemble-symbols=' + symbol, str(image)], text=True)
    (H / (role + '-ISA.txt')).write_text(text)
    texts[role] = text
    isa[role] = count_function(image, symbol, text)
    assert isa[role]['full_function_byte_coverage']
    md = resources[role] = new[symbol]
    for key, want in [('.wavefront_size', 32), ('.max_flat_workgroup_size', 32),
                      ('.group_segment_fixed_size', 0), ('.private_segment_fixed_size', 0),
                      ('.vgpr_spill_count', 0), ('.sgpr_spill_count', 0)]:
        assert md[key] == want, (role, key, md[key])
    assert isa[role]['instructions'].get('s_barrier', 0) == 0
assert len(resources['fixed6144']['.args']) == 3
assert resources['fixed6144']['.kernarg_segment_size'] == 24
# Validate the emitted arithmetic sequence and original butterfly selectors;
# this is a machine-code invariant, not GPU numeric or timing evidence.
import re
pattern = r'\b(v_(?:dot4_i32_iu8|cvt_f32_f16_e32|cvt_f32_i32_e32|mul_f32_e32|fma_mix_f32|permlanex16_b32|add_f32_e32|add_f32_dpp|mov_b32_dpp))\b'
arithmetic = {role: re.findall(pattern, text) for role,text in texts.items()}
assert arithmetic['native'] == arithmetic['fixed6144']
assert arithmetic['fixed6144'].count('v_dot4_i32_iu8') == 2
assert arithmetic['fixed6144'].count('v_mul_f32_e32') == 1
assert arithmetic['fixed6144'].count('v_fma_mix_f32') == 1
for text in texts.values():
 assert all(text.count('row_xmask:'+str(offset)+' ') == 1 for offset in [8,4,2,1])
 assert '0x76543210' in text and '0xfedcba98' in text
 assert text.count('op_sel_hi:[0,1,0]') == 1
assert isa['fixed6144']['instructions'].get('s_cbranch_scc0') == 1
assert isa['fixed6144']['instructions'].get('s_and_not1_b32',0) == 0
assert isa['native']['instructions']['s_and_not1_b32'] == 1
assert 's3, 24' in texts['fixed6144']

original = subprocess.check_output(['git', 'show', 'c05234d01:kernels/hip/qwen_flash/vector.hip'], cwd=R).decode()
start = original.index('  constexpr int qi = QI8_0;')
end = original.index('\n}\n\n__device__ __forceinline__ float Q8Materialize', start)
body = (R / 'kernels/hip/qwen_flash/q8_vector_body.inc').read_text().split('\n', 2)[2].removesuffix('\n')
fixed_start = body.index('#if defined(LIE_QWEN_Q8_FIXED6144_GROUP_LOOP)')
fixed_end = body.index('\n#endif', fixed_start) + len('\n#endif')
generic = body[fixed_start:fixed_end].split('\n#else\n', 1)[1].removesuffix('\n#endif')
reconstructed = body[:fixed_start] + generic + body[fixed_end:]
assert reconstructed == original[start:end]
assert read(H / 'fixed-iteration-proof.json')['ordered_lane_blocks_compared'] == 768
log = (R / 'build/q8-fixed6144-r704/Testing/Temporary/LastTest.log').read_text()
assert log.count('Test Passed.') == 6
records = [json.loads(line) for line in log.splitlines() if line.startswith('{')]
assert len(records) == 2
assert all(x['actual_entry_launches'] == 2 and x['pre_enqueue_refusals'] == 41
           and x['non_MTP_gate_checked'] and x['enqueue_error_preserved'] for x in records)
caller = read(H/'caller-compile-result.json')
assert caller['passed'] and caller['actual_selected_executor_compiled']
assert sha(R/caller['source'])==caller['source_sha256']
for pin in caller['objects'].values(): assert sha(R/pin['path'])==pin['sha256']
current_profile = read(E / 'r702-ssm-group8-model256k/intake.json')
native_demangled = subprocess.check_output(['c++filt', native], text=True).strip()
reached = [x for x in current_profile['kernels'] if x['arm']=='OFF' and x['phase']=='decode' and x['name']==native_demangled]
assert len(reached)==1 and reached[0]['calls']==122
sources = ['kernels/hip/qwen_flash/vector.hip','kernels/hip/qwen_flash/q8_vector_body.inc',
    'kernels/hip/qwen_flash/q8_fixed6144_entry.inc','kernels/hip/qwen_flash/q8_native_math.hpp',
    'kernels/hip/qwen_flash/vector_math.hpp','kernels/hip/qwen_flash/q8_math.hpp',
    'kernels/hip/quantized_dot.hpp','kernels/hip/packed_dot.hpp',
    'include/lie/qwen_q8_fixed6144.h','src/models/qwen_vector.c',
    'tests/test_qwen_q8_fixed6144.cpp','tests/qwen_q8_fixed6144_recipe.cmake',
    'tests/qwen_q8_fixed6144_guards.cmake','cmake/qwen-q8-fixed6144-model.cmake',
    'adapters/gufo-state/qwen-q8-fixed6144-model-edits.json',
    'cmake/provider/Source.cmake','cmake/gufo-runtime/CMakeLists.txt',
    'cmake/qwen-matrix.cmake','tools/qualification/q8_fixed6144/CMakeLists.txt']
out = dict(passed=True, GPU_used=False, CPU_CTests=6, objects=build['objects'],
    source_sha256={name:sha(R/name) for name in sources},
    compilation_database_sha256=sha(R/'build/q8-fixed6144-r704/compile_commands.json'),
    native_control_symbol_verified_in_current_R702_trace=True,
    current_profile_source_sha256=sha(E/'r702-ssm-group8-model256k/intake.json'),
    images={role: dict(path=str(path.relative_to(R)), sha256=sha(path)) for role, path in images.items()},
    current_selected_vector_image=current_pin, native_functions_exact=unchanged,
    native_metadata_exact=True, shared_original_body_reconstructed_exact=True, fixed_24_group_order_proven=True,
    symbols=dict(native=native, candidate=candidate), resources=resources, ISA=isa,
    actual_GPU_launch_verified=False, GPU_numerics_verified=False,
    numerical_order_machine_audit_complete=True, arithmetic_opcode_sequence=arithmetic, uniform_scalar_loop_verified=True, operator_performance_measured=False,
    model_performance_measured=False, actual_provider_source_connected=True, actual_provider_caller_compiled=True, caller_compile_receipt_sha256=sha(H/'caller-compile-result.json'),
    normal_default_changed=False, MTP_paused=True, future_grant=False)
(H / 'static-audit.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, native_functions_preserved=len(unchanged),
    CPU_CTests=6, GPU_used=False, resources={role: dict(VGPR=resources[role]['.vgpr_count'],
    SGPR=resources[role]['.sgpr_count'], packets=isa[role]['instruction_packets'],
    instructions=isa[role]['instructions']) for role in isa})))
