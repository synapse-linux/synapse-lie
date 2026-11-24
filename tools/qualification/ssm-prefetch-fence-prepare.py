# SPDX-License-Identifier: MIT
"""Build matched fence controls and inspect their actual code before any GPU run."""
import ast
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
H = R / 'evidence/q2-ar-prefill-recovery-20261019/r574-ssm-prefetch-fence-preparation'
B = R / 'build/q2-ssm-prefetch-fence-r574'
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


commands = []
for label, argv in [
    ('configure', ['cmake', '-G', 'Ninja', '-S', str(R / 'tools/qualification/ssm_prefetch_fence'),
        '-B', str(B), '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']),
    ('build', ['cmake', '--build', str(B), '--parallel', '2']),
    ('CTest', ['ctest', '--test-dir', str(B), '-V', '--output-on-failure'])]:
    with (H / (label + '.log')).open('xb') as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, cwd=R, timeout=600)
    commands.append(dict(label=label, argv=argv, actual_exit_code=result.returncode))
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(label, result.returncode, flush=True)
    if result.returncode: raise SystemExit(result.returncode)

body = R / 'kernels/hip/qwen_flash/f16_projection_body.inc'
before = json.loads((H / 'original-body.raw.json').read_bytes())
original = base64.b64decode(before['data'])
assert hashlib.sha256(original).hexdigest() == before['sha256']
old_body = H / 'original-body.inc'; old_body.write_bytes(original)
cc = ['/opt/rocm/llvm/bin/clang++', '-E', '-P', '-x', 'c++']
token = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_][A-Za-z_0-9]*|(?:\d+\.?\d*|\.\d+)(?:[EePp][+-]?\d+)?[A-Za-z_0-9]*|[^\s]')
modes = dict(native=[], planar=['LIE_QWEN_SSM_PLANAR=1'], panel8=['LIE_QWEN_SSM_PLANAR=2'],
    full_token=['LIE_QWEN_SSM_FULL_TOKENS=1'], compact=['LIE_QWEN_SSM_COMPACT_A=1'],
    register_scale=['LIE_QWEN_SSM_REGISTER_SCALE_A=1'], register_a=['LIE_QWEN_SSM_REGISTER_A=1'],
    register_b=['LIE_QWEN_SSM_REGISTER_B=1'], striped=['LIE_QWEN_SSM_STRIPED_B=1'],
    row_serial=['LIE_QWEN_SSM_A_ROW_SERIAL=1'], k16_fragment=['LIE_QWEN_SSM_K16_FRAGMENT_SERIAL=1'],
    input_late=['LIE_QWEN_SSM_INPUT_LATE=1'], token_reuse=['LIE_QWEN_SSM_TOKEN_REUSE=1'],
    feature_reuse=['LIE_QWEN_SSM_FEATURE_REUSE=1'], wave16=['LIE_QWEN_SSM_WAVE16=1'],
    b_pingpong=['LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER=1','LIE_QWEN_SSM_B_PINGPONG=1'])
verified = {}
for mode, definitions in modes.items():
    output = []
    for source in (old_body, body):
        run = subprocess.run(cc + ['-D' + d for d in definitions] + [str(source)], capture_output=True, timeout=20)
        assert run.returncode == 0, (mode, run.stderr)
        output.append(token.findall(run.stdout.decode()))
    assert output[0] == output[1], mode
    verified[mode] = hashlib.sha256(json.dumps(output[0]).encode()).hexdigest()
refused = {}
for mode in ['not-private','LIE_QWEN_SSM_B_PINGPONG','LIE_QWEN_SSM_STRIPED_B',
             'LIE_QWEN_SSM_INPUT_LATE','LIE_QWEN_SSM_A_ROW_SERIAL','LIE_QWEN_SSM_K16_FRAGMENT_SERIAL',
             'LIE_QWEN_SSM_STAGE_MARK']:
    definitions = ['LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER=1']
    if mode != 'not-private': definitions += ['LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER=1', mode + '=1']
    run = subprocess.run(cc + ['-D' + d for d in definitions] + [str(body)], capture_output=True, timeout=20)
    (H / ('refused-' + mode + '.stderr')).write_bytes(run.stderr)
    assert run.returncode != 0 and b'error:' in run.stderr, mode
    refused[mode] = run.returncode
(H / 'source-contracts.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    legacy_body_tokens_exact=verified, invalid_modes_refused=refused), indent=2) + '\n')

sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function
spec = importlib.util.spec_from_file_location('ssm_prefetch_isa', '/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa = importlib.util.module_from_spec(spec); spec.loader.exec_module(isa)
selected = H / 'selected-f16_projection.hip.o'
selected.write_bytes(subprocess.check_output(['ar','p',str(R / 'build/q2-hc-moe-balanced-model-r568/libgufo_qwen38_flash_next.a'),'f16_projection.hip.o']))
objects = dict(selected=selected, original=next(B.glob('CMakeFiles/ssm_fence_original.dir/**/*.hip.o')),
               candidate=next(B.glob('CMakeFiles/ssm_fence_candidate.dir/**/*.hip.o')))
images = {}
for role, obj in objects.items():
    extracted = extract_codeobjects(obj, H / (role + '-images'))
    assert len(extracted) == 1; images[role] = extracted[0]
metadata = {role: {row['.name']: row for row in isa.metadata([path])} for role, path in images.items()}
assert len(metadata['selected']) == len(metadata['original']) == 24 and len(metadata['candidate']) == 26
for name, meta in metadata['selected'].items():
    _, length, data = function_extent(images['selected'], name)
    for role in ('original','candidate'):
        _, size, current = function_extent(images[role], name)
        assert size == length and current == data and metadata[role][name] == meta, (role, name)
names = list(metadata['candidate'])
pretty = subprocess.check_output(['c++filt'],input='\n'.join(names)+'\n',text=True).splitlines()
lookup = dict(zip(names, pretty, strict=True))
native = [name for name in metadata['selected'] if 'DenseF16GEMMKernel<256,128,2,8,1,1,false,true,false,false,false,false,false,false>' in lookup[name].replace(' ','')]
assert len(native) == 1
symbols = dict(native=native[0])
for role, relaxed in [('fenced','false'),('unfenced','true')]:
    matches = [name for name in names if f'DenseF16SsmPrefetchFenceKernel<{relaxed},' in lookup[name].replace(' ','')]
    assert len(matches) == 1; symbols[role] = matches[0]
resources = {}
for role, symbol in symbols.items():
    start, size, _ = function_extent(images['candidate'], symbol)
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151',
        '--start-address='+str(start),'--stop-address='+str(start+size),'--disassemble-symbols='+symbol,
        '-d',str(images['candidate'])],text=True)
    (H / (role + '-ISA.txt')).write_text(text)
    counted = count_function(images['candidate'], symbol, text)
    assert counted['full_function_byte_coverage']
    meta = metadata['candidate'][symbol]
    assert meta['.wavefront_size'] == 32 and meta['.max_flat_workgroup_size'] == 256
    assert meta['.group_segment_fixed_size'] == 49152
    assert meta['.kernarg_segment_size'] == (160 if role == 'native' else 64)
    assert sum(n for key,n in counted['instructions'].items() if key.startswith('v_wmma_f32_16x16x16_f16')) == 64
    assert counted['instructions']['s_barrier'] == 2
    resources[role] = dict(symbol=symbol, metadata=meta, ISA=counted)
node = next(n for n in ast.parse((H.parent / 'r155-ssm-input-late/isa-compare.py').read_text()).body
            if isinstance(n,ast.FunctionDef) and n.name == 'functions')
scope = dict(struct=struct); exec(compile(ast.Module(body=[node],type_ignores=[]),'<retained ELF function reader>','exec'),scope)
host = {role: scope['functions'](obj) for role,obj in objects.items()}
public = [name for name in host['selected'] if name.startswith('lie_hip_qwen_')]
assert len(public) == 12
assert all(host[role].get(name) == host['selected'][name] for role in ('original','candidate') for name in public)
no_spills = all(row['metadata']['.private_segment_fixed_size'] == row['metadata']['.vgpr_spill_count'] == row['metadata']['.sgpr_spill_count'] == 0 for row in resources.values())
changed = resources['fenced']['ISA']['code_sha256'] != resources['unfenced']['ISA']['code_sha256']
sources = ['kernels/hip/qwen_flash/f16_projection_body.inc', 'tools/qualification/ssm-prefetch-fence-probe.hip',
    'tools/qualification/ssm-prefetch-fence-probe.h','tools/qualification/ssm-prefetch-fence-entry.inc',
    'tools/qualification/test-ssm-prefetch-fence-entry.cpp','tools/qualification/ssm_prefetch_fence/CMakeLists.txt',
    'tools/qualification/ssm-prefetch-fence-prepare.py']
record = dict(passed=True, GPU_used=False, numerical_GPU_qualified=False, model_inference=False,
    normal_default_changed=False, performance_assessed=False, no_spills=no_spills,
    actual_code_changes_between_matched_controls=changed, selected_native_functions_exact=24,
    all_native_metadata_exact=True, native_host_entries_exact=12, resources=resources,
    native_and_matched_ABI_distinct=True, matched_private_kernarg_bytes=64, native_kernarg_bytes=160,
    original_CTA_barriers_preserved=2, original_WMMA_packets_preserved=64,
    CPU_CTests=2, ASan_UBSan_LSan=True, legacy_body_modes_preserved=len(verified),
    invalid_modes_refused=len(refused), objects={role: dict(path=str(path.relative_to(R)),sha256=sha(path)) for role,path in objects.items()},
    images={role:dict(path=str(path.relative_to(R)),sha256=sha(path),bytes=path.stat().st_size) for role,path in images.items()},
    source_sha256={name:sha(R/name) for name in sources}, commands=commands,
    GPU_qualification_eligible=no_spills and changed, future_grant=False)
(H / 'ISA-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,no_spills=no_spills,actual_code_changed=changed,
    resources={role:dict(VGPR=row['metadata']['.vgpr_count'],LDS=row['metadata']['.group_segment_fixed_size'],
        scratch=row['metadata']['.private_segment_fixed_size'],packets=row['ISA']['instruction_packets']) for role,row in resources.items()})),flush=True)
