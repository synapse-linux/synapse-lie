# SPDX-License-Identifier: MIT
"""Publish retained CPU/static results without claiming a new GPU test."""
import base64
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


audit = read(H / 'audit.json')
binding = read(H / 'archive-binding.json')
build = read(H / 'layout-build.json')
proof = read(H / 'layout-proof.json')
assert all(x['passed'] and not x['GPU_used'] for x in (audit, binding, build, proof))
for name, expected in {**audit['source_sha256'], **build['source_sha256']}.items():
    assert sha(R / name) == expected, name
for filename, field in [('audit.py', 'audit_source_sha256'),
                        ('bind-archive.py', 'binding_source_sha256'),
                        ('build-layout.py', 'audit_source_sha256'),
                        ('check-layout.py', 'checker_source_sha256')]:
    owner = {'audit.py': audit, 'bind-archive.py': binding,
             'build-layout.py': build, 'check-layout.py': proof}[filename]
    assert sha(H / filename) == owner[field], filename
assert sha(H / 'ctest.xml') == proof['executed_CTest_JUnit_sha256']
assert sha(H / 'compiled-layout.json') == proof['actual_compiled_map_sha256']
assert sha(H / 'native-late-v.isa.txt') == audit['disassembly_sha256']
assert binding['module_sha256'] == audit['module_sha256']
assert binding['actual_R636_host_client_bound'] and len(binding['clients']) == 4
assert not proof['block_barrier_replacement_compiled'] and not proof['GPU_numerics_verified']
suite = ET.parse(H / 'ctest.xml').getroot()
assert suite.get('tests') == '2' and suite.get('failures') == '0'
tests = []
for case in suite.findall('testcase'):
    assert case.get('status') == 'run' and case.find('failure') is None
    result = json.loads(case.find('system-out').text)
    assert result['passed'] and result['integer_layout_only'] and result['checks'] == 2215952
    tests.append(dict(name=case.get('name'), elapsed_s=float(case.get('time')), result=result))
assert {x['name'] for x in tests} == {'attention_k_layout', 'attention_k_layout_sanitized'}
failure = read(H / 'initial-layout-oracle.raw.json')
assert failure['actual_exit_code'] == 1
assert hashlib.sha256(base64.b64decode(failure['source'], validate=True)).hexdigest() == failure['source_sha256']
thermal = {name: read(H / name / 'result.json') for name in (
    'audit-thermal', 'binding-thermal', 'layout-tests-thermal', 'ctest-junit-thermal',
    'layout-oracle-thermal', 'layout-oracle-corrected-thermal')}
for name, result in thermal.items():
    assert result['exit_code'] == (1 if name == 'layout-oracle-thermal' else 0)
    assert max(result['peak_c'].values()) < 98
raw = (H / 'native-late-v.isa.txt').read_bytes()
save(H / 'native-late-v.isa.raw.json', dict(
    encoding='base64', original_file='native-late-v.isa.txt', byte_count=len(raw),
    sha256=hashlib.sha256(raw).hexdigest(), data=base64.b64encode(raw).decode('ascii')))
receipt_path = R / 'docs/development/validation/qwen-attention-native-isa-layout-r637-2026-10-31.json'
source_paths = [*build['source_sha256'], 'third_party/gufo/qwen-attention-port.json']
provenance = {
    'SPDX-License-Identifier': 'MIT', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    'parent_provenance': 'third_party/gufo/qwen-attention-port.json',
    'reference_function': 'WmmaCausalAttentionKernel<4,16,true,true,2048>',
    'reference_file': 'kernels/hip/qwen_flash/attention_wmma.hpp',
    'private_helper': 'kernels/hip/qwen_flash/attention_k_wave_layout.h',
    'helper_origin': 'First-party integer packet assignment derived from the retained K/V LDS layout',
    'actual_model_caller': 'src/models/qwen_attention.c -> lie_hip_qwen_attention_wmma',
    'helper_used_by_model_caller': False, 'GPU_kernel_implemented': False,
    'GPU_qualified': False, 'performance_measured': False, 'default_changed': False,
    'source_notice': 'third_party/gufo/LICENSE and third_party/gufo-NOTICE retained',
    'source_sha256': {name: sha(R / name) for name in source_paths}}
provenance_path = R / 'third_party/gufo/qwen-attention-wave-staging.json'
save(provenance_path, provenance)
evidence_names = ['audit.json', 'archive-binding.json', 'layout-build.json', 'layout-proof.json',
                  'ctest.xml', 'compiled-layout.json', 'initial-layout-oracle.raw.json',
                  'native-late-v.isa.raw.json', 'model-caller.txt', 'audit.py', 'bind-archive.py',
                  'build-layout.py', 'check-layout.py', 'record.py']
receipt = dict(schema='lie.attention.cpu-layout-qualification.v1', passed=True,
    scope='R637 CPU integer layout, native static ISA and archive/client binding only',
    GPU_used=False, model_inference=False, integer_layout_only=True,
    CPU_tests=tests, checks_per_test=2215952, sanitizers='address,undefined,leaks',
    native_cross_wave_conflicting_packets=316, proposed_cross_wave_conflicting_packets=0,
    logical_KV_request_ratio=1.0, physical_DRAM_bandwidth_measured=False,
    native_module_sha256=audit['module_sha256'], native_complete_function_coverage=True,
    native_static_block_barrier_sites=7, native_static_WMMA_sites=14,
    native_used_VGPR=223, native_reserved_VGPR=224, native_static_LDS=29744,
    native_scratch=0, runtime_module_capture=False, exact_R431_native_image=True,
    complete_native_image_bound_to_four_clients=True, GPU_kernel_implemented=False,
    GPU_numerics_verified=False, performance_assessed=False, normal_default_changed=False,
    selected_build='build/q2-ssm-lds-layout-normal-r627', MTP_paused=True,
    latest_actual_GPU_test='R636', latest_actual_GPU_release_sha256='3eac9b77b6794f3d49ff7cb3ef0bd90f8aaf9a6eb04e752c61fb0021dbb33c9d',
    initial_reader_failure_preserved=True, thermal_results=thermal,
    remaining_gates=['private HIP implementation', 'compiled wave/barrier ISA and resources',
                     'full GPU numerical outputs, witnesses, negative controls and graph replay',
                     'complete GPU operator timings', 'eligible original-model PP2048/TG128 comparison'],
    future_grant=False, source_sha256=build['source_sha256'],
    provenance_sha256=sha(provenance_path),
    evidence_sha256={str((H / name).relative_to(R)): sha(H / name) for name in evidence_names},
    document_sha256=sha(D / 'ATTENTION-CURRENT-ISA-LAYOUT-R637.md'))
save(receipt_path, receipt)
current_path = E / 'CURRENT.json'
current = read(current_path)
assert current['active_runtime'] is None and current['active_gpu_window'] is None
assert current['latest_release']['release_sha256'] == receipt['latest_actual_GPU_release_sha256']
stale_keys = ('next', 'next_action', 'next_CPU_action', 'current_work',
              'next_available_safe_action', 'latest_test_visibility')
if 'metadata_reconciliation_R637' not in current:
    current['metadata_reconciliation_R637'] = dict(
        reason='R636 terminal receipts supersede stale live-driver observation/recovery instructions',
        previous_fields={key: current.get(key) for key in stale_keys})
next_action = ('Implement one private wave-owned K staging variant in the shared HIP attention body; '
               'retain post-K block barrier, native four-query K/V reuse, mask/tail order and precision. '
               'Then compile/inspect ISA and freeze GPU numerical/operator qualification; '
               'R637 CPU tests are not GPU qualification. No active GPU window; MTP paused.')
for key in ('next', 'next_action', 'next_CPU_action', 'next_available_safe_action'):
    current[key] = next_action
current['current_work'] = 'R637 CPU/static block complete; private GPU attention implementation and all GPU gates pending'
current['latest_test_visibility'] = 'R636 latest actual GPU/model: full256K PP-0.116217%, privateOFF; R637 two CPU/sanitizer CTests and ISA/binding only'
current['latest_completed_block'] = current['last_completed_block'] = 'R637 attention native ISA/layout CPU verification published; no GPU implementation or benchmark'
current['r637'] = dict(status='CPU_STATIC_PASSED_GPU_IMPLEMENTATION_AND_QUALIFICATION_PENDING',
    receipt=str(receipt_path.relative_to(R)), receipt_sha256=sha(receipt_path),
    document=str((D / 'ATTENTION-CURRENT-ISA-LAYOUT-R637.md').relative_to(R)),
    GPU_used=False, CPU_CTests=2, checks_per_test=2215952, default_changed=False,
    next=next_action)
current['owned_gpu_work_remaining'] = False
current['goal_achieved'] = current['goal_complete'] = False
save(current_path, current)
print(json.dumps(dict(passed=True, verified_retained_CTests=2, GPU_used=False,
                      latest_actual_GPU_test='R636', R637_GPU_tests='not run',
                      receipt=str(receipt_path.relative_to(R)), receipt_sha256=sha(receipt_path))))
