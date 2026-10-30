# SPDX-License-Identifier: MIT
"""Audit the completed host/product boundary without device or model access."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/q2-output-q8-address-model-r599'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


old = subprocess.check_output(['git', 'show', '242760672:tools/qualification/output-q8-address.h'], cwd=R, text=True)
shared = (R / 'include/lie/qwen_output_q8_address.h').read_text()
shared = shared[:shared.index('\n#ifdef __cplusplus\nextern "C"')] + '\n#endif\n'
shared = shared.replace('LIE_QWEN_OUTPUT_Q8_ADDRESS_H', 'LIE_QUALIFICATION_OUTPUT_Q8_ADDRESS_H')
shared = shared.replace('/* Shared original-Q8 numerical envelope; performance selection is separate. */',
                        '/* Private original-Q8 prefill envelope; normal selection is unchanged. */')
assert shared == old, 'Centralization must preserve every original bound and offset expression'
record = read(H / 'build-receipt.json')
assert record['passed'] and not record['GPU_used']
for path, want in record['source_sha256'].items():
    assert sha(R / path) == want, path
for pin in [*record['binaries'].values(), *record['archives'].values(),
            record['numerical_object'], record['numerical_image']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
assert all(row['actual_exit_code'] == 0 for row in record['commands'])
log = (B / 'host/Testing/Temporary/LastTest.log').read_text()
proofs = [json.loads(line) for line in log.splitlines() if line.startswith('{')]
assert len(proofs) == 14 and all(p.get('passed', True) and p['GPU_used'] is False for p in proofs)
retained_entries = [p for p in proofs if 'matched_entries' in p]
retained_offsets = [p for p in proofs if 'reached_offset_checks' in p]
assert len(retained_entries) == len(retained_offsets) == 2
assert all(p['accepted_shape_alignment_arms'] == 128 and p['pre_enqueue_refusals'] == 2304
           and p['sticky_failure_checks'] == 128 for p in retained_entries)
assert all(p['reached_offset_checks'] == 491520 and p['refusals'] == 11
           and p['original_64bit_oracle'] for p in retained_offsets)
assert len(re.findall(r'^Test Passed\.$', log, re.MULTILINE)) == 14
new = [p for p in proofs if 'model_entry_checks' in p]
assert len(new) == 10 and all(p['model_entry_checks'] == 201 and p['sticky_failures'] == 2 for p in new)
assert sum(p['enabled'] for p in new) == 2
(H / 'actual-CTest.log').write_bytes((B / 'host/Testing/Temporary/LastTest.log').read_bytes())
record['host_test_proofs'] = proofs
record['bounded_arithmetic_centralized_without_changes'] = True
record['numerical_qualification_provenance'] = 'R598, exact complete27-function image reused without GPU compilation'
cpu_paths = {sensor['path'] for name in ['host-thermal', 'model-thermal']
             for sensor in read(H / name / 'plan.json')['sensors']
             if sensor['name'] in ['k10temp', 'coretemp']}
record['CPU_peak_C'] = max(v for path in ['host-thermal/result.json', 'model-thermal/result.json']
                          for key, v in read(H / path)['peak_c'].items() if key in cpu_paths)
record['CPU_limit_C'] = 98
record['completed_block'] = 'Shared exact-shape C17/model preparation; actual original-model qualification remains open'
record['latest_actual_release'] = read(R / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json')['latest_release']
record['no_new_GPU_admission'] = True
record['original_quantization_and_arithmetic_preserved'] = True
record['new_precision_narrowing'] = False
record['stage'] = 'P01 private model qualification preparation'
record['initial_audit_exit_code'] = 1
record['initial_audit_reason'] = 'Extractor selected only new passed-key records and omitted the four unchanged GPU_used-key proof records; no test/numerical/image was rerun or changed.'
(H / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
receipt = R / 'docs/development/validation/qwen-output-q8-address-model-preparation-2026-10-30.json'
receipt.write_text(json.dumps(record, indent=2) + '\n')
current_path = R / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
current = read(current_path)
assert current['latest_release']['label'] == 'lie-output-q8-address-20261030-r598'
current['r599'] = dict(receipt=str(receipt.relative_to(R)), sha256=sha(receipt),
    actual_model_launch_verified=False, same_binary_OFF_ON=True, numerical_recompile=False,
    host_tests=14, private_products=record['binaries'], normal_default_changed=False)
for name in ['latest_completed_block', 'last_completed_block']:
    current[name] = 'R599 exact-shape shared C17/private model products linked;14 normal/sanitizer checks and exact qualified image/native fallback/product gates pass;actual model comparison pending'
for name in ['next', 'next_action', 'next_available_safe_action', 'current_work']:
    current[name] = 'Freeze one actual model comparison of the same R599 binary OFF/ON; canonical PP2048/chunk2048/TG128 C1 AR, actual loaded images/selected output kernel/full outputs and unchanged decode guard; no MTP.'
current['goal_complete'] = current['goal_achieved'] = False
current['active_gpu_window'] = current['active_runtime'] = None
current['owned_gpu_work_remaining'] = False
current_path.write_text(json.dumps(current, indent=2, ensure_ascii=False) + '\n')
provenance_path = R / 'third_party/gufo/qwen-output-q8-address.json'
provenance = read(provenance_path)
provenance['shared_C17_address_contract'] = 'include/lie/qwen_output_q8_address.h'
provenance['shared_model_selector'] = 'src/models/qwen_output_q8_address.c'
provenance['model_preparation'] = dict(receipt=str(receipt.relative_to(R)), sha256=sha(receipt),
    model_selected=False, actual_model_launch_verified=False, numerical_recompiled=False,
    source_sha256=record['source_sha256'])
provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
inventory = []
for path in sorted(H.rglob('*')):
    if path.is_file() and path.suffix not in ['.hsaco', '.o', '.gz', '.zst', '.pyc'] and '__pycache__' not in path.parts:
        if path.name not in ['retained-inventory.json']:
            inventory.append(dict(path=str(path.relative_to(H)), sha256=sha(path), bytes=path.stat().st_size))
(H / 'retained-inventory.json').write_text(json.dumps(dict(files=inventory,
    large_objects_and_images_retained_local=True, model_payload_accessed=False), indent=2) + '\n')
print(json.dumps(dict(passed=True, host_CTests=14, numerical_recompiled=False,
    image=record['numerical_image']['sha256'], selected='R584', CPU_peak_C=record['CPU_peak_C'],
    actual_model_gate_pending=True)))
