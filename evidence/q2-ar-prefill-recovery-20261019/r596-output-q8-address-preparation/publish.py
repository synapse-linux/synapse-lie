# SPDX-License-Identifier: MIT
"""Retain the private source/host/ISA preparation without a GPU claim."""
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def main():
    result = load(H / 'ISA-audit.json')
    assert result['passed'] and result['existing_GPU_functions_exact_to_selected'] == 25
    assert result['public_host_entries_exact'] == 12
    for name, digest in result['source_sha256'].items():
        assert sha(R / name) == digest
    for label in ('build', 'compile', 'test', 'ISA-corrected'):
        assert load(H / (label + '-thermal/result.json'))['exit_code'] == 0
    assert load(H / 'ISA-thermal/result.json')['exit_code'] == 1
    log = (H / 'test-thermal/command.log').read_text()
    proofs = [json.loads(x) for x in re.findall(r'^\d+: (\{.*\})$', log, re.MULTILINE)]
    assert len(proofs) == 4
    assert sum('reached_offset_checks' in p for p in proofs) == 2
    assert sum(p.get('reached_offset_checks', 0) for p in proofs) == 2 * 491520
    assert sum(p.get('accepted_shape_alignment_arms', 0) for p in proofs) == 2 * 128
    assert sum(p.get('pre_enqueue_refusals', 0) for p in proofs) == 2 * 2304
    assert sum(p.get('sticky_failure_checks', 0) for p in proofs) == 2 * 128
    result['CPU_CTests'] = 4
    result['ASan_UBSan_LSan'] = True
    result['CPU_proofs'] = proofs
    result['CPU_limit_C'] = 98
    result['CPU_peak_C'] = max(v for label in ('build', 'compile', 'test', 'ISA', 'ISA-corrected')
                               for path, v in load(H / (label + '-thermal/result.json'))['peak_c'].items()
                               if 'hwmon6' in path)
    result['initial_reader_failure_retained'] = dict(actual_exit_code=1,
        source='audit-initial.raw.json', error='Expected b16 suffix; actual compiler mnemonic is buffer_load_u16',
        correction='Exact four unsigned16scale sites and eight128bit code sites verified against full ELF function bytes',
        numerical_object_or_test_rebuilt=False)
    result['actual_model_launch_verified'] = False
    result['selected_normal_artifact_changed'] = False
    result['actual_GPU_numerical_and_timing_gate_pending'] = True
    result['comparison_is_private_only'] = True
    # Keep exact object bytes even if a later build-cache cleanup is requested.
    objects = [R / value['path'] for value in result['objects'].values()]
    archive = H / 'qualified-numerical-objects.tar.zst'
    assert not archive.exists()
    command = ['tar', '-I', 'zstd -T1 -3', '-cf', str(archive), '-C', str(R),
               *[str(p.relative_to(R)) for p in objects]]
    with (H / 'archive.log').open('xb') as stream:
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    (H / 'archive-exit.json').write_text(json.dumps(dict(argv=command, actual_exit_code=code), indent=2) + '\n')
    assert code == 0
    for path in objects:
        raw = subprocess.check_output(['tar', '--zstd', '-xOf', str(archive), str(path.relative_to(R))])
        assert hashlib.sha256(raw).hexdigest() == sha(path)
    result['numerical_archive'] = dict(path=str(archive.relative_to(R)), sha256=sha(archive),
                                      bytes=archive.stat().st_size, all_object_stream_hashes_verified=True)
    capsules = {}
    for pattern in ('*-ISA.txt', '*-thermal/command.log'):
        for p in H.glob(pattern):
            raw = p.read_bytes()
            capsules[str(p.relative_to(H))] = dict(sha256=hashlib.sha256(raw).hexdigest(),
                                                  encoding='base64', bytes_base64=base64.b64encode(raw).decode())
    (H / 'logs.raw.json').write_text(json.dumps(capsules, indent=2) + '\n')
    (H / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    receipt = R / 'docs/development/validation/qwen-output-q8-address-preparation-2026-10-30.json'
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    provenance = dict(license='MIT', upstream_repository='https://github.com/gufo-org/gufo',
        upstream_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e', notice='third_party/gufo-NOTICE',
        original_body='kernels/hip/qwen_flash/f16_projection_body.inc',
        parent_body_commit='5e315009e',
        adaptation='Private original-Q8 bounded weight-address delivery; all existing numerical tokens and selected function bodies preserved',
        C17_owner='tools/qualification/output-q8-address.h',
        numerical_entry='tools/qualification/output-q8-address-probe.hip',
        compiler_resource_API_reference='third_party/gufo/qwen-ssm-q8-address.json',
        new_dependency=False, GPU_qualified=False, model_selected=False,
        source_sha256=result['source_sha256'], receipt=str(receipt.relative_to(R)), receipt_sha256=sha(receipt),
        future_grant=False)
    (R / 'third_party/gufo/qwen-output-q8-address.json').write_text(json.dumps(provenance, indent=2) + '\n')
    status_path = H.parent / 'CURRENT.json'
    current = load(status_path)
    current['latest_completed_block'] = 'R596private Q8recurrent-output address source/host/ISA preparation complete;GPU numerical gate pending'
    current['last_completed_block'] = 'R596matched native exact;25old GPUfunctions/12host entries unchanged;4CPU/sanitizer tests pass'
    current['current_goal_turn_classification'] = 'progress: R595saved costs/priced bytes followed by distinct R596implemented private address variant and full native binding checks'
    current['current_work'] = 'Prepare full numerical/alignment/FP64/graph/loaded-image and complete-operator qualification for original-Q8 output buffer32'
    current['next'] = current['current_work']
    current['next_action'] = current['current_work']
    current['next_available_safe_action'] = current['current_work']
    current['r596'] = dict(receipt=str(receipt.relative_to(R)), sha256=sha(receipt), GPU_used=False,
                           source_host_ISA_preparation_closed=True, GPU_numerical_gate_pending=True,
                           normal_selected_changed=False)
    status_path.write_text(json.dumps(current, indent=2) + '\n')
    (H / 'final-checks.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
        exact_matched_native_and_existing_functions=True, CPU_and_sanitizer_tests_passed=4,
        full_GPU_numerical_and_timing_gate_pending=True, selected_R584_unchanged=True,
        MTP_optimization_paused=True, broader_goal_complete=False), indent=2) + '\n')
    print(json.dumps(dict(passed=True, receipt_sha256=sha(receipt), GPU_used=False,
                          archive_bytes=archive.stat().st_size, CPU_peak_C=result['CPU_peak_C'])))


if __name__ == '__main__':
    main()
