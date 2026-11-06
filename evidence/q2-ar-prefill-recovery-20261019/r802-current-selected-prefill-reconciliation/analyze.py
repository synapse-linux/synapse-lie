# SPDX-License-Identifier: MIT
"""Reconcile a closed current-control trace; no remote or GPU operation."""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
ROOT = H.parents[2]
P = E / 'r785-attention-uniform-keys-normal-model256k'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    plan_path = P / 'window-plan.json'
    assert sha(plan_path) == '7404d42fb4e72748f6110a397c73974ac27da1931331cbe5f06c1889b13de7a7'
    plan = read(plan_path)
    collected = P / plan['label']
    case = collected / '0-profile-control-262144-case-review.json'
    assert sha(case) == '90ba4ce9806ab5cb609e524d46393a510ced8e240d44684cf47baedcccbdfe4d'
    saved = read(case)
    trace = collected / saved['path']
    assert sha(trace) == saved['sha256'] == 'f406651475d0cab36f4d590f858208d34e2e0b02d188a37b68698363c3dfebf1'
    proof = read(P / 'review-recovery/recovery-proof.json')
    original = read(P / 'verification.json')
    assert proof['passed'] and proof['original_receipts_unchanged']
    assert proof['original_review_exit_code'] == proof['original_driver_exit_code'] == 1
    assert not original['passed'] and original['external_passed']
    strong_path, release_path = (collected / name for name in ('strong-closure.json', 'release.json'))
    assert sha(strong_path) == original['strong_sha256'] == proof['strong_sha256']
    assert sha(release_path) == original['release_sha256'] == proof['release_sha256']
    inventory = read(strong_path)['artifact_hashes']
    assert inventory[case.name] == sha(case) and inventory[saved['path']] == sha(trace)
    assert saved['candidate'] is False and plan['control_is_current_R757_numeric_control']
    assert saved['policy']['direct_original'] and saved['policy']['zero_payload_copies']
    binary = ROOT / plan['local_inputs']['qwen-control']
    assert sha(binary) == inventory['qwen-control'] == plan['control_binary_sha256']
    assert sha(collected / 'plan.json') == sha(plan_path)
    exit_record = read(collected / '0-profile-control-262144-exit.json')
    assert exit_record['actual_exit_code'] == exit_record['independent_case_review_exit'] == 0
    classifier = E / 'r606-selected-sustained-profile/stage-helpers.py'
    aliases_path = E / 'r759-current-prefill-costs/analysis.json'
    aliases = read(aliases_path)
    assert sha(classifier) == aliases['family_rule_sha256']
    reader_path = P / 'profile-review.py'
    assert sha(reader_path) == plan['staged_sha256']['profile-review.py']
    inputs = [plan_path, case, trace, strong_path, release_path, binary, reader_path,
              classifier, aliases_path, P / 'review-recovery/recovery-proof.json',
              collected / '0-profile-control-262144-command.json']
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in inputs}
    reader = module(reader_path, 'closed_prefill_reader_r802')
    recomputed = reader.trace_check(trace, False, plan, 262144)
    for key in ('actual_prefill_chunks', 'prefill_counts', 'prefill_durations_ns',
                'decode_counts', 'prefill', 'decode', 'chunks'):
        assert recomputed[key] == saved[key], key
    assert saved['actual_prefill_chunks'] == 128
    rules = module(classifier, 'retained_family_rules_r802')
    family_ns, family_calls, kernels = Counter(), Counter(), []
    for name, ns in saved['prefill_durations_ns'].items():
        family = rules.family(aliases['role_normalizations'].get(name, name))
        calls = saved['prefill_counts'][name]
        family_ns[family] += ns
        family_calls[family] += calls
        kernels.append(dict(name=name, family=family, kernel_ns=ns, calls=calls,
                            kernel_ms_per_chunk=ns / 128e6))
    assert sum(family_ns.values()) == saved['prefill']['kernel_ns']
    families = [dict(family=name, kernel_ns=ns, calls=family_calls[name],
        kernel_ms_per_chunk=ns / 128e6, calls_per_chunk=family_calls[name] / 128,
        share_percent=100 * ns / saved['prefill']['kernel_ns'])
        for name, ns in family_ns.most_common()]
    assert all(sha(ROOT / name) == digest for name, digest in hashes.items())
    result = dict(schema='lie.current-selected-prefill-reconciliation.v1', passed=True,
        source_sha256=sha(Path(__file__)), input_sha256=hashes, current_numeric_control='R757',
        closed_profile_scope='R785 control only; 128 complete chunks, physical262144, TG1',
        original_frozen_review_exit=1, corrected_CPU_review_passed=True,
        actual_control_case_review_exit=0, original_failure_preserved=True,
        complete_names=len(kernels), complete_calls=sum(family_calls.values()),
        unknown_names=0, unknown_duration_ns=0, totals_ns=saved['prefill'],
        families=families, kernels=sorted(kernels, key=lambda row: -row['kernel_ns']),
        model_throughput_measured=False, physical_bandwidth_or_occupancy_measured=False,
        new_GPU_work=False, model_or_kernel_changed=False, selected_normal_changed=False,
        quality_assessed=False, future_grant=False)
    (H / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    with (H / 'families.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(families[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(families)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'kernels')}))


if __name__ == '__main__':
    main()
