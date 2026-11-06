# SPDX-License-Identifier: MIT
"""Reject relabelled or incompletely retired failure; CPU-only controls."""
import copy
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
P = H.parent / 'r817-q8-selective-model256k'
read = lambda p: json.loads(p.read_bytes())
spec = importlib.util.spec_from_file_location('frozen_retirement_admission', H / 'freeze-build.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
old = read(P / 'window-plan.json')
r = P / old['label']
args = [old, read(P / 'verification.json'), read(P / 'external-check.json'),
        read(r / 'strong-closure.json'), read(r / 'release.json'), read(P / 'analysis.json')]
module.predecessor_integrity(*args)
assert module.verify_closed_artifacts(old,args[3],r)==50
refused = []
changes = [
    (0, 'label', 'unknown'), (1, 'passed', True), (1, 'external_passed', False),
    (2, 'passed', False), (2, 'boot_matches', False), (2, 'receipts_match', False),
    (2, 'model_metadata_unchanged', False), (2, 'scans', []),
    (3, 'passed', True), (3, 'commands', []), (4, 'passed', True), (4, 'future_grant', True),
    (5, 'failure_evidence_verified', False), (5, 'external_retirement_passed', False),
    (5, 'control_diagnostic_exit', 1), (5, 'candidate_diagnostic_exit', 0),
    (5, 'candidate_actual_CU_calls', 1), (5, 'warmup_or_ABBA_started', True),
    (5, 'normal_promoted', True), (5, 'model_performance_measured', True),
    (5, 'strong_sha256', '0' * 64), (5, 'release_sha256', '0' * 64),
    (1, 'artifact_hashes_verified', 49)]
for i, key, value in changes:
    altered = copy.deepcopy(args)
    altered[i][key] = value
    try:
        module.predecessor_integrity(*altered)
    except (AssertionError, KeyError, TypeError):
        refused.append(str(i) + ':' + key)
    else:
        raise AssertionError('Accepted invalid predecessor ' + str(i) + ':' + key)
for key in ('owned_pids', 'kfd', 'groups'):
    altered = copy.deepcopy(args)
    altered[2]['scans'][1][key] = {'group': [123]} if key == 'groups' else [123]
    try:
        module.predecessor_integrity(*altered)
    except AssertionError:
        refused.append('retirement:' + key)
    else:
        raise AssertionError('Accepted live predecessor ' + key)
out = dict(passed=True, CPU_only=True, GPU_used=False, failed_workload_not_relabelled=True,
           actual_closed_predecessor=True, all50_original_artifact_hashes_verified=True,
           original_clients_verified_at_frozen_build_paths=True,
           refused_mutations=len(refused), refused=refused)
(H / 'predecessor-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
