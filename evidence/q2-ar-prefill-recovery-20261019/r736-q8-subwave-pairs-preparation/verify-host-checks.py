# SPDX-License-Identifier: MIT
"""Reconcile actual host records without inventing a GPU test or speed result."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parents[3]
home = Path(__file__).resolve().parent
load = lambda name: json.loads((home / name).read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
normal = load('host-normal/result.json')
initial_san = load('host-sanitized/result.json')
san = load('host-sanitized-replay/result.json')
assert normal['passed'] and len(normal['steps']) == 6
assert all(s['exit_code'] == 0 for s in normal['steps'])
assert not initial_san['passed'] and initial_san['steps'][-1]['exit_code'] == -6
assert 'LeakSanitizer does not work under ptrace' in (home / 'host-sanitized/run-c17-headers.log').read_text()
assert san['passed'] and len(san['steps']) == 2
assert san['ASan'] and san['UBSan'] and san['LSan'] and not san['leak_detection_disabled']
for record in (normal, initial_san, san):
    assert record['CPU_only'] and not record['GPU_used'] and not record['performance_measured']
    assert all(sha(root / p) == expected for p, expected in record['source_sha256'].items())
for step in san['steps']:
    assert step['exit_code'] == 0 and sha(root / step['binary']) == step['sha256']
contracts = load('host-normal/run-cxx20-contracts.log')
assert contracts == load('host-sanitized-replay/mapping-and-entry-cxx20.stdout.log')
assert contracts['owned_weight_positions'] == 5120
assert contracts['bit_exact_FP32_reductions'] == 8192
assert contracts['exact_symbolic_trees'] == 2 and contracts['rejected_wrong_trees'] == 2
assert contracts['pre_enqueue_refusals'] == 42 and contracts['actual_enqueue_recordings'] == 2
assert contracts['sticky_enqueue_error'] and not contracts['model_inference']
headers = load('host-normal/run-c17-headers.log')
assert headers == load('host-sanitized-replay/map-c17.stdout.log')
assert headers['coordinates_checked'] == 640 and headers['C17_headers']
composition = load('host-normal/composition.log')
assert composition['anchor_refusals'] == list(range(8)) + ['rounding-helper']
proof = load('composed/q8-subwave-pairs-composition.json')
assert proof['reverse_projection_exact'] and proof['original_Q8_bytes_unchanged']
assert not proof['GPU_numerics_verified'] and not proof['emitted_resources_and_performance_verified']
assert proof['canonical_sha256'] == sha(root / 'kernels/hip/qwen_flash/q8_ahead_body.inc')
unchanged = []
for name in ('src/models/qwen_vector.c', 'kernels/hip/qwen_flash/vector.hip',
             'kernels/hip/qwen_flash/q8_ahead_body.inc', 'kernels/hip/qwen_flash/q8_native_math.hpp'):
    original = subprocess.run(['git', 'show', 'HEAD:' + name], cwd=root, check=True, capture_output=True).stdout
    assert original == (root / name).read_bytes()
    unchanged.append(name)
thermal = {mode: load(mode + '/result.json') for mode in (
    'host-normal-thermal', 'host-sanitized-thermal',
    'host-sanitized-replay-thermal', 'composition-thermal')}
assert [thermal[k]['exit_code'] for k in thermal] == [0, 1, 0, 0]
assert all(x['reason'] is None for x in thermal.values())
docs = [root / p for p in (
    'README.md', 'docs/PROGRESS.md', 'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/README.md',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SUBWAVE-PAIRS-PREPARATION-R736.md')]
links = 0
for p in docs:
    text = p.read_text()
    assert 'R736' in text or 'latest Q8 prototype' in text
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if 'Q8-SUBWAVE-PAIRS' in target or 'LATEST-EXPERIMENT-TESTS.md' in target:
            assert (p.parent / target.split('#')[0]).is_file(), (str(p), target)
            links += 1
inventory = {str(p.relative_to(root)): sha(p) for p in sorted(home.rglob('*'))
             if p.is_file() and p.suffix in ('.py', '.json', '.log', '.inc')
             and p.name != 'host-verification.json' and 'verification-thermal' not in p.parts}
report = dict(passed=True, state='HOST_CONTRACTS_PASSED_GPU_UNVERIFIED',
              CPU_only=True, GPU_used=False, HIP_compiled=False,
              GPU_numerics_verified=False, GPU_graphs_verified=False,
              operator_performance_measured=False, model_performance_measured=False,
              default_changed=False, native_source_unchanged=unchanged,
              exact_host_contracts=contracts, C17_header_checks=headers,
              composition_negative_controls=composition['anchor_refusals'],
              initial_sandbox_failure_retained=True, identical_sanitizer_replay=True,
              ASan=True, UBSan=True, LSan=True, leak_detection_disabled=False,
              no_CPU_model_forward=True, document_links_verified=links,
              artifact_sha256=inventory, broader_goal_complete=False, future_grant=False)
(home / 'host-verification.json').write_text(json.dumps(report, indent=2) + '\n')
validation = root / 'docs/development/validation/qwen-q8-subwave-pairs-host-r736-2026-11-05.json'
validation.write_text(json.dumps(dict(schema='lie.qualification.v1', experiment='R736',
    scope='CPU-only private Q8 subwave-pair preparation; no HIP/GPU/model qualification',
    passed=True, state=report['state'],
    verification=str((home / 'host-verification.json').relative_to(root)),
    verification_sha256=sha(home / 'host-verification.json'),
    GPU_used=False, HIP_compiled=False, GPU_numerics_verified=False,
    performance_measured=False, default_changed=False, future_grant=False), indent=2) + '\n')
print(json.dumps(dict(passed=True, state=report['state'], artifacts=len(inventory), links=links,
                      original_failure_retained=True, GPU_used=False, performance_measured=False)))
