# SPDX-License-Identifier: MIT
"""Review exact retained STOP flow and run only the existing observer contract."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886'
WORK = BASE / 'workspace'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
assert sha(BASE / 'strong-closure.json') == '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
inventory = read(BASE / 'strong-closure.json')['artifact_hashes']
names = ['adapters/gufo.cpp', 'adapters/gufo_terminal_observer.hpp',
         'vendor-selected/src/models/qwen38_flash_next/engine.cpp',
         'vendor-selected/src/models/qwen38_flash_next/mtp_sampling.hpp',
         'src/models/qwen_session_control.c', 'src/request_sampler.c',
         'src/core_decode_publish.c', 'src/core_retire.c',
         'src/sequence_policy.c', 'tests/test_terminal_observer.cpp']
pins = {}
for name in names:
    path = WORK / name
    assert path.is_file() and not path.is_symlink() and path.stat().st_size < 512 * 1024
    pins[name] = sha(path)
    assert pins[name] == inventory['workspace/' + name]
witness = HERE / 'automatic-observe-1171.json'
assert sha(witness) == 'f956bddec4d801bb8c07bad165bffafa0fb62b0318657d7fb20c7908369d107d'
snapshot = read(witness)
assert snapshot['session_state'] == 'RUNNER-15'
assert snapshot['plan_sha256'] == '4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
completion = snapshot['live_core']['completions']['last']
assert completion['finish'] == 'stop' and completion['has_answer'] is False
assert type(completion['terminal_token']) is int and completion['terminal_token'] >= 0
assert completion['pending_close_bytes'] == 0 and completion['stop_string'] is False
out = HERE / 'terminal-stop-controls'
out.mkdir(exist_ok=False)
journal = []


def run(name, argv, env=None):
    with (out / (name + '.stdout')).open('xb') as so, (out / (name + '.stderr')).open('xb') as se:
        result = subprocess.run([str(x) for x in argv], stdout=so, stderr=se,
                                env=env, timeout=60)
    journal.append(dict(name=name, argv=[str(x) for x in argv], actual_exit_code=result.returncode))
    (out / 'commands.json').write_text(json.dumps(journal, indent=2) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)


for mode in ('normal', 'sanitized'):
    binary = out / mode
    flags = ['-std=c++20', '-O1', '-g', '-Wall', '-Wextra', '-Werror', '-UNDEBUG']
    if mode == 'sanitized':
        flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
    run(mode + '-compile', ['/usr/bin/c++', *flags, '-I' + str(WORK / 'adapters'),
                           WORK / 'tests/test_terminal_observer.cpp', '-o', binary])
    env = dict(os.environ)
    env['ASAN_OPTIONS'] = 'detect_leaks=1:halt_on_error=1'
    env['UBSAN_OPTIONS'] = 'halt_on_error=1:print_stacktrace=1'
    run(mode + '-run', [binary], env)
for name, pin in pins.items():
    assert sha(WORK / name) == pin
record = dict(schema='lie.original-mini-terminal-stop-source-review.v1', passed=True,
    at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=sha(Path(__file__)), retained_build_strong_sha256=sha(BASE / 'strong-closure.json'),
    retained_source_sha256=pins, commands=journal,
    existing_CPU_contract='tests/test_terminal_observer.cpp',
    existing_CPU_contract_modes=['normal', 'ASan+UBSan+LSan'],
    contract_scope='Terminal marker reset, session isolation and nested observer restoration only; no model/GPU forward',
    witness_source_sha256=sha(witness), witness_observed_at=snapshot['observed_at'],
    witness_finish=completion['finish'], witness_output_tokens=completion['output_tokens'],
    witness_reasoning_tokens=completion['reasoning_tokens'],
    terminal_token_available=True, terminal_token_value_exported=False,
    pending_close_bytes=completion['pending_close_bytes'],
    reasoning_open=completion['reasoning_open'], close_seen=completion['close_seen'],
    has_answer=completion['has_answer'], stop_string=completion['stop_string'],
    source_review=dict(anchor_stop_after_target_draw=True,
        greedy_stop_after_main_verification_item=True,
        sampled_stop_after_verified_or_residual_result=True,
        deterministic_stop_after_main_sample=True,
        observer_reset_each_decode_scope=True,
        completion_marker_read_only_after_sequence_stopped=True,
        context_capacity_stop_is_separate_source_branch=True),
    source_control_review_is_not_GPU_logit_validation=True,
    actual_runtime_branch_or_sampling_mode_proven=False,
    actual_cause_of_answerless_STOP_proven=False,
    raw_private_text_or_tokens_exported=False,
    current_suite_or_harness_or_server_changed=False,
    new_model_request=False, GPU_used=False, future_grant=False)
with (HERE / 'terminal-stop-source-review.json').open('x') as target:
    json.dump(record, target, indent=2)
    target.write('\n')
print(json.dumps(dict(passed=True, actual_commands=len(journal),
    existing_terminal_scope_contract_modes=2, all_retained_sources_exact=True,
    terminal_token_available=True, pending_close_bytes=0, GPU_used=False,
    actual_cause_proven=False)))
