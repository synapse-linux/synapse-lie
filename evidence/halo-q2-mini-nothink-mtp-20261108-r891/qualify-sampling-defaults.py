# SPDX-License-Identifier: MIT
"""Build actual parsers and an upstream CPU policy witness, without inference."""
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[1]
assert sys.argv[1:] in ([], ['--retry-outside-sandbox'])
B = H / ('sampling-defaults-cpu-build-retry' if sys.argv[1:] else 'sampling-defaults-cpu-build')
RECEIPT = R / ('evidence/q2-ar-prefill-recovery-20261019/'
    'r886-q8-weight-hint-normal-build-retry/'
    'lie-q8-weight-hint-normal-build-20261108-r886/workspace/build/build-receipt.json')
SOURCES = ['src/chat.c', 'src/chat_tools.c', 'src/responses.c', 'src/penalties.c',
    'src/dry.c', 'src/text.c', 'src/output_json.c', 'src/tool_arguments.c',
    'src/json_parse.c', 'src/binary64.c', 'src/core_input.c', 'src/worker_http.c']


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(R)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def run(name, argv):
    result = subprocess.run(argv, cwd=R, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=120)
    row = dict(name=name, argv=[str(x) for x in argv], actual_exit_code=result.returncode,
               stdout=result.stdout, stderr=result.stderr)
    (B / (name + '.json')).write_text(json.dumps(row, indent=2) + '\n')
    assert result.returncode == 0, (name, result.returncode, result.stderr[-3000:])
    return row


def verify_parser(rows):
    assert len(rows) == 24
    for api in ('chat', 'responses'):
        cases = {row['case']: row for row in rows if row['api'] == api}
        assert len(cases) == 12
        for name, row in cases.items():
            if name in ('negative_temperature', 'invalid_top_p', 'invalid_presence'):
                assert row['accepted'] is False and row['error'] == 'invalid_sampling'
                continue
            assert row['accepted'] is True and row['core_copy_exact'] is True
            expected = dict(temperature=0, top_p=1, top_k=0, min_p=0,
                            presence_penalty=0, seed=-1, presence_explicit=False, thinking_mode=0)
            if name in ('explicit_sampled', 'explicit_profile'):
                expected['temperature'] = .7
            if name == 'explicit_profile':
                expected.update(top_k=20, top_p=.8, presence_penalty=1.5, presence_explicit=True)
            if name in ('explicit_presence_zero', 'explicit_greedy'):
                expected['presence_explicit'] = True
            if name.startswith('thinking_off'):
                expected['thinking_mode'] = 1
            if name.startswith('thinking_on'):
                expected['thinking_mode'] = 2
            for key, value in expected.items():
                assert row[key] == value, (api, name, key, row[key], value)


def verify_reference(rows):
    cases = {row['case']: row for row in rows}
    assert len(cases) == 6
    for name, row in cases.items():
        expected = dict(temperature=1, top_p=.95, top_k=20, presence_penalty=0, seed=-1)
        if name == 'thinking_off_omitted':
            expected.update(temperature=.7, top_p=.8, presence_penalty=1.5)
        elif name == 'explicit_zero':
            expected.update(temperature=0, top_p=.8, presence_penalty=0)
        elif name in ('all_explicit_greedy', 'unknown_model'):
            expected.update(temperature=0, top_p=1, top_k=0, presence_penalty=0)
        for key, value in expected.items():
            assert math.isclose(row[key], value, abs_tol=1e-7), (name, key, row[key], value)


def main():
    assert all(os.environ.get(k) == '-1' for k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    B.mkdir(exist_ok=False)
    receipt = json.loads(RECEIPT.read_bytes())
    assert receipt['binaries']['server']['sha256'] == json.loads((H / 'window-plan.json').read_bytes())['server_sha256']
    pins = [pin(R / name) for name in SOURCES]
    assert all(row['sha256'] == receipt['source_sha256'][row['path']] for row in pins)
    pkg = shlex.split(run('json-c-flags', ['pkg-config', '--cflags', '--libs', 'json-c'])['stdout'])
    flags = ['-std=c17', '-D_GNU_SOURCE', '-DLIE_VISION=0', '-O1', '-g', '-UNDEBUG',
             '-ffunction-sections', '-fdata-sections', '-Iinclude', '-Isrc', '-Ithird_party/ryu']
    inputs = [str(H / 'sampling-defaults-witness.c'), *SOURCES]
    outputs = []
    for label, sanitizer in (('normal', []), ('sanitized', ['-fsanitize=address,undefined', '-fno-omit-frame-pointer'])):
        exe = B / ('parser-' + label)
        run('compile-parser-' + label, ['clang', *flags, *sanitizer, *inputs,
                                      '-Wl,--gc-sections', *pkg, '-lm', '-lcrypto', '-o', str(exe)])
        rows = [json.loads(line) for line in run('run-parser-' + label, [str(exe)])['stdout'].splitlines()]
        verify_parser(rows)
        outputs.append(rows)
    assert outputs[0] == outputs[1]
    root = R / '.deps/gufo-f783fedb'
    reference = B / 'reference-policy'
    run('compile-reference-policy', ['c++', '-std=c++20', '-O1', '-g', '-UNDEBUG',
        '-I' + str(root), str(H / 'reference-sampling-witness.cpp'), '-o', str(reference)])
    reference_rows = [json.loads(line) for line in run('run-reference-policy', [str(reference)])['stdout'].splitlines()]
    verify_reference(reference_rows)
    # Validate both comparators with deliberately wrong observations, rather
    # than accepting green exit codes or an empty comparison as a witness.
    refusals = []
    import copy
    for name, verifier, rows in (('parser', verify_parser, outputs[0]), ('reference', verify_reference, reference_rows)):
        for mutation in ('missing_case', 'wrong_temperature'):
            bad = copy.deepcopy(rows)
            if mutation == 'missing_case':
                bad.pop()
            else:
                bad[0]['temperature'] = .5
            try:
                verifier(bad)
            except AssertionError:
                refusals.append(name + ':' + mutation)
            else:
                raise AssertionError('Comparator accepted deliberately invalid observation')
    upstream = pin(root / 'src/core/text_sampling_defaults.hpp')
    result = dict(passed=True, scope='CPU parser/default-policy witness only',
        source=pin(Path(__file__)), parser_witness=pin(H / 'sampling-defaults-witness.c'),
        reference_witness=pin(H / 'reference-sampling-witness.cpp'),
        server_build_receipt=pin(RECEIPT), all12_parser_sources_match_actual_R886_inputs=True,
        parser_inputs=pins, original_reference_policy=upstream,
        parser_API_cases=24, normal_and_ASan_UBSan_observations_equal=True,
        reference_policy_cases=6, comparator_refusals=refusals,
        parsed_core_observations=outputs[0], upstream_CPU_policy_observations=reference_rows,
        actual_CTest=False, GPU_used=False, model_inference=False, live_server_modified=False,
        harness_modified=False, active_Mini_restarted=False, root_cause_isolated=False,
        actual_wire_sampling_inferred_from_client_source_not_observed=True,
        device_sampled_MTP_qualified_by_this_witness=False, future_grant=False)
    if sys.argv[1:]:
        failure = json.loads((H / 'sampling-defaults-cpu-build/run-parser-sanitized.json').read_bytes())
        assert failure['actual_exit_code'] == 1
        assert 'LeakSanitizer does not work under ptrace' in failure['stderr']
        result['retained_initial_failure'] = dict(
            source=pin(H / 'qualify-sampling-defaults-initial.py'),
            thermal=pin(H / 'sampling-defaults-cpu-thermal/result.json'),
            execution=pin(H / 'sampling-defaults-cpu-build/run-parser-sanitized.json'),
            reason='Sandbox ptrace prevented LeakSanitizer inspection; rerun outside sandbox without disabling checks or changing host settings',
            actual_exit_code=1)
    (H / 'sampling-defaults-qualification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, parser_API_cases=24, reference_policy_cases=6,
                         comparator_refusals=len(refusals), ASan_UBSan=True,
                         GPU_used=False, root_cause_isolated=False)), flush=True)


if __name__ == '__main__':
    main()
