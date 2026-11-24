# SPDX-License-Identifier: MIT
"""Real CPU entry checks and freestanding AMDGPU load-codegen checks, no GPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

Q = Path(__file__).resolve().parent
ROOT = Q.parents[1]
spec = importlib.util.spec_from_file_location('private_ssm_stream', Q / 'ssm-weight-stream-compose.py')
composer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(composer)


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []

    def run(name, argv, expected=0):
        result = subprocess.run([str(x) for x in argv], capture_output=True,
                                timeout=90, env=dict(os.environ,
                                ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
                                UBSAN_OPTIONS='halt_on_error=1'))
        (out / (name + '.stdout')).write_bytes(result.stdout)
        (out / (name + '.stderr')).write_bytes(result.stderr)
        records.append(dict(name=name, argv=[str(x) for x in argv],
                            actual_exit_code=result.returncode, expected_exit_code=expected))
        (out / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
        if result.returncode != expected:
            raise ValueError('Unexpected actual compiler/test status: ' + name)
        return result

    raw = composer.isolation.inputs()
    files, proof = composer.compose(*raw)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / 'composition.json').write_text(json.dumps(proof, indent=2) + '\n')
    original, _ = composer.isolation.compose(*raw)
    restored = files['ssm-weight-stream-body.inc'].decode()
    for old, new in reversed(composer.LOADS):
        restored = restored.replace(new, old, 1)
    assert restored.encode() == original['ssm-cu-mode-body.inc']
    bad_anchors = []
    for old, _ in composer.LOADS:
        broken = list(raw)
        broken[1] = broken[1].replace(old.encode(), b'changed_load_anchor', 1)
        try:
            composer.compose(*broken)
        except ValueError:
            bad_anchors.append(old)
        else:
            raise AssertionError('Accepted a changed load/address anchor')
    for index, old, replacement in [
            (1, composer.isolation.grid.BEFORE, 'changed_tile_owner'),
            (2, composer.isolation.KERNEL + '(', 'ChangedKernel('),
            (3, 'hipGetLastError()', 'changed_error()'),
            (3, 'if(!lie_qwen_ssm_lds_layout_plan(', 'if(!changed_plan(')]:
        broken = list(raw)
        assert broken[index].count(old.encode()) > 0
        broken[index] = broken[index].replace(old.encode(), replacement.encode(), 1)
        try:
            composer.compose(*broken)
        except (ValueError, AssertionError):
            bad_anchors.append(old)
        else:
            raise AssertionError('Accepted changed geometry/entry/error handling')

    generated = out / 'CLI-generated'
    cli = [sys.executable, '-B', Q / 'ssm-weight-stream-compose.py', generated]
    run('compose-CLI', cli)
    run('compose-CLI-identical-reconfigure', cli)
    for name, data in files.items():
        assert (generated / name).read_bytes() == data
    altered = generated / 'ssm-weight-stream-body.inc'
    altered.write_bytes(altered.read_bytes() + b'\n// Changed CPU refusal fixture\n')
    changed_digest = hashlib.sha256(altered.read_bytes()).hexdigest()
    result = run('compose-CLI-refuse-stale-source', cli, expected=1)
    assert b'Existing generated SSM source differs' in result.stderr
    assert hashlib.sha256(altered.read_bytes()).hexdigest() == changed_digest

    # Preserve the original recorder and C17 owner source; only private names
    # differ. There is no numerical CPU emulation and no fake model inference.
    for mode, extra in [('normal', []), ('sanitized',
            ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie'])]:
        objects = []
        for name in ['qwen_f16_projection', 'qwen_ssm_component']:
            target = out / (name + '-' + mode + '.o')
            run(name + '-' + mode, ['clang', '-std=c17', '-O1', '-UNDEBUG',
                '-Wall', '-Wextra', '-Werror', '-I' + str(ROOT / 'include'),
                *extra, '-c', ROOT / ('src/models/' + name + '.c'), '-o', target])
            objects.append(target)
        binary = out / ('entry-' + mode)
        run('entry-build-' + mode, ['clang++', '-std=c++20', '-O1', '-UNDEBUG',
            '-Wall', '-Wextra', '-Werror', '-I' + str(ROOT / 'include'),
            '-I' + str(out), *extra, *(['-no-pie'] if extra else []),
            out / 'test-entry.cpp', *objects, '-o', binary])
        run('entry-execute-' + mode, [binary])

    run('compiler-version', ['clang++', '--version'])
    target = ['clang++', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx1151',
              '-mno-wavefrontsize64', '-mno-cumode', '-nogpulib', '-ffreestanding', '-std=c++20',
              '-O3', '-I' + str(Q)]
    source = Q / 'ssm-weight-stream-compiler-probe.cpp'
    run('load-assembly', [*target, '-S', source, '-o', out / 'loads.s'])
    run('load-IR', [*target, '-S', '-emit-llvm', source, '-o', out / 'loads.ll'])
    asm = (out / 'loads.s').read_text()
    ir = (out / 'loads.ll').read_text()
    witnesses = []
    for family, instruction in [('scale', 'buffer_load_u16'),
                                ('codes', 'buffer_load_b128')]:
        arms = {}
        for arm, aux in [('native', 0), ('candidate', 2)]:
            name = 'ssm_stream_' + family + '_' + arm
            block = re.search(r'^' + name + r':.*?(?=^\.Lfunc_end\d+:)', asm, re.M | re.S)
            if not block:
                raise ValueError('Missing complete compiler function: ' + name)
            instructions = [line.strip().split(';')[0].strip()
                            for line in block.group().splitlines()
                            if re.match(r'^\s+[a-z][a-z0-9_]+\b', line)]
            loads = [line for line in instructions if line.startswith('buffer_load_')]
            assert len(loads) == 1 and loads[0].startswith(instruction + ' ')
            assert bool(re.search(r'\bslc\b', loads[0])) == bool(aux)
            assert not re.search(r'\b(?:glc|dlc)\b', loads[0])
            ir_function = re.search(r'^define [^\n]*@' + name + r'\(.*?^}', ir, re.M | re.S)
            assert ir_function and re.search(r'i32 ' + str(aux) + r'\)', ir_function.group())
            # Function-number prefixes are assembly-local symbol identities;
            # compare every actual instruction, preserving its block suffix.
            arms[arm] = [re.sub(r'\.LBB\d+_', '.LBB_', line) for line in instructions]
        assert arms['native'] == [re.sub(r'\s+slc\b', '', line)
                                   for line in arms['candidate']]
        witnesses.append(dict(family=family, native=arms['native'],
                              candidate=arms['candidate'], only_SLC_differs=True))
    for aux in [1, 4, 6]:
        result = run('refuse-aux-' + str(aux), [*target, '-fsyntax-only',
            '-DLIE_SSM_STREAM_TEST_AUX=' + str(aux), source], expected=1)
        assert b'Only native or SLC-only is admitted' in result.stderr
    result = run('refuse-other-target', [*target, '-mcpu=gfx1100',
                 '-fsyntax-only', source], expected=1)
    assert b'restricted to gfx1151' in result.stderr
    inputs = list(Q / n for n in ['ssm-weight-stream-compose.py',
        'ssm-weight-stream-loads.hpp', 'ssm-weight-stream-probe.hip',
        'ssm-weight-stream-compiler-probe.cpp', 'test-ssm-weight-stream.py',
        'ssm-cu-mode-compose.py', 'ssm-grid4-fixed-compose.py',
        'ssm_weight_stream/CMakeLists.txt'])
    summary = dict(passed=True, source_anchor_refusals=len(bad_anchors),
        command_count=len(records), actual_host_executions=2,
        ASan_UBSan_LSan_requested=True, load_instruction_witnesses=witnesses,
        helper_only_AMDGPU_codegen=True, complete_HIP_operator_compiled=False,
        CTest_executed=False, GPU_executed=False, performance_measured=False,
        normal_default_changed=False, composition=proof,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in inputs})
    (out / 'qualification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in
                     ('composition', 'source_sha256', 'load_instruction_witnesses')}))


if __name__ == '__main__':
    main()
