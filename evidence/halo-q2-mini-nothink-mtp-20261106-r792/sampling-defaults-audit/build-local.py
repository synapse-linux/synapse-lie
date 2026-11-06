# SPDX-License-Identifier: MIT
"""Build/run real retained HTTP/preset policy code as a CPU diagnostic only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
R790 = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r790-mtp-matrix-views-normal-build-r2/lie-mtp-matrix-views-normal-build-20261106-r790'
WS = R790 / 'workspace'
UP = WS / '.deps/gufo-f783fedb'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert len(sys.argv) == 2 and sys.argv[1].isalnum()
    out = H / sys.argv[1]; out.mkdir(exist_ok=False)
    assert all(os.environ.get(k) == '-1' for k in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    strong = json.loads((R790 / 'strong-closure.json').read_bytes())
    c_sources = ['chat', 'sampling', 'chat_tools', 'penalties', 'dry', 'text',
                 'output_json', 'tool_arguments', 'json_parse', 'json_float',
                 'json_float_pinned', 'binary64']
    inputs = ['src/' + name + '.c' for name in c_sources] + [
        '.deps/gufo-f783fedb/src/core/sampling.cpp',
        '.deps/gufo-f783fedb/src/core/sampling.hpp',
        '.deps/gufo-f783fedb/src/core/text_sampling_defaults.hpp',
        '.deps/gufo-f783fedb/src/cli/serve/sampling_request.hpp']
    for name in inputs:
        assert sha(WS / name) == strong['artifact_hashes']['workspace/' + name], name
    for name in ['src/' + value + '.c' for value in c_sources]:
        assert sha(ROOT / name) == sha(WS / name), name
    records = []
    def run(label, argv):
        child = subprocess.run(list(map(str, argv)), capture_output=True, timeout=90, cwd=ROOT)
        (out / (label + '.stdout')).write_bytes(child.stdout)
        (out / (label + '.stderr')).write_bytes(child.stderr)
        records.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=child.returncode))
        (out / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
        assert child.returncode == 0, label
        return child.stdout
    # The eight identical-input controls are text-only. This switch avoids
    # pulling an unexercised image decoder into a CPU sampling-policy fixture.
    common = ['-O1', '-g', '-Wall', '-Wextra', '-ffunction-sections', '-fdata-sections',
              '-UNDEBUG', '-DLIE_VISION=0', '-DDOUBLE_IS_LITTLE_ENDIAN_IEEE754',
              '-I' + str(ROOT / 'src/json_float_shim'), '-I' + str(ROOT / 'third_party/ryu'), '-fno-strict-aliasing',
              '-fwrapv', '-fno-fast-math', '-ffp-contract=off', '-MMD']
    objects = []
    for name in c_sources:
        obj = out / (name + '.o')
        run('compile-' + name, ['cc', '-std=c17', '-D_POSIX_C_SOURCE=200809L', *common,
            '-I' + str(ROOT / 'include'), '-c', ROOT / ('src/' + name + '.c'), '-o', obj])
        objects.append(obj)
    dtoa = ROOT / 'third_party/cpython-f6650f9ad7-json-float/Python/dtoa.c'
    obj = out / 'original-json-dtoa.o'
    run('compile-original-json-dtoa', ['cc', '-std=c17', '-D_POSIX_C_SOURCE=200809L',
        *common, '-I' + str(ROOT / 'include'), '-c', dtoa, '-o', obj])
    objects.append(obj)
    run('inspect-chat-imports', ['nm', '-u', objects[0]])
    for name, file in [('probe-lie', H / 'probe-lie.c')]:
        obj = out / (name + '.o')
        run('compile-' + name, ['cc', '-std=c17', '-D_POSIX_C_SOURCE=200809L', *common,
            '-Werror', '-I' + str(ROOT / 'include'), '-c', file, '-o', obj])
        objects.append(obj)
    for name, file in [('reference-sampling', UP / 'src/core/sampling.cpp'),
                       ('probe-reference', H / 'probe-reference.cpp')]:
        obj = out / (name + '.o')
        run('compile-' + name, ['c++', '-std=c++20', *common, '-I' + str(UP), '-c', file, '-o', obj])
        objects.append(obj)
    exe = out / 'policy-probe'
    run('link', ['c++', '-Wl,--gc-sections', *objects, '-ljson-c', '-lm', '-o', exe])
    raw = run('run-policy-probe', [exe])
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 8 and sum(row['equal'] for row in rows) == 2
    assert all(row['CPU_only'] and not row['model_run'] for row in rows)
    dependencies = {}
    for depfile in out.glob('*.d'):
        for name in depfile.read_text().split(':', 1)[1].replace('\\\n', ' ').split():
            path = Path(name).resolve()
            assert path.is_file() and path.is_relative_to(ROOT)
            dependencies[str(path.relative_to(ROOT))] = sha(path)
            if path.is_relative_to(WS):
                relative = str(path.relative_to(R790))
                assert dependencies[str(path.relative_to(ROOT))] == strong['artifact_hashes'][relative]
    result = dict(passed=True, source_sha256=sha(Path(__file__)),
        source_identity={str((WS / n).relative_to(ROOT)): sha(WS / n) for n in inputs},
        probe_source_identity={p.name: sha(p) for p in [H / 'probe-lie.c', H / 'probe-reference.cpp']},
        executable_sha256=sha(exe), commands=records, rows=rows,
        actual_compiler_dependency_sha256=dependencies, text_only_fixture=True,
        actual_CMake_or_CTest_execution=False, actual_GPU_numerics=False,
        CPU_only=True, model_inference=False, active_test_or_harness_changed=False,
        model_cause_proven=False, performance_measured=False, future_grant=False)
    (out / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CPU_only=True, rows=8, equal=2, source_bound=True,
                         new_GPU_work=False, model_cause_proven=False)))


if __name__ == '__main__':
    main()
