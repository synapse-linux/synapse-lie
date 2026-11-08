# SPDX-License-Identifier: MIT
"""Qualify private F32 stack preparation on the CPU; no GPU/model forward."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import qwen_original_f32_stacks as control


R = Path(__file__).resolve().parents[2]
BUILD_LABEL = 'lie-q8-weight-hint-normal-build-20261108-r886'
STRONG_SHA = '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
LOADER = 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/device_model.cpp'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as target:
        json.dump(value, target, indent=2)
        target.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collected-build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base, output = args.collected_build.resolve(), args.output.resolve()
    assert base.name == BUILD_LABEL and sha(base/'strong-closure.json') == STRONG_SHA
    receipt = json.loads((base/'strong-closure.json').read_bytes())
    assert receipt['passed'] is True and receipt['label'] == BUILD_LABEL
    workspace = base/'workspace'
    inputs = [LOADER, 'src/models/qwen_dense.c', 'src/models/qwen_blas.c']
    for name in inputs:
        assert sha(workspace/name) == receipt['artifact_hashes']['workspace/'+name], name
    parent = (workspace/LOADER).read_bytes()
    private = control.prepare(parent)
    assert control.digest(parent) == control.PARENT_SHA256
    rejected = 0
    for wrong in (b'not retained source', parent+b' ', private,
                  b'x'*(control.MAX_SOURCE_BYTES+1), parent.decode()):
        try:
            control.prepare(wrong)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError('Wrong or already changed source accepted')
    assert rejected == 5
    output.mkdir(parents=True, exist_ok=False)
    (output/'private-device-model.cpp').write_bytes(private)
    source = parent.decode()
    header = source[source.index('struct Uploader {'):source.index('  DeviceTensor Copy(')]
    template = R/'tests/reference/qwen_original_f32_stack_host.cpp.in'
    driver = template.read_text()
    for marker, namespace, code in (
        ('@PARENT_UPLOADER@', 'parent_loader', source),
        ('@ORIGINAL_F32_UPLOADER@', 'original_loader', private.decode())):
        assert driver.count(marker) == 1
        driver = driver.replace(marker, 'namespace '+namespace+' {\n'+header+control.stack(code)+'};\n}\n')
    generated = output/'stack-host.cpp'
    generated.write_text(driver)
    commands = []

    def run(name, argv):
        started = time.monotonic()
        with (output/(name+'.stdout')).open('xb') as out, (output/(name+'.stderr')).open('xb') as err:
            result = subprocess.run([str(x) for x in argv], cwd=R, stdout=out, stderr=err, timeout=90)
        commands.append(dict(name=name, argv=[str(x) for x in argv],
                             actual_exit_code=result.returncode, elapsed_seconds=time.monotonic()-started))
        (output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        if result.returncode:
            raise RuntimeError('CPU qualification command failed: '+name)

    runs = {}
    for mode in ('normal', 'sanitized'):
        instrumentation = ['-O1', '-g', '-fno-omit-frame-pointer', '-fsanitize=address,undefined'] if mode == 'sanitized' else ['-O2']
        objects = []
        for unit in ('qwen_dense', 'qwen_blas'):
            obj = output/(mode+'-'+unit+'.o')
            run(mode+'-'+unit, ['/usr/bin/cc', '-std=c17', *instrumentation,
                '-Wall', '-Wextra', '-Werror', '-I'+str(workspace/'include'), '-MMD',
                '-MF', str(obj)+'.d', '-c', workspace/'src/models'/(unit+'.c'), '-o', obj])
            objects.append(obj)
        executable = output/(mode+'-stack-host')
        run(mode+'-driver', ['/usr/bin/c++', '-std=c++20', *instrumentation,
            '-Wall', '-Wextra', '-Werror', '-I'+str(workspace/'include'), '-MMD',
            '-MF', output/(mode+'-driver.d'), generated, *objects, '-o', executable])
        run(mode+'-run', [executable])
        result = json.loads((output/(mode+'-run.stdout')).read_bytes())
        assert result['CPU_fixture_only'] is True and result['GPU_used'] is result['model_forward'] is False
        assert result['checks'] > 100 and result['live_allocations'] == 0
        runs[mode] = result
    assert runs['normal'] == runs['sanitized']
    dependency_pins = {}
    for dep in sorted(output.glob('*.d')):
        text = dep.read_text().replace('\\\n', ' ')
        for name in text.split(':', 1)[1].split():
            file = Path(name).resolve()
            if file == generated:
                continue
            assert file.is_relative_to(workspace), name
            relative = str(file.relative_to(base))
            digest = sha(file)
            assert receipt['artifact_hashes'][relative] == digest, relative
            dependency_pins[relative] = digest
    report = dict(schema='lie.original-F32-stack-host-qualification.v1',
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True,
        parent_build_label=BUILD_LABEL, parent_strong_sha256=STRONG_SHA,
        parent_source_sha256=control.digest(parent), private_source_sha256=control.digest(private),
        preparer_sha256=sha(Path(control.__file__)), driver_template_sha256=sha(template),
        qualification_source_sha256=sha(Path(__file__)), source_refusals=rejected,
        original_dependency_hashes=dependency_pins, runs=runs,
        callback_scope='Synthetic host resource/staging callbacks; not real GPU lifetime or asynchronous qualification',
        actual_C17_policy_sources=inputs[1:], actual_loader_method_extracted=True,
        raw_F32_and_Q8_payload_and_full_tail_checked=True, allocation_copy_tail_faults_checked=True,
        wrong_payload_and_tail_mutants_rejected=True, CPU_fixture_only=True,
        GPU_used=False, model_payload_read=False, model_forward=False,
        GPU_build_or_numerical_or_quality_or_performance_qualified=False,
        production_default_changed=False, active_Mini_changed=False, future_grant=False)
    save(output/'qualification.json', report)
    print(json.dumps(dict(passed=True, source_refusals=rejected, runs=runs,
                          CPU_fixture_only=True, GPU_used=False, production_default_changed=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
