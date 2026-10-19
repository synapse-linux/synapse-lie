#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Configure-only target identity checks. No GPU, model, or target execution.

Retain actual exit codes and logs, including expected configuration refusals.
Run beneath the same thermal/child-process supervisor as other local checks.
"""
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / 'build/platform-contract'
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='run-', dir=base))
    results = []

    def check(name, options, expected=None):
        argv = ['cmake', '-S', str(ROOT), '-B', str(out / name), '-G', 'Ninja',
                '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=OFF',
                '-DLIE_GUFO_RUNTIME=OFF', '-DLIE_GUFO_HEADER_CHECK=OFF', *options]
        process = subprocess.run(argv, capture_output=True, text=True, timeout=45)
        output = process.stdout + process.stderr
        (out / (name + '.log')).write_text(output)
        diagnostic = ' '.join(output.split())
        passed = (process.returncode == 0 if expected is None else
                  process.returncode != 0 and expected in diagnostic)
        results.append({'case': name, 'argv': argv, 'exit_code': process.returncode,
                        'expected_refusal': expected, 'passed': passed})
        (out / 'result.json').write_text(json.dumps(results, indent=2) + '\n')
        if not passed:
            raise AssertionError(f'{name}: unexpected configuration result; see {out}')
        return out / name

    check('portable', ['-DLIE_TARGET_PLATFORM=portable'])
    host_tests = check('portable-tests-without-gufo', [
        '-DLIE_TARGET_PLATFORM=portable', '-DBUILD_TESTING=ON',
        '-DLIE_GUFO_STATE_ACCESS=OFF',
        '-DGUFO_SOURCE=' + str(out / 'absent-gufo-source')])
    registered = (host_tests / 'CTestTestfile.cmake').read_text()
    # Keep the owned lifecycle fixtures while upstream reader/catalogue
    # comparisons remain explicit opt-ins, even if a developer has Gufo locally.
    assert 'qwen-actual-parent-retained-construction' in registered
    assert 'shared-C17-Qwen-GLM-file-mapping-retirement' not in registered
    assert 'C17-qwen-reference-config-and-catalogue-compatibility' not in registered
    check('adapter-row-reader-without-access', [
        '-DLIE_GUFO_RUNTIME=ON', '-DLIE_GUFO_STATE_ACCESS=OFF'],
        'LIE_GUFO_STATE_ACCESS=ON')
    check('unknown-profile', ['-DLIE_TARGET_PLATFORM=unknown'], 'Unknown LIE_TARGET_PLATFORM')
    check('spark-hip', ['-DLIE_TARGET_PLATFORM=dgx-spark', '-DLIE_GUFO_RUNTIME=ON'],
          'DGX Spark cannot use the pinned gfx1151 Gufo HIP provider')
    check('spark-header', ['-DLIE_TARGET_PLATFORM=dgx-spark', '-DLIE_GUFO_HEADER_CHECK=ON'],
          'DGX Spark cannot use the pinned gfx1151 Gufo HIP provider')
    if platform.system() == 'Linux' and platform.machine() in ('x86_64', 'AMD64'):
        check('wrong-host', ['-DLIE_TARGET_PLATFORM=dgx-spark'],
              'The dgx-spark profile requires a Linux AArch64')
        # The processor label is deliberately false; the real compiler must win.
        toolchain = out / 'wrong-compiler.cmake'
        toolchain.write_text('set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_SYSTEM_PROCESSOR aarch64)\n')
        check('wrong-compiler', ['-DLIE_TARGET_PLATFORM=dgx-spark',
                                '-DCMAKE_TOOLCHAIN_FILE=' + str(toolchain)],
              'The selected compiler does not target AArch64 Linux LP64')
        check('hip-on-arm-target', ['-DLIE_GUFO_RUNTIME=ON',
                                   '-DCMAKE_TOOLCHAIN_FILE=' + str(toolchain)],
              'The pinned Gufo HIP runtime requires Linux x86-64/gfx1151')
    elif platform.system() == 'Linux' and platform.machine() in ('aarch64', 'arm64'):
        check('native-arm-core', ['-DLIE_TARGET_PLATFORM=dgx-spark'])
    print(f'{len(results)} configure checks passed; NOT INFERENCE; logs: {out}')


if __name__ == '__main__':
    main()
