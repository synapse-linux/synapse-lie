# SPDX-License-Identifier: MIT
"""Build only private integer diagnostic objects and run CPU lifetime checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-mask-union-diagnostic-r423'
commands = []


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(name, argv, timeout=300):
    with (H / (name + '.log')).open('xb') as output:
        result = subprocess.run([str(x) for x in argv], cwd=R, stdout=output,
                                stderr=subprocess.STDOUT, timeout=timeout)
    commands.append(dict(name=name, argv=[str(x) for x in argv], actual_exit_code=result.returncode))
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert result.returncode == 0, name


def main():
    global commands
    resume = sys.argv[1:] == ['--resume-unchanged-CTest']
    assert resume or not sys.argv[1:]
    assert B.exists() if resume else not B.exists()
    assert all(os.environ.get(k) == '-1' for k in
               ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    current = json.loads((H.parent / 'r421-indexer-query-reuse4-model256k/window-plan.json').read_text())
    for name, expected in current['scope_source_sha256'].items():
        assert sha(R / name) == expected, name
    if resume:
        commands = json.loads((H / 'commands.json').read_text())
        assert [c['actual_exit_code'] for c in commands] == [0, 0, 8]
        assert 'LeakSanitizer does not work under ptrace' in (H / 'CTest.log').read_text()
        assert subprocess.check_output(['ninja', '-C', str(B), '-n'], text=True).strip().endswith('ninja: no work to do.')
        unchanged = {n:sha(B/n) for n in ['attention_union_normal','attention_union_sanitized']}
        run('CTest-resume', ['ctest', '--test-dir', B, '--output-on-failure', '--verbose'], timeout=300)
        assert unchanged == {n:sha(B/n) for n in unchanged}
    else:
        run('configure', ['cmake', '-G', 'Ninja', '-S', R / 'tools/qualification/attention_mask_union',
            '-B', B, '-DCMAKE_BUILD_TYPE=RelWithDebInfo', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
            '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++', '-DCMAKE_HIP_ARCHITECTURES=gfx1151'])
        run('build', ['cmake', '--build', B, '--parallel', '2'])
        run('CTest', ['ctest', '--test-dir', B, '--output-on-failure', '--verbose'], timeout=300)
    sources = ['tools/qualification/attention-mask-union.h',
               'tools/qualification/attention-mask-union-plan.c',
               'tools/qualification/attention-mask-union.hip',
               'tools/qualification/test-attention-mask-union.c',
               'tools/qualification/attention_mask_union/CMakeLists.txt']
    for name, expected in current['scope_source_sha256'].items():
        assert sha(R / name) == expected, name
    result = dict(passed=True, GPU_used=False, model_inference=False,
        compiled_private_diagnostic=True, compiled_attention_variant=False,
        model_hook_implemented=False, actual_GPU_counter_launch_verified=False,
        CPU_CTests=2, ASan_UBSan_LSan=True, production_linkage=False,
        source_sha256={n:sha(R/n) for n in sources},
        compile_commands_sha256=sha(B/'compile_commands.json'),
        C17_owner=True, HIP_CXX_standard=20, target='gfx1151',
        initial_sandbox_LSan_failure_retained=resume, unchanged_test_binaries=resume,
        frozen_R421_sources_unchanged=21, build=str(B.relative_to(R)),
        next=['Audit the actual compiled counter resources and bindings.',
              'Prepare a complete GPU-counter oracle and opt-in original-model diagnostic hook.',
              'Only after R421 closure/decision freeze a separate counter qualification/model diagnostic scope.',
              'Treat synchronized diagnostic timings as non-performance; no attention/default change.'],
        future_grant=False, MTP_optimization_paused=True)
    (H / 'preparation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
