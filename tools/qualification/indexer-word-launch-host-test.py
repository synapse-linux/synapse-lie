# SPDX-License-Identifier: MIT
"""Compile real C17 launch ownership and exact enqueue bodies; never use a GPU."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, output):
    if any(os.environ.get(k) != '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')):
        raise ValueError('Host fixture requires masked device visibility')
    output.mkdir(parents=True, exist_ok=False)
    here = root/'tools/qualification'
    spec = importlib.util.spec_from_file_location('host_entries', here/'indexer-word-launch-hosts.py')
    hosts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hosts)
    raw, composition = hosts.compose(root)
    entry = output/'source-bound-hosts.inc'
    entry.write_bytes(raw)
    (output/'composition.json').write_text(json.dumps(composition, indent=2)+'\n')
    journal = []
    def command(label, argv):
        with (output/(label+'.stdout')).open('xb') as out, (output/(label+'.stderr')).open('xb') as err:
            result = subprocess.run(list(map(str, argv)), cwd=root, stdout=out, stderr=err,
                timeout=120, env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:abort_on_error=1',
                                 'UBSAN_OPTIONS': 'halt_on_error=1'})
        journal.append(dict(name=label, argv=list(map(str, argv)), actual_exit_code=result.returncode))
        (output/'commands.json').write_text(json.dumps(journal, indent=2)+'\n')
        if result.returncode:
            raise SystemExit(result.returncode)
    for mode in ('normal', 'sanitized'):
        common = ['-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-g', '-fno-fast-math',
                  '-ffp-contract=off', '-I'+str(root/'include'), '-I'+str(here)]
        flags = ['-O2'] if mode == 'normal' else ['-O1', '-fsanitize=address,undefined',
                  '-fno-omit-frame-pointer', '-fno-pie']
        objects = []
        for source in (here/'indexer-word-launch.c', root/'src/models/qwen_indexer_pair.c',
                       root/'src/models/qwen_indexer.c'):
            target = output/(mode+'-'+source.stem+'.o')
            command(mode+'-'+source.stem, ['gcc', '-std=c17', *common, *flags,
                '-MD', '-MF', str(target)+'.d', '-c', source, '-o', target])
            objects.append(target)
        target = output/('launch-'+mode)
        command(mode+'-link', ['g++', '-std=c++20', *common, *flags,
            '-DLIE_INDEXER_WORD_HOSTS="'+str(entry)+'"', '-pthread',
            '-MD', '-MF', str(target)+'.d', here/'test-indexer-word-launch.cpp',
            *objects, *(['-no-pie'] if mode == 'sanitized' else []), '-o', target])
        command(mode+'-run', [target])
        graph = output/('graph-'+mode)
        command(mode+'-graph-link', ['g++', '-std=c++20', *common, *flags,
            '-MD', '-MF', str(graph)+'.d', here/'test-indexer-word-graph.cpp',
            *objects, *(['-no-pie'] if mode == 'sanitized' else []), '-o', graph])
        command(mode+'-graph-run', [graph])
    dependencies = set()
    for file in output.glob('*.d'):
        text = file.read_text().replace('\\\n', '')
        for name in text.split(':', 1)[1].split():
            path = Path(name)
            path = path if path.is_absolute() else root/path
            dependencies.add(path.resolve())
    contract = {str(p): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(dependencies)}
    result = dict(passed=True, normal_exit=0, ASan_UBSan_LSan_exit=0,
        composition=composition, actual_commands=journal, compiler_dependencies=contract,
        device_visibility_masked=True, HIP_compiled=False, GPU_used=False,
        numerical_outputs_qualified=False, performance_measured=False, future_grant=False)
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, actual_commands=len(journal),
        dependency_files=len(contract), normal_exit=0, ASan_UBSan_LSan_exit=0,
        GPU_used=False, HIP_compiled=False)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    run(args.root.resolve(), args.output.resolve())
