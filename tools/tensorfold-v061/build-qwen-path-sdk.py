# SPDX-License-Identifier: MIT
"""Compile current C17 PLE/reserve path against immutable qualified numerical archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

CHANGES = {
    'lie_weights': ['src/weights.c', 'src/affine4.c'],
    'lie_cuda_qsa_contract': ['src/cuda_qsa_contract.c', 'src/cuda_qsa_score_contract.c'],
    'lie_cuda_attn_prep_contract': ['src/cuda_attn_prep_contract.c'],
    'lie_cuda_attention_contract': ['src/cuda_attention_contract.c'],
    'lie_io': ['src/io.c'],
    'lie_cuda_qwen_state_contract': ['src/cuda_qwen_state_contract.c'],
    'lie_cuda_qwen_state': ['src/cuda_qwen_state.c', 'src/cuda_qwen_cycle.c'],
    'lie_cuda_qwen_graph_contract': ['src/cuda_qwen_graph_contract.c'],
    'lie_cuda_qwen_graph': ['src/cuda_qwen_graph.c'],
    'lie_cuda_qwen_session': ['src/cuda_qwen_session.c'],
    'lie_generation': ['src/generation.c'],
    'lie_cuda_qwen_execution': ['src/cuda_qwen_execution.c'],
    'lie_cuda_qwen_cycle_contract': ['src/cuda_qwen_cycle_contract.c'],
    'lie_qwen_ple_weights': ['src/models/qwen_ple_weights.c'],
    'lie_read_ahead': ['src/read_ahead.c'],
    'lie_io_pool': ['src/io_pool.c'],
    'lie_row_gather': ['src/row_gather.c'],
    'lie_cache_extent': ['src/cache_extent.c'],
    'lie_qwen_ple_pipeline': ['src/models/qwen_ple_pipeline.c'],
}
NEW_FLAGS = {'lie_read_ahead': 'lie_io', 'lie_io_pool': 'lie_io',
             'lie_row_gather': 'lie_weights', 'lie_cache_extent': 'lie_cuda_qwen_state_contract',
             'lie_qwen_ple_pipeline': 'lie_qwen_ple_weights'}


def build(source, sdk, archive_base, output):
    output.mkdir(exist_ok=False)
    commands, members, compiled = [], {}, []
    old_source = sdk.parent/'source'

    def run(argv):
        code = subprocess.run(argv, cwd=output).returncode
        commands.append(dict(argv=argv, exit_code=code))
        (output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        if code:
            raise SystemExit(code)

    def compile_object(target, name):
        flags_target = NEW_FLAGS.get(target, target)
        fields = {}
        for line in (sdk/'CMakeFiles'/(flags_target+'.dir')/'flags.make').read_text().splitlines():
            if ' = ' in line:
                key, value = line.split(' = ', 1)
                fields[key] = value.replace(str(old_source), str(source))
        assert '-std=c17' in fields['C_FLAGS'], 'Expected frozen C17 flags'
        obj = output/'objects'/target/(Path(name).name+'.o')
        obj.parent.mkdir(parents=True, exist_ok=True)
        argv = ['/usr/bin/cc']+shlex.split(fields['C_DEFINES'])+shlex.split(fields['C_INCLUDES'])
        run(argv+shlex.split(fields['C_FLAGS'])+['-c', str(source/name), '-o', str(obj)])
        compiled.append(dict(target=target, source=name, object=str(obj)))
        return obj

    baseline = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in archive_base.glob('*.a')}
    assert len(baseline) == 82, 'Unexpected qualified archive inventory'
    for name in sorted(baseline):
        shutil.copyfile(archive_base/name, output/name)
    for target, paths in CHANGES.items():
        archive = output/('lib'+target+'.a')
        before = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines() if archive.exists() else []
        expected = list(before)
        replaced_names = {Path(path).name+'.o' for path in paths}
        retained = {name: hashlib.sha256(subprocess.check_output(['ar', 'p', str(archive), name])).hexdigest()
                    for name in before if name not in replaced_names}
        for path in paths:
            name = Path(path).name+'.o'
            assert before.count(name) == (0 if target in NEW_FLAGS else 1), (target, name)
            obj = compile_object(target, path)
            run(['ar', 'r', str(archive), str(obj)])
            if target in NEW_FLAGS:
                expected.append(name)
        after = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
        assert after == expected, target
        run(['ranlib', str(archive)])
        for name, expected_hash in retained.items():
            assert hashlib.sha256(subprocess.check_output(['ar', 'p', str(archive), name])).hexdigest() == expected_hash, (target, name)
        members[archive.name] = dict(before=before, after=after, preserved_member_sha256=retained)

    # Recompile the actual current benchmark. Reusing its predecessor object
    # would silently bypass the model-wide PLE pipeline and reserved constructors.
    bench = compile_object('synapse-lie-bench', 'tools/cuda-bench.c')

    def expanded(items):
        for item in items:
            if item.startswith('@'):
                yield from expanded(shlex.split((sdk/item[1:]).read_text()))
            else:
                yield item

    old = list(expanded(shlex.split((sdk/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
    indices = [i for i, item in enumerate(old) if item.startswith('lib') and item.endswith('.a')]
    assert indices, 'Missing frozen link inventory'
    included = {old[i] for i in indices}
    extras = sorted(p.name for p in output.glob('*.a') if p.name not in included)
    link, i, replaced = [], 0, 0
    while i < len(old):
        item = old[i]
        if item.startswith('-Wl,--dependency-file='):
            i += 1
            continue
        if item == '-o':
            link += ['-o', str(output/'synapse-lie-bench')]
            i += 2
            continue
        if i == indices[0]:
            link.append('-Wl,--start-group')
        if item.startswith('lib') and item.endswith('.a'):
            assert (output/item).is_file(), item
            link.append(str(output/item))
        elif item == 'CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':
            link.append(str(bench))
            replaced += 1
        elif item.startswith('CMakeFiles/') and item.endswith('.o'):
            assert (sdk/item).is_file(), item
            link.append(str(sdk/item))
        else:
            link.append(item)
        if i == indices[-1]:
            link += [str(output/item) for item in extras]+['-Wl,--end-group']
        i += 1
    assert replaced == 1, 'Expected one actual benchmark C17 object replacement'
    run(link)
    artifacts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()
                 if p.is_file() and (p.suffix == '.a' or p.name == 'synapse-lie-bench')}
    unchanged = sorted(n for n, h in baseline.items() if artifacts[n] == h)
    changed = sorted(n for n in baseline if n not in unchanged)
    assert changed == sorted('lib'+n+'.a' for n in CHANGES if n not in NEW_FLAGS)
    assert len(unchanged) == 68 and len(artifacts) == 88
    # Any numerical/CUDA object member outside the explicit C17 replacements
    # is preserved. No CUDA compilation or device-code link is performed.
    summary = dict(exit_code=0, compiled=compiled, compiled_c17_units=len(compiled),
                   changed_archives=changed, new_archives=sorted('lib'+n+'.a' for n in NEW_FLAGS),
                   unchanged_archives=unchanged, numerical_units_recompiled=0,
                   current_bench_object_replaced=True, linked_bench=True, gpu_model_forward=False)
    for name, value in [('artifacts.json', artifacts), ('members.json', members), ('summary.json', summary)]:
        (output/name).write_text(json.dumps(value, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'sdk', 'archive-base', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    summary = build(args.source, args.sdk, args.archive_base, args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != 'compiled'}, sort_keys=True), flush=True)
