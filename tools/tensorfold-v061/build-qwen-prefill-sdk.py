# SPDX-License-Identifier: MIT
"""Rebuild the current C17/storage and four numerical CUDA units with frozen SDK flags."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

CHANGES = {
    'lie_cache_storage': ['src/cache_storage.c'],
    'lie_cuda_qsa_contract': ['src/cuda_qsa_score_contract.c'],
    'lie_cuda_attention_contract': ['src/cuda_attention_contract.c'],
    'lie_cuda_attn_block_contract': ['src/cuda_attn_block_contract.c', 'src/cuda_attn_block_multi_storage_contract.c', 'src/cuda_attn_prefill_storage_contract.c'],
    'lie_cuda_attn_layer_contract': ['src/cuda_attn_layer_contract.c'],
    'lie_cuda_attn_multi_contract': ['src/cuda_attn_multi_contract.c'],
    'lie_cuda_qwen_graph_contract': ['src/cuda_qwen_graph_contract.c'],
    'lie_cuda_qwen_graph': ['src/cuda_qwen_graph.c'],
    'lie_cuda_attn_multi': ['src/cuda_attn_multi_storage.c'],
    'lie_cuda_attn_block': ['src/cuda_attn_block_multi_storage.c', 'src/cuda_attn_prefill_storage.c', 'kernels/cuda/attn_check.cu'],
    'lie_cuda_attn_layer': ['src/cuda_attn_layer_multi_storage.c', 'src/cuda_attn_layer_prefill_storage.c'],
    'lie_cuda_attn_prep': ['kernels/cuda/attn_prep.cu'],
    'lie_cuda_qsa': ['kernels/cuda/qsa_score.cu'],
    'lie_cuda_attention': ['kernels/cuda/attention.cu'],
}
FLAGS = {'lie_cache_storage': 'lie_cuda_qwen_state_contract',
         'lie_cuda_attn_multi_contract': 'lie_cuda_attn_block_contract',
         'lie_cuda_attn_multi': 'lie_cuda_attn_block'}
CUDA_FLAGS_SHA256 = {
    'lie_cuda_attn_block': '165e1cf047039c2025a26d649f3d1b9bcc267638e645aa2d5736980675cadf75',
    'lie_cuda_attn_prep': '2b8212e5acd3783168ddc03ad9a5c1291a6a1d96088409d3ad689adeed96058e',
    'lie_cuda_qsa': '39877ea2b600a8b9809ec7d4af04ff199f7e95b72d11ae7491f5b4bb11c9faf8',
    'lie_cuda_attention': 'c690e54f99dba4e18a7622d3de064838916d3c43deae59dd77377bababb0db9e',
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(source, sdk, archive_base, output):
    output.mkdir(exist_ok=False)
    commands, members, compiled = [], {}, []
    old_source = sdk.parent/'source'

    def run(argv):
        result = subprocess.run(argv, cwd=output)
        commands.append({'argv': argv, 'exit_code': result.returncode})
        (output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        if result.returncode:
            raise SystemExit(result.returncode)

    def compile_object(target, name):
        fields = {}
        flag_target = FLAGS.get(target, target)
        flag_file = sdk/'CMakeFiles'/(flag_target+'.dir')/'flags.make'
        for line in flag_file.read_text().splitlines():
            if ' = ' in line:
                key, value = line.split(' = ', 1)
                fields[key] = value.replace(str(old_source), str(source))
        lang = 'CUDA' if name.endswith('.cu') else 'C'
        includes = fields[lang+'_INCLUDES']
        if lang == 'CUDA':
            assert digest(flag_file) == CUDA_FLAGS_SHA256[target], 'Frozen numerical flags changed: '+target
            items = shlex.split(includes)
            assert len(items) == 2 and items[0] == '--options-file', includes
            includes = (sdk/items[1]).read_text().replace(str(old_source), str(source))
            # The qualified control/QSA targets do not set --fmad=false;
            # preserve their actual flags instead of changing numeric policy.
            assert 'compute_121' in fields['CUDA_FLAGS']
            if target in ('lie_cuda_attn_prep', 'lie_cuda_attention'):
                assert '--fmad=false' in fields['CUDA_FLAGS']
        else:
            assert '-std=c17' in fields['C_FLAGS'], 'Expected frozen C17 flags'
        obj = output/'objects'/target/(Path(name).name+'.o')
        obj.parent.mkdir(parents=True, exist_ok=True)
        argv = ['/usr/local/cuda/bin/nvcc' if lang == 'CUDA' else '/usr/bin/cc']
        argv += shlex.split(fields[lang+'_DEFINES'])+shlex.split(includes)+shlex.split(fields[lang+'_FLAGS'])
        run(argv+['-c', str(source/name), '-o', str(obj)])
        compiled.append({'target': target, 'source': name, 'language': lang, 'flags_target': flag_target,
                         'flags_file_sha256': digest(flag_file), 'object': str(obj)})
        return obj

    baseline = {p.name: digest(p) for p in archive_base.glob('*.a')}
    assert len(baseline) == 87, 'Unexpected qualified archive inventory'
    for name in sorted(baseline):
        shutil.copyfile(archive_base/name, output/name)
    for target, paths in CHANGES.items():
        archive = output/('lib'+target+'.a')
        before = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines() if archive.exists() else []
        expected = list(before)
        replaced = {Path(path).name+'.o' for path in paths}
        retained = {name: hashlib.sha256(subprocess.check_output(['ar', 'p', str(archive), name])).hexdigest()
                    for name in before if name not in replaced}
        for path in paths:
            name = Path(path).name+'.o'
            assert before.count(name) in (0, 1), (target, name)
            obj = compile_object(target, path)
            run(['ar', 'r', str(archive), str(obj)])
            if name not in before:
                expected.append(name)
        after = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
        assert after == expected, target
        run(['ranlib', str(archive)])
        for name, sha in retained.items():
            assert hashlib.sha256(subprocess.check_output(['ar', 'p', str(archive), name])).hexdigest() == sha, (target, name)
        members[archive.name] = {'before': before, 'after': after, 'preserved_member_sha256': retained}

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
    extras = sorted(p.name for p in output.glob('*.a') if p.name not in {old[i] for i in indices})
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
    assert replaced == 1, 'Expected actual benchmark C17 object replacement'
    run(link)
    artifacts = {p.name: digest(p) for p in output.iterdir() if p.is_file() and (p.suffix == '.a' or p.name == 'synapse-lie-bench')}
    unchanged = sorted(n for n, sha in baseline.items() if artifacts[n] == sha)
    changed = sorted(n for n in baseline if n not in unchanged)
    assert changed == sorted('lib'+n+'.a' for n in CHANGES if n != 'lie_cache_storage')
    assert len(unchanged) == 74 and len(artifacts) == 89
    summary = {'exit_code': 0, 'compiled': compiled, 'compiled_c17_units': sum(c['language'] == 'C' for c in compiled),
               'numerical_units_recompiled': sum(c['language'] == 'CUDA' for c in compiled),
               'changed_archives': changed, 'new_archives': ['liblie_cache_storage.a'], 'unchanged_archives': unchanged,
               'current_bench_object_replaced': True, 'linked_bench': True, 'gpu_model_forward': False}
    assert summary['compiled_c17_units'] == 16 and summary['numerical_units_recompiled'] == 4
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
