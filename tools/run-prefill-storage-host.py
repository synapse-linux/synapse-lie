# SPDX-License-Identifier: MIT
"""Source-bound original prefill/cache-prefix HOST qualification; no CUDA execution."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('composition_audit', ROOT/'tools/run-multi-storage-composition-host.py')
audit_helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_helper)


def direct_sources():
    tree = ast.parse((ROOT/'tools/run-multi-storage-composition-host.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    prior = next(n for n in main.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'sources' for t in n.targets))
    names = ast.literal_eval(prior.value)+[
        'include/lie/cuda_attention.h', 'include/lie/cuda_cache_extent.h', 'include/lie/cuda_attn_prep.h',
        'include/lie/cuda_qsa.h', 'include/lie/cuda_qmm.h', 'include/lie/cuda_hc.h',
        'include/lie/cuda_moe.h', 'include/lie/cuda_experts.h', 'src/cuda_attention_contract.c',
        'src/cuda_attn_prep_contract.c', 'src/cuda_qsa_contract.c', 'src/cuda_qmm_contract.c',
        'src/cuda_hc_contract.c', 'src/cuda_hc_prompt_contract.c', 'src/cuda_moe_contract.c',
        'src/cuda_expert_contract.c', 'include/lie/cuda_hc_prompt.h', 'include/lie/cuda_hc_write_norm.h',
        'src/cuda_hc_write_norm_contract.c', 'src/cuda_attn_prefill_storage_contract.c', 'src/cuda_attn_prefill_storage.c',
        'src/cuda_attn_layer_prefill_storage.c', 'kernels/cuda/attn_check.cu', 'tests/test_attention.c',
        'tests/prefill_storage_fixture.h', 'tests/test_prefill_storage.c', 'tests/test_prefill_layer_storage.c',
        'tools/check-prefill-storage-original.py', 'tools/run-prefill-storage-host.py']
    return sorted(set(names))


def legacy_audit():
    bodies, runtime = {}, {}
    for path, names in [('kernels/cuda/attn_prep.cu', ('prep_row', 'prep', 'prep_multi')),
                        ('kernels/cuda/qsa_score.cu', ('pool_block', 'pool', 'pool_multi', 'scores')),
                        ('kernels/cuda/attention.cu', ('chunk_row', 'plan', 'chunks', 'merge', 'chunks_multi', 'merge_multi', 'plan_multi', 'gate')),
                        ('kernels/cuda/attn_check.cu', ('tile_control', 'check'))]:
        before = subprocess.run(['git', 'show', '6d9544b:'+path], cwd=ROOT, capture_output=True)
        assert before.returncode == 0, path
        current = (ROOT/path).read_bytes()
        for name in names:
            old = audit_helper.body(before.stdout, name)
            assert audit_helper.body(current, name) == old, (path, name)
            bodies[path+':'+name] = hashlib.sha256(old).hexdigest()
    for path in ('src/cuda_attn_block.c', 'src/cuda_attn_layer.c', 'src/cuda_attn_block_multi.c',
                 'src/cuda_attn_layer_multi.c', 'src/cuda_attn_multi.c'):
        before = subprocess.run(['git', 'show', 'c0dd5eb:'+path], cwd=ROOT, capture_output=True)
        assert before.returncode == 0 and before.stdout == (ROOT/path).read_bytes(), path
        runtime[path] = hashlib.sha256(before.stdout).hexdigest()
    return bodies, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--san', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    proof = {'scope': 'HOST actual-cache text prefill block/deferred-layer used prefixes, unchanged-original window/call oracle and fail-stop lifetimes; new CUDA source is uncompiled and model-unselected',
             'commands': [], 'errors': [], 'sources_unchanged': False, 'exit_code': 1}
    try:
        hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in direct_sources()}
        proof['source_sha256'] = hashes
        bodies, runtime = legacy_audit()
        proof.update(legacy_device_body_sha256=bodies, legacy_device_bodies_unchanged_from='6d9544b',
                     legacy_runtime_sha256=runtime, legacy_runtime_unchanged_from='c0dd5eb')
        configs = [('san', 'gcc', 'Debug')] if args.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
        targets = ['test-prefill-storage', 'test-prefill-layer-storage', 'test-attention',
                   'test-attn-multi-storage-composition', 'test-attn-block', 'test-attn-layer',
                   'test-attn-multi-storage', 'test-attn-multi', 'test-attn-multi-composition',
                   'test-qsa-storage', 'test-qsa-score']
        tests = ['prefill-storage-contract-cpu', 'prefill-layer-storage-contract-cpu', 'attention-contract-cpu',
                 'attn-multi-storage-composition-contract-cpu', 'attn-block-contract-cpu', 'attn-layer-contract-cpu',
                 'attn-multi-storage-contract-cpu', 'attn-multi-contract-cpu', 'attn-multi-composition-contract-cpu',
                 'qsa-storage-contract-cpu', 'qsa-score-contract-cpu']
        proof['focused_ctest_count'] = len(tests)
        for name, compiler, kind in configs:
            build = ROOT/'build'/('prefill-storage-'+name+'-'+output.name)
            env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
            if args.san:
                env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
            calls = [
                ['cmake', '-S', str(ROOT), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler,
                 '-DCMAKE_BUILD_TYPE='+kind, '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON']+(['-DLIE_SANITIZERS=ON'] if args.san else []),
                ['cmake', '--build', str(build), '--target', *targets, '-j', '4'],
                ['ctest', '--test-dir', str(build), '--output-on-failure', '-V', '-R', '^('+'|'.join(tests)+')$']]
            oracles = [('prefill-block', 'tools/check-prefill-storage-original.py', 'test-prefill-storage'),
                       ('prefill-layer', 'tools/check-prefill-storage-original.py', 'test-prefill-layer-storage'),
                       ('multi-composition', 'tools/check-multi-storage-original.py', 'test-attn-multi-storage-composition'),
                       ('multi', 'tools/check-multi-storage-original.py', 'test-attn-multi-storage'),
                       ('qsa', 'tools/check-qsa-storage-original.py', 'test-qsa-storage')]
            calls += [['python3', '-B', str(ROOT/script), '--binary', str(build/binary),
                       '--output', str(output/(name+'-'+label+'-original'))] for label, script, binary in oracles]
            for index, argv in enumerate(calls):
                with (output/(name+'-'+str(index)+'.log')).open('xb') as log:
                    result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                proof['commands'].append({'configuration': name, 'argv': argv, 'exit_code': result.returncode})
                print(name, index, result.returncode, flush=True)
                if result.returncode:
                    raise RuntimeError('Command failed: '+str(result.returncode))
        proof['sources_unchanged'] = all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
        proof['exit_code'] = 0 if proof['sources_unchanged'] else 125
    except BaseException as error:
        proof['errors'].append(repr(error))
        if proof['commands'] and proof['commands'][-1]['exit_code']:
            proof['exit_code'] = proof['commands'][-1]['exit_code']
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('exit_code', 'sources_unchanged', 'errors')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
