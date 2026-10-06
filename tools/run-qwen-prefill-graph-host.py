# SPDX-License-Identifier: MIT
"""Source-bound selected original-prefill graph HOST controls; no GPU numerical forward."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prefill_contracts', ROOT/'tools/run-prefill-storage-host.py')
prefill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefill)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--san', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tree = ast.parse((ROOT/'tools/run-qwen-multi-graph-host.py').read_text())
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    node = next(n for n in method.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'sources' for t in n.targets))
    sources = sorted(set(prefill.direct_sources()+ast.literal_eval(node.value)+[
        'tools/run-qwen-prefill-graph-host.py', 'tests/qwen_model_fixture.c', 'tests/qwen_model_fixture.h',
        'include/lie/cuda_qwen_state.h', 'include/lie/cuda_qwen_cycle.h', 'src/cuda_qwen_state_internal.h',
        'src/cuda_qwen_cycle_internal.h', 'src/cuda_qwen_state_contract.c', 'src/cuda_qwen_cycle_contract.c']))
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    bodies, runtime = prefill.legacy_audit()
    records = []
    configs = [('san', 'gcc', 'Debug')] if args.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    targets = ['test-qwen-graph-owner', 'test-qwen-session-owner', 'test-attn-multi-composition', 'test-attn-multi',
               'test-row-tables', 'test-attn-layer', 'test-attn-block', 'test-prefill-storage', 'test-prefill-layer-storage']
    names = ['qwen-graph-owner-cpu', 'qwen-session-owner-cpu', 'attn-multi-composition-contract-cpu', 'attn-multi-contract-cpu',
             'row-tables-contract-cpu', 'attn-layer-contract-cpu', 'attn-block-contract-cpu', 'prefill-storage-contract-cpu',
             'prefill-layer-storage-contract-cpu']
    for name, compiler, kind in configs:
        build = ROOT/'build'/('qwen-prefill-graph-'+name+'-'+output.name)
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(ROOT), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler, '-DCMAKE_BUILD_TYPE='+kind,
             '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON']+(['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', *targets, '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-V', '-R', '^('+'|'.join(names)+')$']]
        for index, argv in enumerate(calls):
            with (output/(name+'-'+str(index)+'.log')).open('xb') as log:
                result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            records.append({'configuration': name, 'argv': argv, 'exit_code': result.returncode})
            print(name, index, result.returncode, flush=True)
            if result.returncode:
                break
        if records[-1]['exit_code']:
            break
    unchanged = all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
    proof = {'scope': 'HOST real C17 graph/arena/contracts with fake resident weights/cache/runtime; original-profile prefill entry selection and fault lifetimes only, no numerical model or CUDA execution',
             'commands': records, 'source_sha256': hashes, 'sources_unchanged': unchanged,
             'legacy_device_body_sha256': bodies, 'legacy_device_bodies_unchanged_from': '6d9544b',
             'legacy_runtime_sha256': runtime, 'legacy_runtime_unchanged_from': 'c0dd5eb',
             'focused_ctest_count': 9, 'exit_code': records[-1]['exit_code'] if unchanged else 125}
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('exit_code', 'sources_unchanged')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
