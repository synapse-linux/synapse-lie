# SPDX-License-Identifier: MIT
"""Qualify C17 dynamic cache/pool/graph ownership; HOST controls, no GPU forward."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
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
    parser.add_argument('--integration', action='store_true', help='Include whole-request controller and selected dynamic bench/session controls')
    parser.add_argument('--pre-moe', action='store_true', help='Include original pre-MoE boundaries and cohort linear-cycle controls')
    parser.add_argument('--buffers', action='store_true', help='Include complete original window tensor geometry and real shared allocator ownership')
    parser.add_argument('--gdn-fields', action='store_true', help='Focus on separate complete GDN field loans and existing dependent owners')
    parser.add_argument('--gdn-factory', action='store_true', help='Qualify original shared Scratch, native exact-row Y factory and dependent owners')
    parser.add_argument('--slots', action='store_true', help='Add original physical State and complete five-slot startup ownership')
    args = parser.parse_args()
    if (args.gdn_fields or args.gdn_factory) and (args.integration or args.pre_moe or args.buffers or (args.gdn_fields and args.gdn_factory)):
        parser.error('--gdn-fields and --gdn-factory are separate focused campaigns')
    if args.slots and not args.gdn_factory:
        parser.error('--slots requires --gdn-factory')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tree = ast.parse((ROOT/'tools/run-qwen-multi-graph-host.py').read_text())
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    node = next(n for n in method.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'sources' for t in n.targets))
    sources = sorted(set(prefill.direct_sources()+ast.literal_eval(node.value)+[
        'tools/run-dynamic-cache-host.py', 'tools/run-prefill-storage-host.py',
        'tests/qwen_model_fixture.c', 'tests/qwen_model_fixture.h', 'tests/test_cache_pool.c',
        'tests/test_cuda_qwen_state.c', 'tests/cuda_state_stub/cuda_runtime_api.h', 'tests/cuda_state_cycle_stubs.c',
        'include/lie/cache_pool.h', 'include/lie/cache_storage.h', 'include/lie/cache_extent.h',
        'src/cache_pool.c', 'src/cache_storage.c', 'src/cache_extent.c',
        'tests/test_cache_storage.c', 'tests/test_cache_extent.c',
        'include/lie/cuda_qwen_state.h', 'include/lie/cuda_qwen_cycle.h', 'src/cuda_qwen_state.c',
        'src/cuda_qwen_state_internal.h', 'src/cuda_qwen_cycle_internal.h', 'src/cuda_qwen_cycle.c',
        'src/cuda_qwen_state_contract.c', 'src/cuda_qwen_cycle_contract.c',
        'tests/test_ple_pipeline.c', 'src/cuda_qwen_execution.c', 'src/generation.c',
        'include/lie/generation.h', 'include/lie/cuda_qwen_execution.h', 'include/lie/cuda_qwen_session.h',
        'src/cuda_qwen_session.c', 'tests/cuda_session_stub/runtime.c', 'tests/cuda_session_stub/cuda_runtime_api.h',
        'tests/test_generation.c', 'tests/test_cuda_generation.c', 'tests/test_cuda_bench.c', 'tools/cuda-bench.c',
        'tools/check-dynamic-admission-original.py', 'third_party/tensorfold-v061-path/manifest.json',
        'tools/check-auxiliary-cache-original.py', 'tools/check-cache-storage-original.py',
        'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/state.py',
        'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/kvcache.py',
        'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/multi.py',
        'src/cuda_gdn_cycle.c', 'src/cuda_gdn_cycle_contract.c', 'src/cuda_gdn_round.c']))
    sources = sorted(set(sources+[
        'include/lie/cuda_memory.h', 'src/cuda_memory_internal.h',
        'src/cuda_memory_contract.c', 'src/cuda_memory.c',
        'include/lie/cuda_qwen_weights.h', 'src/cuda_qwen_weights.c',
        'tests/test_cuda_weight_owner.c', 'tests/cuda_weight_stub/cuda_runtime_api.h',
        'tests/cuda_graph_stub/cuda_runtime_api.h',
        'include/lie/memory_live.h', 'include/lie/cuda_memory_live.h',
        'src/memory_live.c', 'src/memory_live_linux.c', 'src/cuda_memory_live.c',
        'tests/test_memory_live.c', 'tests/test_cuda_memory_live.c', 'tools/check-memory-live-original.py',
        'third_party/tensorfold-v061-path/src/tensorfold/cuda/capacity.py',
        'third_party/tensorfold-v061-path/src/tensorfold/cuda/memory_gate.py']))
    sources += sorted(str(p.relative_to(ROOT)) for p in (ROOT/'third_party/pytorch-9186a08b2c-caching').iterdir() if p.is_file())
    if args.pre_moe:
        sources = sorted(set(sources+[
            'include/lie/cuda_pre_moe.h', 'include/lie/cuda_linear_cycle.h',
            'src/cuda_linear_cycle.c', 'src/cuda_linear_cycle_contract.c',
            'src/cuda_linear_cycle_internal.h', 'src/cuda_linear_layer.c',
            'src/cuda_linear_contract.c', 'src/cuda_linear_internal.h',
            'src/cuda_gdn_internal.h', 'src/cuda_output_projection.h',
            'kernels/cuda/linear_cycle_check.cu', 'tests/test_linear_cycle.c',
            'tests/test_linear_layer.c', 'tests/test_gdn_cycle.c',
            'tests/cuda_gdn_cycle_stub/cuda_runtime_api.h',
            'tests/test_attn_multi_storage_composition.c',
            'include/lie/cuda_copy.h', 'include/lie/cuda_moe_mixed.h',
            'src/cuda_qwen_graph_copy_contract.c', 'kernels/cuda/qwen_graph_copy.cu',
            'src/cuda_moe_mixed.c', 'src/cuda_moe_mixed_contract.c', 'src/cuda_moe_mixed_internal.h',
            'src/cuda_moe.c', 'src/cuda_moe_internal.h', 'src/cuda_moe_contract.c',
            'tests/test_moe_mixed.c', 'tools/check-moe-mixed-original.py',
            'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py',
            'third_party/tensorfold-v061-path/src/tensorfold/cuda/moe.py',
            'third_party/tensorfold-v061-path/src/tensorfold/cuda/experts.py']))
    if args.buffers or args.gdn_factory:
        sources = sorted(set(sources+[
            'include/lie/cuda_qwen_buffers.h', 'src/cuda_qwen_buffers_internal.h',
            'src/cuda_qwen_buffers_contract.c', 'src/cuda_qwen_buffers.c',
            'kernels/cuda/qwen_buffer_windows.cu', 'tests/test_qwen_buffers.c',
            'tests/cuda_buffers_stub/cuda_runtime_api.h', 'tools/check-qwen-buffers-original.py',
            'tests/fixtures/qwen-mlx-config.json', 'src/models/qwen_mlx_config.c',
            'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/attention.py',
            'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/gdn.py']))
    if args.gdn_fields or args.gdn_factory:
        sources = sorted(set(sources+[
            'include/lie/cuda_gdn_cycle.h', 'src/cuda_gdn_cycle_internal.h',
            'include/lie/cuda_gdn_pending.h', 'src/cuda_gdn_pending.c',
            'include/lie/pending_rows.h', 'src/pending_rows.c',
            'tests/test_gdn_cycle.c', 'tests/cuda_gdn_cycle_stub/cuda_runtime_api.h',
            'tests/test_gdn_pending.c', 'tests/test_pending_rows.c',
            'tests/test_gdn_io_round.c', 'tests/test_gdn_tables.c',
            'tests/test_linear_cycle.c', 'src/cuda_linear_cycle.c',
            'src/cuda_linear_cycle_contract.c', 'src/cuda_linear_cycle_internal.h']))
    if args.gdn_factory:
        sources = sorted(set(sources+[
            'src/cuda_gdn_factory_internal.h', 'src/cuda_gdn_io_contract.c', 'src/cuda_gdn_tree_contract.c',
            'include/lie/cuda_gdn_round.h', 'include/lie/cuda_gdn_io.h', 'include/lie/cuda_gdn_tree.h',
            'include/lie/cuda_qwen_gdn.h', 'src/cuda_qwen_gdn.c', 'src/cuda_qwen_gdn_contract.c',
            'src/cuda_qwen_gdn_internal.h', 'tests/test_qwen_gdn.c', 'tests/test_gdn_tree_contract.c',
            'tools/check-qwen-gdn-original.py',
            'tools/check-gdn-round-original.py', 'tools/tensorfold-v061/check-gdn-tables.py',
            'include/lie/cuda_window_shift.h', 'src/cuda_window_shift_contract.c', 'tests/test_window_shift.c',
            'third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn.py',
            'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/gdn_multi.py',
            'third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn.cpp']))
        sources += sorted(str(p.relative_to(ROOT)) for p in (ROOT/'third_party/pytorch-9186a08b2c-host-cache').iterdir() if p.is_file())
        sources = sorted(set(sources))
    if args.slots:
        sources = sorted(set(sources+[
            'include/lie/cuda_qwen_slots.h', 'src/cuda_qwen_slots_internal.h', 'src/cuda_qwen_slots_contract.c',
            'src/cuda_qwen_slots.c', 'tests/test_qwen_slots.c', 'tools/check-qwen-slots-original.py',
            'README.md', 'docs/PROGRESS.md', 'docs/ABI.md', 'docs/STATE.md', 'docs/METRICS.md',
            'docs/ALGORITHM-PARITY.md', 'docs/CUDA-QWEN-SLOTS.md', 'docs/CUDA-QWEN-GDN.md',
            'docs/CUDA-QWEN-STATE.md', 'docs/COORDINATION.md',
            'tools/check-qwen-buffers-original.py',
            'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/ngram.py',
            'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/kvcache.py']))
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    if args.pre_moe or args.buffers or args.gdn_fields or args.gdn_factory:
        for name in sources:
            snapshot = output/'source-snapshot'/name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT/name).read_bytes())
    bodies, runtime = prefill.legacy_audit()
    records = []
    qualified_artifacts = {}
    configs = [('san', 'gcc', 'Debug')] if args.san else [('debug', 'gcc', 'Debug'), ('release', 'clang', 'Release')]
    targets = ['lie_core', 'test-cuda-weight-owner', 'test-cache-pool', 'test-cache-extent', 'test-cache-storage', 'test-cuda-state-owner',
               'test-qwen-graph-owner', 'test-qwen-session-owner', 'test-ple-pipeline', 'test-attn-multi-composition',
               'test-attn-multi', 'test-row-tables', 'test-prefill-storage', 'test-prefill-layer-storage']
    names = ['cuda-weight-owner-cpu-fixture', 'cache-pool-owner-cpu', 'cache-extent-contract-cpu', 'cache-storage-owner-cpu', 'cuda-state-owner-cpu',
             'qwen-graph-owner-cpu', 'qwen-session-owner-cpu', 'ple-pipeline-owner-cpu', 'attn-multi-composition-contract-cpu',
             'attn-multi-contract-cpu', 'row-tables-contract-cpu', 'prefill-storage-contract-cpu', 'prefill-layer-storage-contract-cpu']
    targets += ['test-memory-live', 'test-cuda-memory-live']
    names += ['memory-live-contract-cpu', 'cuda-memory-live-owner-cpu', 'memory-live-original-cpu']
    if args.pre_moe:
        targets += ['test-linear-cycle', 'test-linear-layer', 'test-attn-multi-storage-composition', 'test-moe-mixed']
        names += ['linear-cycle-owner-cpu', 'linear-layer-contract-cpu', 'attn-multi-storage-composition-contract-cpu', 'moe-mixed-contract-cpu', 'moe-mixed-original-cpu']
    if args.integration:
        targets += ['test-generation', 'test-cuda-bench-owner', 'test-cuda-generation-owner']
        names += ['reactive-generation-cpu', 'cuda-bench-owner-cpu', 'cuda-generation-owner-cpu']
    if args.buffers:
        targets += ['test-qwen-buffers']
        names += ['qwen-buffers-owner-cpu', 'qwen-buffers-original-cpu']
    if args.gdn_fields or args.gdn_factory:
        targets = ['test-pending-rows', 'test-gdn-pending', 'test-gdn-cycle', 'test-linear-cycle',
                   'test-cuda-state-owner', 'test-qwen-graph-owner', 'test-qwen-session-owner',
                   'test-gdn-io-round', 'test-gdn-tables']
        names = ['pending-rows-owner-cpu', 'gdn-pending-owner-cpu', 'gdn-cycle-owner-cpu',
                 'gdn-cycle-fields-owner-cpu', 'linear-cycle-owner-cpu', 'cuda-state-owner-cpu',
                 'qwen-graph-owner-cpu', 'qwen-session-owner-cpu', 'gdn-io-round-contract-cpu',
                 'gdn-tables-contract-cpu']
    if args.gdn_factory:
        targets += ['test-gdn-tree-contract', 'test-qwen-gdn', 'test-qwen-buffers', 'test-window-shift']
        names += ['gdn-cycle-factory-owner-cpu', 'linear-cycle-factory-owner-cpu',
                  'gdn-tree-contract-cpu', 'qwen-gdn-owner-cpu', 'qwen-gdn-original-cpu',
                  'qwen-buffers-owner-cpu', 'window-shift-contract-cpu', 'gdn-round-original-cpu']
    if args.slots:
        targets += ['test-qwen-slots', 'test-cache-storage']
        names += ['qwen-slots-owner-cpu', 'qwen-slots-original-cpu', 'cache-storage-owner-cpu']
    for name, compiler, kind in configs:
        build = ROOT/'build'/('dynamic-cache-'+name+'-'+output.name)
        if build.exists():
            raise RuntimeError('Preserve existing build campaign: '+str(build))
        env = dict(os.environ, LC_ALL='C', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        env.pop('TENSORFOLD_MEMORY_RESERVE_GIB', None)
        if args.san:
            env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        calls = [
            ['cmake', '-S', str(ROOT), '-B', str(build), '-DCMAKE_C_COMPILER='+compiler, '-DCMAKE_BUILD_TYPE='+kind,
             '-DLIE_CORE_ONLY=ON', '-DBUILD_TESTING=ON']+(['-DLIE_SANITIZERS=ON'] if args.san else []),
            ['cmake', '--build', str(build), '--target', *targets, '-j', '4'],
            ['ctest', '--test-dir', str(build), '--output-on-failure', '-V', '-R', '^('+'|'.join(names)+')$'],
            ['python3', '-B', str(ROOT/'tools/check-memory-live-original.py'), '--binary', str(build/'test-memory-live'),
             '--source-root', str(ROOT), '--output', str(output/(name+'-live-original'))]]
        if args.gdn_fields or args.gdn_factory:
            calls = calls[:3]
        if args.gdn_factory:
            calls += [['python3', '-B', str(ROOT/'tools/check-qwen-gdn-original.py'), '--binary', str(build/'test-qwen-gdn'),
                       '--source-root', str(ROOT), '--output', str(output/(name+'-scratch-original'))],
                      ['python3', '-B', str(ROOT/'tools/check-gdn-round-original.py'), '--binary', str(build/'test-qwen-gdn'),
                       '--source-root', str(ROOT), '--output', str(output/(name+'-round-original'))]]
        if args.slots:
            calls += [['python3', '-B', str(ROOT/'tools/check-qwen-slots-original.py'), '--binary', str(build/'test-qwen-slots'),
                       '--source-root', str(ROOT), '--output', str(output/(name+'-slots-original'))]]
        if args.integration:
            calls += [['python3', '-B', str(ROOT/'tools/check-dynamic-admission-original.py'), '--binary',
                       str(build/'test-ple-pipeline'), '--output', str(output/(name+'-original'))],
                      ['python3', '-B', str(ROOT/'tools/check-auxiliary-cache-original.py'), '--binary',
                       str(build/'test-cache-storage'), '--output', str(output/(name+'-auxiliary'))]]
        if args.pre_moe:
            calls += [['python3', '-B', str(ROOT/'tools/check-moe-mixed-original.py'), '--binary', str(build/'test-moe-mixed'),
                       '--source-root', str(ROOT), '--output', str(output/(name+'-mixed-original'))]]
        if args.buffers:
            calls += [['python3', '-B', str(ROOT/'tools/check-qwen-buffers-original.py'), '--binary', str(build/'test-qwen-buffers'),
                       '--source-root', str(ROOT), '--output', str(output/(name+'-buffers-original'))]]
        for index, argv in enumerate(calls):
            with (output/(name+'-'+str(index)+'.log')).open('xb') as log:
                result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            records.append({'configuration': name, 'argv': argv, 'exit_code': result.returncode})
            print(name, index, result.returncode, flush=True)
            if result.returncode:
                break
        if records[-1]['exit_code']:
            break
        if args.gdn_factory:
            artifacts = sorted(set([build/t for t in targets if (build/t).is_file()] +
                                   [p for p in build.rglob('*') if p.is_file() and p.suffix in ('.a', '.o')]))
            for artifact in artifacts:
                preserved = output/'qualified-artifacts'/name/artifact.relative_to(build)
                preserved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(artifact, preserved)
                expected = hashlib.sha256(artifact.read_bytes()).hexdigest()
                actual = hashlib.sha256(preserved.read_bytes()).hexdigest()
                assert actual == expected
                qualified_artifacts[str(preserved.relative_to(ROOT))] = actual
    unchanged = all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
    ctest_counts = {}
    for c in records:
        if c['argv'][0] == 'ctest' and c['exit_code'] == 0:
            text = (output/(c['configuration']+'-2.log')).read_text()
            match = re.search(r'100% tests passed.*?\b(?:out of|of) (\d+)', text)
            ctest_counts[c['configuration']] = int(match.group(1)) if match else 0
    selection_complete = all(count == len(names) for count in ctest_counts.values())
    proof = {'scope': 'HOST C17 byte/metadata/lifetime only; deferred fake CUDA, synthetic addresses, no GPU numerical model or performance evidence',
             'commands': records, 'source_sha256': hashes, 'sources_unchanged': unchanged,
             'qualified_artifact_sha256': qualified_artifacts,
             'legacy_device_body_sha256': bodies, 'legacy_device_bodies_unchanged_from': '6d9544b',
             'legacy_runtime_sha256': runtime, 'legacy_runtime_unchanged_from': 'c0dd5eb',
             'focused_ctest_count': len(names), 'actual_ctest_counts': ctest_counts,
             'ctest_selection_complete': selection_complete,
             'exit_code': records[-1]['exit_code'] if unchanged and selection_complete else 125}
    (output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('exit_code', 'sources_unchanged')}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
