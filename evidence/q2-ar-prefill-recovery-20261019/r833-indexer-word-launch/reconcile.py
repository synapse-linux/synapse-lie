# SPDX-License-Identifier: MIT
"""Reconcile actual CPU execution, preserving failures and no GPU claims."""
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, R/'tools/qualification'/file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    assert not (H/'analysis.json').exists()
    result = read(H/'attempt4/result.json')
    assert result['passed'] and result['normal_exit'] == result['ASan_UBSan_LSan_exit'] == 0
    assert len(result['actual_commands']) == 14 and all(v['actual_exit_code'] == 0 for v in result['actual_commands'])
    for path, pin in result['compiler_dependencies'].items():
        p = Path(path)
        assert p.stat().st_size == pin['bytes'] and sha(p) == pin['sha256'], path
    positive = {}
    for mode in ('normal', 'sanitized'):
        rows = [json.loads(v) for v in (H/f'attempt4/{mode}-run.stdout').read_text().splitlines()]
        assert len(rows) == 2 and rows[0] == rows[1]
        assert rows[0]['accepted_chains'] == 104 and rows[0]['refused_chains'] == 188
        graph = read(H/f'attempt4/{mode}-graph-run.stdout')
        assert graph['passed'] and graph['positive_graphs'] == 3 and graph['refused_mutations'] == 1109
        positive[mode] = dict(thread_runs=rows, actual_graph_checker=graph)
    method = read(H/'reviewer-method-thermal/command.log')
    link = read(H/'link-method-thermal/command.log')
    numeric = read(H/'shared-numeric-oracle-thermal/command.log')
    assert method['passed'] and method['negative_controls_rejected'] == 577
    assert link['passed'] and numeric['passed']
    for name in ['attempt4', 'reviewer-method', 'link-method', 'shared-numeric-oracle']:
        thermal = read(H/(name+'-thermal/result.json'))
        assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
        assert max(thermal['peak_c'].values()) < 98
    hosts, aliases = module('word_host_aliases', 'indexer-word-launch-hosts.py').compose(R)
    assert hosts == (H/'attempt4/source-bound-hosts.inc').read_bytes()
    source, composed = module('word_gpu_source', 'indexer-word-gpu-compose.py').compose(
        (R/'tools/qualification/indexer-query-pair-gpu.cpp').read_bytes())
    assert composed == method['composition'] and composed['inverse_exact']
    (H/'generated-indexer-word-gpu.cpp').write_bytes(source)
    sources = [p for p in (R/'tools/qualification').glob('*indexer-word*') if p.is_file()]
    sources += [R/'tools/qualification/indexer_word_operator/CMakeLists.txt',
        R/'tools/qualification/indexer-query-pair-gpu.cpp', R/'tools/qualification/indexer-reuse-graph.h',
        R/'tools/qualification/capture-loaded-hip-code.hpp', R/'tools/qualification/review-indexer-query-pair.py',
        R/'tools/qualification/review-indexer-float-carry.py', R/'tools/qualification/prove-indexer-query-pair.py',
        R/'src/models/qwen_indexer.c', R/'src/models/qwen_indexer_pair.c',
        R/'kernels/hip/qwen_flash/indexer_float_carry.hip', R/'kernels/hip/qwen_flash/indexer_query_pair.hip']
    out = dict(passed=True, actual_commands=14, actual_CPU_binaries=4, positive=positive,
        source_bound_hosts=aliases, GPU_source_composition=composed,
        reviewer_negative_controls=method['negative_controls_rejected'],
        link_method_negative_controls=link['refused_mutations'],
        shared_numerical_oracle_negative_controls=len(numeric['negative_controls_rejected']),
        original_failures=[dict(attempt='attempt1', actual_child_exit=250,
            reason='LeakSanitizer cannot run under sandbox ptrace; normal fixture passed'),
            dict(attempt='attempt3', actual_child_exit=1,
            reason='Recorder graph API needed bounded output capacity; unused wrapper functions rejected by Werror')],
        source_sha256={str(p.relative_to(R)): sha(p) for p in sorted(set(sources))},
        GPU_used=False, actual_HIP_compiled=False, CTest_executed=False,
        numerical_GPU_qualified=False, performance_measured=False,
        numerical_objects_rebuilt=False, normal_default_changed=False, future_grant=False)
    (H/'analysis.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(passed=True, actual_CPU_binaries=4, actual_commands=14,
        graph_negative_controls_per_mode=1109, reviewer_negative_controls=577,
        GPU_used=False, performance_measured=False)))


if __name__ == '__main__':
    main()
