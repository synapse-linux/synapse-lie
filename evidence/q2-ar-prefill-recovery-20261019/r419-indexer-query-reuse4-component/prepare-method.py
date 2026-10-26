# SPDX-License-Identifier: MIT
"""Prepare a local method draft; the live R416 predecessor is not yet closed."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent / 'r414-hc-moe-rounded-sums-component'
PREP = H.parent / 'r418-indexer-query-reuse4-preparation'
LABEL = 'lie-q2-indexer-query-reuse4-20261026-r419'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def put(name, text):
    with (H / name).open('x') as stream:
        stream.write(text)


def replace_function(source, name, replacement):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno - 1]) + replacement.rstrip() + '\n' + ''.join(lines[node.end_lineno:])


def main():
    assert not (H / 'window-plan.json').exists()
    receipt_path = R / 'docs/development/validation/qwen-indexer-query-reuse4-preparation-2026-10-26.json'
    receipt = json.loads(receipt_path.read_text())
    fixture = json.loads((PREP / 'fixture-receipt.json').read_text())
    assert receipt['passed'] and not receipt['GPU_used'] and not receipt['numerical_GPU_qualified']
    for name, digest in receipt['source_sha256'].items():
        assert sha(R / name) == digest, name
    assert sha(R / fixture['private_fixture']) == fixture['fixture_sha256'] == receipt['fixture_sha256']
    method = R / 'build/q2-indexer-query-reuse4-r418/method'
    spec = importlib.util.spec_from_file_location('reuse4_method', method / 'review-indexer-query-reuse4.py')
    reviewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reviewer)
    local = {name: str((H / name).relative_to(R)) for name in ('core-case.py', 'review.py')}
    for name in ('review-indexer-query-reuse4.py', 'review-indexer-query-pair.py', 'prove-indexer-query-pair.py'):
        put(name, (method / name).read_text())
        local[name] = str((H / name).relative_to(R))
    local['fixture'] = fixture['private_fixture']
    images = {}
    for role, image in fixture['loaded_image_roles'].items():
        assert sha(R / image['path']) == image['sha256']
        local['expected-' + role + '.hsaco'] = image['path']
        images[role] = dict(sha256=image['sha256'], bytes=(R / image['path']).stat().st_size,
                            arm=image['arm'], symbol=image['symbol'])
    operation = dict(heads=4, dim=128, ratio=4, budget=512, query_reuse=[1, 2, 4],
        score_threads=256, wave_size=32, unchanged_mark=True, distinct_scorers=3,
        numeric_cases=26, numeric_input_records=41, array_records=209,
        full_array_comparisons=164, timed_full_array_comparisons=1008,
        changed_input_graph_replays=3, ordered_F32_expressions=True)
    comparison = dict(contexts=list(reviewer.DEPTHS), query_rows=512, max_blocks=65600,
        capacity_context=262273, ratio=4, budget=512, rounds=14, predeclared_warmups=2,
        measured_rounds_per_context=12, calls_per_arm=12, banks=3, replays=4,
        orders=[list(x) for x in reviewer.ORDERS], arms=['native', 'reuse-two', 'reuse-four'],
        discard_slow_samples=False, minimum_gain_threshold=None,
        scope='Complete score plus native rank/mark, unchanged inputs; all full-array checks mandatory. Reset, validation, capture and archive work outside HIP event intervals. No automatic model promotion.')
    runner = (OLD / 'window-runner.py').read_text()
    previous_inventory = '{"fixture", "core-case.py", "review.py", "review-hc-moe-next.py", "review-hc-moe-register-even.py", "review-hc-moe-fixed-width.py", "expected-shared.hsaco"}'
    assert runner.count(previous_inventory) == 1
    runner = runner.replace(previous_inventory, '{' + ', '.join(repr(name) for name in sorted(local)) + '}')
    runner = replace_function(runner, 'validate_preflight',
        "def validate_preflight(info):\n    if info != " + repr(fixture['build_info']) + ":\n        raise RuntimeError('fixture identity differs')")
    scope = '''def validate_scope(p, root, *, method_only=False):
    if p['schema'] != 'synapse-lie.indexer-query-reuse4-component.v1':
        raise RuntimeError('unsupported frozen plan')
    if (p['label'] != LABEL or p['whole_seconds'] != 1200 or p['per_command_seconds'] != 180 or
            not 0 < p['cpu_limit_mc'] <= 100000 or p['future_grant'] is not False or
            p['leases'] or p['lease_policy'] != 'owner-waived-five-fds' or root.exists()):
        raise RuntimeError('invalid frozen window bounds')
    if p['cases'] != ['fixture'] or p['case_seconds'] != {'fixture': 180}:
        raise RuntimeError('frozen fixture order or bound differs')
    if p['operation_contract'] != OPERATION or p['comparison_contract'] != COMPARISON:
        raise RuntimeError('indexer arithmetic/shape/timing contract differs')
    if p['numeric_cases'] != CASES:
        raise RuntimeError('frozen numerical cases differ')
    if (p['installed_files'] or p['fixed_environment'] or p['model_inference'] is not False or
            p['production_default_changed'] is not False or p['ports'] or
            p['min_disk_free_bytes'] != 16*1024**3 or p['min_memory_available_kib'] != 16*1024**2 or
            p['runtime_min_memory_available_kib'] != 16*1024**2):
        raise RuntimeError('frozen environment/resource contract differs')
    if not method_only and (p.get('predecessor_pending') or p.get('method_only_draft') is not False):
        raise RuntimeError('unfrozen predecessor/method draft')
    if set(p['loaded_images']) != {'parent', 'candidate', 'carry'}:
        raise RuntimeError('three exact images required')
    for role, image in p['loaded_images'].items():
        name = 'expected-' + role + '.hsaco'
        if (image['sha256'] != p['staged_sha256'].get(name) or
                image['bytes'] != p['staged_sizes'].get(name) or image['bytes'] < 64):
            raise RuntimeError('numerical image hash/size binding differs')
    if len({image['sha256'] for image in p['loaded_images'].values()}) != 3:
        raise RuntimeError('aliased image roles')
'''
    scope = scope.replace('LABEL', repr(LABEL)).replace('OPERATION', repr(operation))
    scope = scope.replace('COMPARISON', repr(comparison)).replace('CASES', repr([list(x) for x in reviewer.CASES]))
    put('window-runner.py', replace_function(runner, 'validate_scope', scope))
    for name in ('launch-window.py', 'drive-window.py', 'external-check.py', 'collect.py', 'replay-source.py'):
        text = (OLD / name).read_text()
        if name in ('external-check.py', 'replay-source.py'):
            assert text.count('lie-q2-hc-moe-rounded-sums-20261026-r414') == 1
            text = text.replace('lie-q2-hc-moe-rounded-sums-20261026-r414', LABEL)
        if name == 'collect.py':
            text = text.replace("'ConnectTimeout=20','paperboy@192.168.5.157'", "'ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157'")
        if name == 'launch-window.py':
            text = text.replace('ConnectTimeout=30', 'ConnectTimeout=15')
        if name == 'replay-source.py':
            text = text.replace("saved['shared_parent_candidate_image']", "saved['distinct_loaded_images'] == 3")
        put(name, text)
    prior = json.loads((H.parent / 'r416-hc-moe-rounded-sums-model256k/window-plan.json').read_text())
    plan = {key: prior[key] for key in ('boot_id', 'registry_path', 'model_assets', 'model_path')}
    plan.update(schema='synapse-lie.indexer-query-reuse4-component.v1', label=LABEL,
        method_only_draft=True, predecessor_pending=prior['label'], predecessor_pending_plan_sha256=sha(H.parent/'r416-hc-moe-rounded-sums-model256k/window-plan.json'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        authorization='Owner authorizes all needed .157 tests and waives original-five-FD/GLM declarations. No waived-lock operation claimed. Fresh boot/registry/KFD/model-stat/resource/thermal gates and owned closure/external verification remain mandatory. No overlap with active R416.',
        leases=[], lease_policy='owner-waived-five-fds', future_grant=False,
        cpu_limit_mc=100000, per_command_seconds=180, whole_seconds=1200,
        min_memory_available_kib=16*1024**2, runtime_min_memory_available_kib=16*1024**2,
        min_disk_free_bytes=16*1024**3, cases=['fixture'], case_seconds={'fixture': 180},
        installed_files=[], fixed_environment={}, ports=[], model_inference=False,
        performance_assessed=False, quality_assessed=False, production_default_changed=False,
        model_selected=False, MTP_optimization_paused=True,
        no_remote_build=True, no_install=True, no_tuning=True, no_model_hash=True, no_foreign_cleanup=True,
        operation_contract=operation, comparison_contract=comparison, numeric_cases=[list(x) for x in reviewer.CASES],
        loaded_images=images, fixture_build_info=fixture['build_info'],
        command_bound_basis=dict(reference='R295 three-arm fixture: 25.620 s command and 114.383 s CPU review; two added small-tail cases, same 1008 timed full-array checks. Freeze 180 s command, 600 s review, 1200 s complete window.', no_speed_projection=True),
        preparation_receipt=dict(path=str(receipt_path.relative_to(R)), sha256=sha(receipt_path)),
        array_encoding='LIEIXP03; 209 records, 41 full operands and 168 lossless timing references',
        raw_array_collection='Full gzip archive retained and hash-verified remotely, independently CPU-replayed after release; local metadata and images collected. No local full-array copy claim.',
        local_inputs=local, staged_sha256={name:sha(R/path) for name,path in local.items()},
        staged_sizes={name:(R/path).stat().st_size for name,path in local.items()},
        source_sha256=receipt['source_sha256'], runner_source_sha256=sha(H/'window-runner.py'),
        launcher_sha256=sha(H/'launch-window.py'), local_driver_sha256=sha(H/'drive-window.py'))
    put('method-draft.json', json.dumps(plan, sort_keys=True, indent=2) + '\n')
    old = {n.name:ast.dump(n) for n in ast.parse((OLD/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)}
    new = {n.name:ast.dump(n) for n in ast.parse((H/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)}
    assert old.keys() == new.keys()
    changed = {name for name in old if old[name] != new[name]}
    assert changed == {'stage_bundle', 'validate_preflight', 'validate_scope'}, changed
    put('keeper-reuse.json', json.dumps(dict(passed=True, unchanged_functions=sorted(set(old)-changed),
        changed_scope_functions=sorted(changed), entire_main_and_retirement_unchanged=True,
        source_sha256=sha(OLD/'window-runner.py'), new_sha256=sha(H/'window-runner.py'), GPU_used=False), indent=2)+'\n')
    print(json.dumps(dict(prepared=True, staged_files=len(local), GPU_used=False, admission=False,
        predecessor_pending=plan['predecessor_pending'])))


if __name__ == '__main__':
    main()
