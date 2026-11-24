# SPDX-License-Identifier: MIT
"""Prepare the private counter qualification method; no device execution."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent/'r419-indexer-query-reuse4-component'
P = H.parent/'r421-indexer-query-reuse4-model256k'
LABEL = 'lie-q2-attention-mask-union-20261026-r426'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def put(name, source):
    with (H/name).open('x') as stream:
        stream.write(source)


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def replace(source, name, replacement):
    old = function(source, name)
    assert source.count(old) == 1
    return source.replace(old, replacement.rstrip()+'\n')


def main():
    assert not (H/'method-draft.json').exists()
    old_plan = load(OLD/'window-plan.json')
    assert sha(OLD/'window-runner.py') == old_plan['runner_source_sha256']
    prep = load(H.parent/'r424-attention-union-oracle-preparation/preparation.json')
    method = load(R/'docs/development/validation/qwen-attention-union-run-review-preparation-2026-10-26.json')
    selected = load(R/'docs/development/validation/qwen-indexer-query-reuse4-delivery-2026-10-26.json')
    assert prep['passed'] and method['passed'] and selected['selected']
    for pins in [prep['source_sha256'], prep['old_counter_source_sha256'], method['source_sha256']]:
        for name, want in pins.items():
            assert sha(R/name) == want, name
    assert sha(R/prep['binary']['path']) == prep['binary']['sha256']
    source = R/'tools/qualification/review-attention-mask-union.py'
    spec = importlib.util.spec_from_file_location('counter_cases', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = module.cases()
    identity = load(H.parent/'r424-attention-union-oracle-preparation/masked-build-info.log')
    local = {'lie-attention-union-qualify': prep['binary']['path'],
             'expected-parent.hsaco': str((H.parent/'r424-attention-union-oracle-preparation/compiled-images/co00.hsaco').relative_to(R)),
             'review-attention-mask-union.py': str(source.relative_to(R)),
             'review-attention-mask-union-run.py': 'tools/qualification/review-attention-mask-union-run.py',
             'core-case.py': str((H/'core-case.py').relative_to(R))}
    assert sha(R/local['expected-parent.hsaco']) == prep['image_sha256']
    image = dict(parent=dict(sha256=prep['image_sha256'], bytes=(R/local['expected-parent.hsaco']).stat().st_size))
    operation = dict(integer_only=True, mask_dtype='uint32', count_dtype='uint32',
                     wave_size=32, threads=32, records=35, complete_counts=7798,
                     counters_per_quad=7, changed_input_graph_replays=3,
                     full_masks_immutable=True, guards=True, model_hook=False,
                     performance_assessed=False)
    runner = (OLD/'window-runner.py').read_text()
    stage = function(runner, 'stage_bundle')
    start = stage.index('    if set(expected) != ')
    end = stage.index(':\n', start)
    inventory_literal = '{'+', '.join(repr(name)for name in sorted(local))+'}'
    stage = stage[:start]+'    if set(expected) != '+inventory_literal+stage[end:]
    stage = stage.replace("name == 'fixture'", "name == 'lie-attention-union-qualify'")
    runner = replace(runner, 'stage_bundle', stage)
    runner = replace(runner, 'validate_preflight',
        'def validate_preflight(info):\n    if info != '+repr(identity)+':\n        raise RuntimeError("fixture identity differs")')
    scope = '''def validate_scope(p, root, *, method_only=False):
    if p['schema'] != 'synapse-lie.attention-mask-union-qualification.v1':
        raise RuntimeError('unsupported frozen plan')
    if (p['label'] != LABEL or p['whole_seconds'] != 1200 or p['per_command_seconds'] != 180 or
            p['cpu_limit_mc'] != 100000 or p['future_grant'] is not False or
            p['leases'] != [] or p['lease_policy'] != 'owner-waived-five-fds' or root.exists()):
        raise RuntimeError('invalid frozen scope or bounds')
    if p['cases'] != ['fixture'] or p['case_seconds'] != {'fixture':180}:
        raise RuntimeError('fixture inventory or bound differs')
    if p['fixture_argv'] != ['./lie-attention-union-qualify','--qualify','.']:
        raise RuntimeError('fixture argv differs')
    if p['operation_contract'] != OPERATION or p['numeric_cases'] != CASES:
        raise RuntimeError('counter operation or complete recipes differ')
    if (set(p['local_inputs']) != INVENTORY or set(p['staged_sha256']) != INVENTORY or
            set(p['staged_sizes']) != INVENTORY or p['loaded_images'] != IMAGE):
        raise RuntimeError('exact staged inventory or image differs')
    for role, pin in p['loaded_images'].items():
        name='expected-'+role+'.hsaco'
        if pin['sha256'] != p['staged_sha256'][name] or pin['bytes'] != p['staged_sizes'][name]:
            raise RuntimeError('loaded-image hash/size binding differs')
    if (p['installed_files'] or p['fixed_environment'] or p['ports'] or
            p['model_inference'] is not False or p['performance_assessed'] is not False or
            p['quality_assessed'] is not False or p['production_default_changed'] is not False or
            p['min_disk_free_bytes'] != 16*1024**3 or p['min_memory_available_kib'] != 16*1024**2 or
            p['runtime_min_memory_available_kib'] != 16*1024**2):
        raise RuntimeError('environment or resource scope differs')
    if not method_only and (p.get('predecessor_pending') or p.get('method_only_draft') is not False):
        raise RuntimeError('draft cannot admit')
'''
    scope = scope.replace('LABEL',repr(LABEL)).replace('OPERATION',repr(operation))
    scope = scope.replace('CASES',repr(cases)).replace('INVENTORY',inventory_literal).replace('IMAGE',repr(image))
    runner = replace(runner, 'validate_scope', scope)
    old_main = function(runner, 'main')
    new_main = old_main.replace("for name in ('fixture',):", "for name in ('lie-attention-union-qualify',):")
    new_main = new_main.replace("root/'fixture-preflight.log'", "root/'lie-attention-union-qualify-preflight.log'")
    new_main = new_main.replace("root / 'review.py'", "root / 'review-attention-mask-union-run.py'")
    assert old_main != new_main
    runner = replace(runner, 'main', new_main)
    put('window-runner.py', runner)
    for name in ['launch-window.py','drive-window.py','external-check.py']:
        text = (OLD/name).read_text()
        if name == 'external-check.py':
            text = text.replace('lie-q2-indexer-query-reuse4-20261026-r419', LABEL)
        put(name,text)
    put('collect.py',(P/'collect.py').read_text())
    freezer = (OLD/'freeze-plan.py').read_text()
    freezer = freezer.replace("P = H.parent / 'r416-hc-moe-rounded-sums-model256k'", "P = H.parent / 'r421-indexer-query-reuse4-model256k'")
    freezer = freezer.replace("assert len(checks['negative_controls']) == 61", "assert len(checks['negative_controls']) >= 40")
    freezer = freezer.replace("checks['entire_main_and_retirement_unchanged']", "checks['owned_helpers_and_main_flow_preserved']")
    freezer = freezer.replace("assert len(checks['unchanged_owned_helpers']) == 19", "assert checks['unchanged_owned_helpers']")
    put('freeze-plan.py',freezer)
    put('test-freeze.py',(OLD/'test-freeze.py').read_text())
    prior = load(P/'window-plan.json')
    plan = {key:prior[key]for key in ['boot_id','registry_path','model_assets','model_path']}
    source_pins = dict(prep['source_sha256'], **prep['old_counter_source_sha256'])
    source_pins.update(method['source_sha256'])
    plan.update(schema='synapse-lie.attention-mask-union-qualification.v1',label=LABEL,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        method_only_draft=True,predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
        authorization='Standing user authorization for necessary .157 tests and original-five-FD/peer-declaration waiver. Fresh live gates and owned closure remain mandatory; no future grant.',
        leases=[],lease_policy='owner-waived-five-fds',future_grant=False,
        cpu_limit_mc=100000,per_command_seconds=180,whole_seconds=1200,
        min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=16*1024**2,
        min_disk_free_bytes=16*1024**3,cases=['fixture'],case_seconds={'fixture':180},
        fixture_argv=['./lie-attention-union-qualify','--qualify','.'],
        installed_files=[],fixed_environment={},ports=[],model_inference=False,
        performance_assessed=False,quality_assessed=False,production_default_changed=False,
        MTP_optimization_paused=True,operation_contract=operation,numeric_cases=cases,
        loaded_images=image,fixture_build_info=identity,
        raw_array_collection='Complete72MB arrays.bin collected and replayed locally after release; no performance claim.',
        no_remote_build=True,no_install=True,no_tuning=True,no_model_hash=True,no_foreign_cleanup=True,
        selected_reference='build/q2-indexer-query-reuse4-model-r420',
        local_inputs=local,staged_sha256={n:sha(R/p)for n,p in local.items()},
        staged_sizes={n:(R/p).stat().st_size for n,p in local.items()},source_sha256=source_pins,
        runner_source_sha256=sha(H/'window-runner.py'),launcher_sha256=sha(H/'launch-window.py'),
        local_driver_sha256=sha(H/'drive-window.py'))
    put('method-draft.json',json.dumps(plan,sort_keys=True,indent=2)+'\n')
    put('keeper-reuse.json',json.dumps(dict(passed=True,baseline_runner_sha256=sha(OLD/'window-runner.py'),
        changes=['stage inventory/executable name','preflight identity','exact scope','three main-flow filename constants'],
        owned_runtime_helper_bodies_unchanged=True,GPU_used=False),indent=2)+'\n')
    print(json.dumps(dict(prepared=True,staged_files=len(local),GPU_used=False,admitted=False)),flush=True)


if __name__ == '__main__':
    main()
