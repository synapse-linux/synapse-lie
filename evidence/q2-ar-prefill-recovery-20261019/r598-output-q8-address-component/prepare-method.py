# SPDX-License-Identifier: MIT
"""Bind the prepared Q8 output clients to the retained owned component lifecycle."""
import ast
import copy
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
O = H.parent / 'r578-ssm-q8-address-component'
P = H.parent / 'r593-iq2-global32-composition8k'
Q = H.parent / 'r597-output-q8-address-qualifier'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def function(source, name):
    n = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[n.lineno - 1:n.end_lineno])


def replace(source, name, value):
    return source.replace(function(source, name), value.rstrip() + '\n')


def main():
    assert not (H / 'method-draft.json').exists()
    receipt_path = R / 'docs/development/validation/qwen-output-q8-address-qualifier-2026-10-30.json'
    receipt = load(receipt_path)
    assert receipt['passed'] and not receipt['GPU_used'] and not receipt['numerical_object_recompiled']
    for name, digest in receipt['source_sha256'].items():
        assert sha(R / name) == digest, name
    for name in ('launch-window.py', 'drive-window.py', 'replay.py'):
        (H / name).write_bytes((O / name).read_bytes())
    label = 'lie-output-q8-address-20261030-r598'
    images = receipt['images']
    local = {**{'fixture-' + k: v['path'] for k, v in receipt['fixtures'].items()},
        'expected-raw.hsaco': images['raw']['path'], 'expected-numerical.hsaco': images['numerical']['path'],
        'core-case.py': str((H / 'core-case.py').relative_to(R)),
        'review.py': str((H / 'review.py').relative_to(R)),
        **{name: 'tools/qualification/' + name for name in ('review-output-q8-address.py',
            'review-ssm-register-b.py', 'review-ssm-wave16.py', 'review-ssm-q8-byte-transport.py')}}
    core = (O / 'core-case.py').read_text().replace("['raw','global32','buffer32'] and 0<=index<3", "['raw','numerical'] and 0<=index<2")
    assert core != (O / 'core-case.py').read_text()
    (H / 'core-case.py').write_text(core)
    review = '''# SPDX-License-Identifier: MIT
"""Frozen raw-byte/full-array/FP64/graph/image/operator review; no model claim."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']=='synapse-lie.output-q8-address-window.v1'
    assert p['cases']==['raw','numerical'] and p['performance_assessed'] is False
    for name,digest in p['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    spec=importlib.util.spec_from_file_location('output_review',root/'review-output-q8-address.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    results={}
    for name in p['cases']:
        child=root/name;data=(child/'plan.json').read_bytes()
        expected=(json.dumps(p['child_plans'][name],sort_keys=True,indent=2)+'\\n').encode()
        assert data==expected and hashlib.sha256(data).hexdigest()==p['child_plan_sha256'][name]
        results[name]=module.check(child,p['child_plan_sha256'][name])
    assert results['raw']['raw_records']==16 and results['raw']['all_65536_scale_bit_patterns']
    q=results['numerical'];assert q['full_array_pairs']==84 and q['numerical_cases']==39
    assert q['FP64']['FP64_samples']==1344 and q['FP64']['all_witnesses_bound_to_full_outputs']
    assert sum(x['argument_values']for x in q['actual_graphs'])==96
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,
        original_Q8_bytes_exact=True,raw_byte_cases=16,full_array_pairs=84,encoded_FP64_witnesses=1344,
        changed_input_graph_replays=3,case_results=results,model_inference=False,
        model_performance_assessed=False,quality_assessed=False,performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
'''
    (H / 'review.py').write_text(review)
    child_plans = {}
    for name in ('raw', 'numerical'):
        image = images[name]
        child_plans[name] = dict(schema='synapse-lie.output-q8-address-component.v1', kind=name,
            source_bytes=16711680, performance_assessed=False, staged_sha256={},
            loaded_images={k: dict(bytes=image['bytes'], sha256=image['sha256']) for k in ('parent', 'candidate')})
        if name == 'numerical':
            child_plans[name]['function_symbols'] = receipt['symbols']
    old = load(O / 'window-plan.json')
    plan = copy.deepcopy(old)
    for key in ('analysis_source_sha256', 'previous_registry_event', 'previous_registry_sha256', 'predecessor',
                'method_checks_sha256', 'live_state_verified_for_new_scope'):
        plan.pop(key, None)
    plan.update(schema='synapse-lie.output-q8-address-window.v1', label=label,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        method_only_draft=True, predecessor_pending=load(P / 'window-plan.json')['label'],
        predecessor_pending_plan_sha256=sha(P / 'window-plan.json'),
        cases=['raw', 'numerical'], case_seconds=dict(raw=180, numerical=600), whole_seconds=1800,
        fixture_argv={name: ['../fixture-' + name, '--qualify', 'arrays.bin.gz'] for name in child_plans},
        fixture_names=['fixture-raw', 'fixture-numerical'],
        preflight_identities={'fixture-' + k: v['build_info'] for k, v in receipt['fixtures'].items()},
        local_inputs=local, staged_sha256={n: sha(R / path) for n, path in local.items()},
        staged_sizes={n: (R / path).stat().st_size for n, path in local.items()},
        child_plans=child_plans,
        child_plan_sha256={k: hashlib.sha256((json.dumps(v, sort_keys=True, indent=2) + '\n').encode()).hexdigest() for k, v in child_plans.items()},
        case_image_files=dict(raw='expected-raw.hsaco', numerical='expected-numerical.hsaco'),
        operation_contract=receipt['planned_GPU'],
        numerical_contract=dict(operator='original-Q8 recurrent output', m=2560, k=6144,
            original_kernel_argument_bytes=160, original_K16_order=True, no_precision_or_layout_change=True),
        comparison_contract=dict(arms=['native64', 'buffer32'], timing_scope='complete projection; buffer resource setup included; CPU copies/oracles outside events',
            timing_rows=2048, rotating_matrices=3, calls_per_arm=48, pairs=14, warmup_pairs=2,
            measured_pairs=12, conditioning_calls_per_arm=24, all_samples_retained=True, minimum_gain_threshold=None),
        array_archive_uncompressed_bytes=3420241600,
        loaded_images={k: v['loaded_images'] for k, v in child_plans.items()},
        image_role_purpose=dict(raw='integer Q8 code/scale transport, no timing', numerical='unchanged full original-Q8 output arithmetic; address-only comparison'),
        graph_symbols=receipt['symbols'],
        expected_image_sha256={n: sha(R / local[n]) for n in ('expected-raw.hsaco', 'expected-numerical.hsaco')},
        source_sha256=receipt['source_sha256'], build_proof_sha256=sha(Q / 'build-result.json'),
        prior_CPU_static_preparation_sha256=sha(receipt_path), min_disk_free_bytes=12 * 1024**3,
        min_memory_available_kib=16 * 1024**2, runtime_min_memory_available_kib=8 * 1024**2,
        hypothesis='Only original-Q8 recurrent-output weight address delivery changes. Matched native full function bytes equal selected; all native arithmetic, tiles, tails and barriers stay. Static221to214VGPR and3198to3218packets are not a performance claim.')
    runner = (O / 'window-runner.py').read_text()
    stage = function(runner, 'stage_bundle')
    a = stage.index('    if set(expected) != '); z = stage.index(':\n', a)
    stage = stage[:a] + '    if set(expected) != ' + repr(set(local)) + stage[z:]
    runner = replace(runner, 'stage_bundle', stage)
    scope = function(runner, 'validate_scope')
    node = next(n for n in ast.parse(scope).body[0].body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
    expected = {key: plan[key] for key in ast.literal_eval(node.value)}
    a = scope.index('    expected='); z = scope.index('\n', a)
    scope = scope[:a] + '    expected=' + repr(expected) + scope[z:]
    scope = scope.replace('frozen original-Q8 SSM scope differs', 'frozen original-Q8 output scope differs')
    runner = replace(runner, 'validate_scope', scope)
    runner = replace(runner, 'validate_preflight', 'def validate_preflight(info,name):\n    expected=' + repr(plan['preflight_identities']) + '\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
    (H / 'window-runner.py').write_text(runner)
    checker = (P / 'external-check.py').read_text().replace(load(P / 'window-plan.json')['label'], label)
    (H / 'external-check.py').write_text(checker)
    collector = (O / 'collect.py').read_text()
    collector = collector.replace("result['full_array_pairs']==44 and result['encoded_FP64_witnesses']==88", "result['full_array_pairs']==84 and result['encoded_FP64_witnesses']==1344")
    collector = collector.replace("for name in ('global32','buffer32'):", "for name in ('numerical',):")
    collector = collector.replace("q['exact_bits']and q['graph_replays']==3 and len(q['timing']['pairs'])==8", "q['numerical_cases']==39 and q['graph_replays']==3 and len(q['timing']['pairs'])==14")
    collector = collector.replace("('raw','global32','buffer32')", "('raw','numerical')")
    (H / 'collect.py').write_text(collector)
    for key, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                      ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
        plan[key] = sha(H / name)
    (H / 'method-draft.json').write_text(json.dumps(plan, sort_keys=True, indent=2) + '\n')
    print(json.dumps(dict(prepared=True, GPU_used=False, stage_members=len(local), cases=plan['cases'])))


if __name__ == '__main__':
    main()
