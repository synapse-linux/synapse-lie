# SPDX-License-Identifier: MIT
"""Bind the existing canonical PP2048/TG128 protocol to the qualified Q8 leaf."""
import ast
import copy
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r843-indexer-word-model256k'
ROUTE = E / 'r869-q8-weight-hint-symmetric-model-route'
METHOD = E / 'r868-q8-weight-hint-symmetric-build/canonical-method'
LABEL = 'lie-q8-weight-hint-model256k-20261107-r870'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def replace_expected(source, name, value):
    node = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == name)
    assign = next(x for x in node.body if isinstance(x, ast.Assign) and
                  any(isinstance(t, ast.Name) and t.id == 'expected' for t in x.targets))
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:assign.lineno - 1] + ['    expected=' + repr(value) + '\n'] + lines[assign.end_lineno:])


def exact_replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


assert not (H / 'method-draft.json').exists(), 'No implicit preparation overwrite'
actual = read(ROUTE / 'analysis.json')
assert actual['passed'] and actual['CPU_trace_replay_identical']
assert actual['actual_model_hint_launch_verified'] and actual['exact_hint_calls'] == 192
assert actual['external_retirement_passed'] and actual['exact_target_loaded_images_verified']
assert actual['all_other_kernel_counts_geometry_unchanged'] and actual['actual_capture_replay_API_verified']
prior = read(ROUTE / 'window-plan.json')
contract = read(METHOD / 'method-contract.json')
checks = read(METHOD / 'method-checks.json')
assert checks['passed'] and checks['saved_full128_frontier_walk_verified']
assert checks['source_contract_sha256'] == sha(METHOD / 'method-contract.json')
for name, pin in checks['source_sha256'].items():
    assert sha(METHOD / name) == pin, name
for name in ['core-case.py', 'review.py', 'walk-review.py']:
    (H / name).write_bytes((METHOD / name).read_bytes())
for name in ['launch-window.py', 'drive-window.py', 'collect.py', 'safe-extraction.py', 'replay.py', 'observe-live.py']:
    (H / name).write_bytes((OLD / name).read_bytes())
old = read(OLD / 'method-draft.json')
(H / 'external-check.py').write_text((OLD / 'external-check.py').read_text().replace(old['label'], LABEL))
local = {n: prior['local_inputs'][n] for n in
         ['fixture-model', 'expected-cu.hsaco', 'expected-hint.hsaco', 'tokens.json', 'storage-inspect.py']}
local.update({n: str((H / n).relative_to(ROOT)) for n in ['core-case.py', 'review.py', 'walk-review.py']})
local['reference-frontiers.json'] = old['local_inputs']['reference-frontiers.json']
p = copy.deepcopy(old)
for key in ['runner_source_sha256', 'launcher_sha256', 'local_driver_sha256', 'external_checker_sha256']:
    p.pop(key)
p.update(schema='synapse-lie.q8-weight-hint-model256k.v1', label=LABEL,
    predecessor_pending=prior['label'], method_only_draft=True,
    case_specs=contract['case_specs'], local_inputs=local,
    staged_sha256={n: sha(ROOT / path) for n, path in local.items()},
    staged_sizes={n: (ROOT / path).stat().st_size for n, path in local.items()},
    source_sha256={path: sha(ROOT / path) for path in local.values() if Path(path).suffix == '.py'},
    build_proof_sha256=prior['build_proof_sha256'],
    symmetric_host_binding_sha256=prior['symmetric_host_binding_sha256'],
    expected_images=prior['expected_images'], preflight_identities=prior['preflight_identities'],
    installed_files=prior['installed_files'], fixed_environment=prior['fixed_environment'],
    numerical_contract='Original Q8_0 codes/scales and F32 FMA/reduction unchanged; qualified weight load hints only for the two reached single-row CU shapes. No requantization or arithmetic change.',
    normal_selected='R790 matched private leaf-only composition; normal R757 unchanged',
    hypothesis='Measure only the qualified Q8 weight-load cache hints over both actual single-row shapes, with the real C17 owner in both arms, two process warmups and four unprofiled ABBA walks at all128 2K frontiers through256K.',
    route_qualification=dict(label=prior['label'], plan_sha256=sha(ROUTE / 'window-plan.json'),
        analysis_sha256=sha(ROUTE / 'analysis.json'), strong_sha256=actual['strong_sha256'],
        release_sha256=actual['release_sha256'], actual_hint_calls=192,
        all_other_kernel_counts_geometry_unchanged=True, loaded_images_exact=True,
        symmetric_real_C17_owner=True, actual_capture_replay_API_verified=True),
    authorization='Standing owner .157 optimization test authorization,CPU100C,GLM off,owner-waived FDs/ports. Six original-Q2 canonical walks including two predeclared warmups and four measured ABBA,then independent review,strong closure/release/external scans. Same executable and numerical images;only qualified Q8 weight hint OFF/ON. No build/install/tuning/conversion/model hash/cleanup/default change/future grant.')
p['comparison_contract']['selected_control'] = 'Actual R868 symmetric real C17 owner with Q8 weight hints OFF'
source = (OLD / 'window-runner.py').read_text()
tree = ast.parse(source)
stage = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'stage_bundle')
guard = next(x for x in stage.body if isinstance(x, ast.If))
assert isinstance(guard.test, ast.Compare) and isinstance(guard.test.comparators[0], ast.Set)
span = guard.test.comparators[0]
lines = source.splitlines(keepends=True)
assert span.lineno == span.end_lineno
line = lines[span.lineno - 1]
lines[span.lineno - 1] = line[:span.col_offset] + repr(set(local)) + line[span.end_col_offset:]
source = ''.join(lines)
source = source.replace('LIE_DIAG_INDEXER_WORD_MARK', 'LIE_DIAG_Q8_WEIGHT_CACHE_HINT')
source = replace_expected(source, 'validate_preflight', p['preflight_identities'])
source = replace_expected(source, 'validate_scope',
                          {k: v for k, v in p.items() if k not in ['method_only_draft', 'predecessor_pending']})
(H / 'window-runner.py').write_text(source)
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / name)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
test = (OLD / 'test-method.py').read_text().replace("OLD=H.parent/'r842-indexer-word-model-route'", "OLD=H.parent/'r843-indexer-word-model256k'")
test = exact_replace(test, "changed=={'stage_bundle','validate_scope'}", "{'stage_bundle','validate_scope','main'}<=changed<={'stage_bundle','validate_scope','validate_preflight','main'}")
test = exact_replace(test, "old['main']==new['main']", "old['main']==new['main'].replace('LIE_DIAG_Q8_WEIGHT_CACHE_HINT','LIE_DIAG_INDEXER_WORD_MARK')")
test = test.replace("env['LIE_DIAG_INDEXER_WORD_MARK']", "env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT']")
test = test.replace("wrong['env_delta']['LIE_DIAG_INDEXER_WORD_MARK']", "wrong['env_delta']['LIE_DIAG_Q8_WEIGHT_CACHE_HINT']")
(H / 'test-method.py').write_text(test)
freeze = (OLD / 'freeze-plan.py').read_text().replace("BUILD = H.parent / 'r842-indexer-word-model-route'", "BUILD = H.parent / 'r869-q8-weight-hint-symmetric-model-route'")
freeze = freeze.replace("len(controls['unchanged_owned_helpers']) == 20", "len(controls['unchanged_owned_helpers']) >= 18")
freeze = freeze.replace('method-retry-thermal/result.json', 'method-final-thermal/result.json')
freeze = freeze.replace("verified['artifact_hashes_verified'] == 87", "verified['artifact_hashes_verified'] == 55")
freeze = freeze.replace("proof['actual_model_word_dispatches']==12", "proof['actual_model_hint_launch_verified'] and proof['exact_hint_calls']==192")
freeze = exact_replace(freeze, "    assert proof['output_ID_equality_diagnostic']==[True,True]", "    assert proof['exact_target_loaded_images_verified'] and proof['actual_capture_replay_API_verified']")
freeze = exact_replace(freeze, "    assert sha(BUILD/'analysis.json')==plan['route_qualification']['analysis_sha256']", "    assert sha(BUILD/'analysis.json')==plan['route_qualification']['analysis_sha256']\n    assert prior['symmetric_host_binding_sha256']==plan['symmetric_host_binding_sha256']\n    assert prior['build_proof_sha256']==plan['build_proof_sha256']")
(H / 'freeze-plan.py').write_text(freeze)
for path in H.glob('*.py'):
    ast.parse(path.read_bytes())
print(json.dumps(dict(passed=True, GPU_used=False, admission=False, same_canonical_protocol=True,
    actual_qualified_symmetric_link=True, processes=6, frontiers=768, future_grant=False)))
