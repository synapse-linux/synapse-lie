# SPDX-License-Identifier: MIT
"""Reuse the qualified route protocol over the actual symmetric R868 link."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / 'r864-q8-weight-hint-model-route'
BUILD = HERE.parent / 'r868-q8-weight-hint-symmetric-build'
LABEL = 'lie-q8-weight-hint-symmetric-model-route-20261107-r869'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace_expected(source, function_name, expected):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    assignment = next(n for n in node.body if isinstance(n, ast.Assign) and
                      any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:assignment.lineno - 1] + ['    expected=' + repr(expected) + '\n'] +
                   lines[assignment.end_lineno:])


assert not (HERE / 'method-draft.json').exists(), 'No implicit preparation overwrite'
release_checks = read(BUILD / 'route-method/actual-release-schema-checks.json')
assert release_checks['passed'] and len(release_checks['negative_controls']) == 11
assert sha(BUILD / 'route-method/bind-build.py') == release_checks['source_sha256']['bind-build.py']
binder = load('actual_symmetric_build', BUILD / 'route-method/bind-build.py')
binding = binder.intake()
assert binding == read(BUILD / 'route-method/actual-build-binding.json')
reference = read(BUILD / 'route-method/reference-intake.json')
assert reference['passed'] and reference['case_review_and_trace_sources_require_no_algorithm_change']
for row in reference['reusable_source_and_input'].values():
    assert sha(ROOT / row['path']) == row['sha256']
prior = read(OLD / 'method-draft.json')
plan = copy.deepcopy(prior)
for key in ['runner_source_sha256', 'launcher_sha256', 'local_driver_sha256', 'external_checker_sha256']:
    plan.pop(key)
for name in ['core-case.py', 'review.py', 'launch-window.py', 'drive-window.py',
             'collect.py', 'safe-extraction.py', 'replay.py', 'observe-live.py']:
    (HERE / name).write_bytes((OLD / name).read_bytes())
(HERE / 'external-check.py').write_text((OLD / 'external-check.py').read_text().replace(prior['label'], LABEL))
plan.update(label=LABEL, predecessor_pending=BUILD.name, method_only_draft=True,
            symmetric_host_binding_sha256=sha(BUILD / 'route-method/actual-build-binding.json'),
            build_proof_sha256=binding['build_proof_sha256'],
            authorization='Standing owner-authorized .157 work,CPU100C,GLM off,owner-waived FDs/ports. '
                'Two original-Q2 C1 AR8K/TG4 diagnostic profiles with the actual symmetric R868 host '
                'link and exactly one weight-cache-hint toggle. Fresh live admission before stage; '
                'collection/review/strong closure/release/external verification. No build,install, '
                'tuning,model hash/conversion,cleanup,default change or future grant.')
captured = Path(binding['captured_client_local_path'])
assert sha(captured) == binding['captured_client']['sha256']
plan['local_inputs']['fixture-model'] = str(captured.relative_to(ROOT))
for name in ['core-case.py', 'review.py']:
    old_path = plan['local_inputs'][name]
    plan['source_sha256'].pop(old_path)
    plan['local_inputs'][name] = str((HERE / name).relative_to(ROOT))
    plan['source_sha256'][plan['local_inputs'][name]] = sha(HERE / name)
plan['staged_sha256'] = {n: sha(ROOT / p) for n, p in plan['local_inputs'].items()}
plan['staged_sizes'] = {n: (ROOT / p).stat().st_size for n, p in plan['local_inputs'].items()}
plan['preflight_identities'] = {'fixture-model': binding['preflight_identity']}
installed = {r['path']: r for r in prior['installed_files']}
installed.update({r['path']: r for r in read(BUILD / 'masked-build-plan.json')['installed_files']})
plan['installed_files'] = list(installed.values())
assert [(s['candidate'], s['start'], s['maximum'], s['tg']) for s in plan['case_specs']] == [
    (False, 8192, 8192, 4), (True, 8192, 8192, 4)]
source = (OLD / 'window-runner.py').read_text()
source = replace_expected(source, 'validate_preflight', plan['preflight_identities'])
source = replace_expected(source, 'validate_scope',
                          {k: v for k, v in plan.items() if k not in ['predecessor_pending', 'method_only_draft']})
(HERE / 'window-runner.py').write_text(source)
for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    plan[field] = sha(HERE / name)
(HERE / 'method-draft.json').write_text(json.dumps(plan, sort_keys=True, indent=2) + '\n')

test = (OLD / 'test-method.py').read_text()
test = test.replace("O=H.parent/'r842-indexer-word-model-route'",
                    "O=H.parent/'r842-indexer-word-model-route';REF=H.parent/'r864-q8-weight-hint-model-route'")
test = test.replace("a,b=functions(O/'window-runner.py'),functions(H/'window-runner.py')",
                    "a,b=functions(REF/'window-runner.py'),functions(H/'window-runner.py')")
test = test.replace("changed=={'stage_bundle','validate_scope','main'}",
                    "changed<={'validate_scope','validate_preflight'}and 'validate_scope'in changed")
test = test.replace("func(H/'window-runner.py','main').replace('LIE_DIAG_Q8_WEIGHT_CACHE_HINT','LIE_DIAG_INDEXER_WORD_MARK')==func(O/'window-runner.py','main')",
                    "func(H/'window-runner.py','main')==func(REF/'window-runner.py','main')")
test = test.replace('owned_main_control_flow_inverted_exactly', 'owned_main_control_flow_unchanged_exactly')
(HERE / 'test-method.py').write_text(test)
freeze = (OLD / 'freeze-plan.py').read_text().replace("BUILD = H.parent / 'r863-q8-weight-hint-model-build'",
                                                    "BUILD = H.parent / 'r868-q8-weight-hint-symmetric-build'")
freeze = freeze.replace("len(controls['unchanged_owned_helpers']) == 19", "len(controls['unchanged_owned_helpers']) >= 20")
freeze = freeze.replace('owned_main_control_flow_inverted_exactly', 'owned_main_control_flow_unchanged_exactly')
freeze = freeze.replace("    prior = read(BUILD / 'masked-build-plan.json')", """    binding = read(BUILD / 'route-method/actual-build-binding.json')
    assert sha(BUILD / 'route-method/actual-build-binding.json') == plan['symmetric_host_binding_sha256']
    spec = importlib.util.spec_from_file_location('actual_symmetric_binding', BUILD / 'route-method/bind-build.py')
    current = importlib.util.module_from_spec(spec);spec.loader.exec_module(current)
    assert current.intake() == binding
    prior = read(BUILD / 'masked-build-plan.json')""")
freeze = freeze.replace("== verified['artifact_hashes_verified'] == 870",
                        "== verified['artifact_hashes_verified'] == binding['artifact_hashes_verified']")
freeze = freeze.replace("proof['actual_C17_units'] == 8", "proof['actual_C17_units'] == 10")
(HERE / 'freeze-plan.py').write_text(freeze)
for path in HERE.glob('*.py'):
    ast.parse(path.read_bytes())
print(json.dumps(dict(passed=True, actual_symmetric_link_bound=True, remote_calls=0,
                      GPU_used=False, new_model_request=False, plan_is_draft=True, future_grant=False)))
