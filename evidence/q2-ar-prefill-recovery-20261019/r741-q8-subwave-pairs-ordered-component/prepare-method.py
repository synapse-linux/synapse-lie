# SPDX-License-Identifier: MIT
"""Use qualified ownership helpers for one exact imported-object GPU comparison."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

home = Path(__file__).resolve().parent
root = home.parents[2]
old = home.parent / 'r730-attention-chunk2048-component'
build_home = home.parent / 'r740-q8-subwave-pairs-ordered-build'
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (home / 'method-draft.json').exists()
build_plan = read(build_home / 'masked-build-plan.json')
verified = read(build_home / 'verification.json')
assert not verified['passed'] and verified['external_passed']
post = read(build_home / 'post-release-audit.json')
assert post['passed'] and not post['frozen_window_passed'] and post['compile_and_link_passed']
workspace = build_home / build_plan['label'] / 'workspace'
proof = read(workspace / 'build-receipt.json')
assert proof['passed'] and proof['numerical_translation_units_compiled'] == 1 and proof['candidate_recompiled']
binary = root / 'build/q8-subwave-pairs-ordered-qualifier-r740/lie-q8-subwave-pairs-qualify'
binary.parent.mkdir(parents=True, exist_ok=False)
source = workspace / proof['binary']['path']
assert sha(source) == proof['binary']['sha256']
shutil.copyfile(source, binary)
binary.chmod(0o500)
for name in ('launch-window.py', 'drive-window.py', 'replay.py', 'test-method.py'):
    shutil.copyfile(old / name, home / name)
# This Q8 fixture has no attention-mask input. Preserve the failure-exit test
# while removing only its unrelated mask-file preparation from the donor.
test = (home / 'test-method.py').read_text()
mask_fixture = "    for n in plan['child_plans']['numerical']['mask_sha256']:(failed/n).write_bytes(b'CPU-only-no-GPU-mask')\n"
assert test.count(mask_fixture) == 1
(home / 'test-method.py').write_text(test.replace(mask_fixture, ''))
images = {role: {key: proof['contract']['images'][role][key] for key in ('bytes', 'sha256')}
          for role in ('parent', 'candidate')}
local = {'fixture-numerical': str(binary.relative_to(root)),
    'core-case.py': str((home / 'core-case.py').relative_to(root)),
    'review.py': str((home / 'review.py').relative_to(root))}
for name in ('review-q8-subwave-pairs.py', 'review-q8-k-row-pairs.py', 'review-q8-fixed-k.py'):
    local[name] = 'tools/qualification/' + name
for role in images:
    path = workspace / ('expected-' + role + '.hsaco')
    assert sha(path) == images[role]['sha256']
    local['expected-' + role + '.hsaco'] = str(path.relative_to(root))
child = dict(schema='synapse-lie.q8-subwave-pairs-component.v1', performance_assessed=False,
    staged_sha256={}, graph_symbols=proof['contract']['symbols'], loaded_images=images)
prior = read(old / 'window-plan.json')
plan = copy.deepcopy(prior)
for key in ('analysis_source_sha256', 'previous_registry_event', 'previous_registry_sha256',
            'predecessor', 'method_checks_sha256', 'live_state_verified_for_new_scope',
            'reader_verification_sha256', 'predecessor_artifact_hashes'):
    plan.pop(key, None)
plan.update(schema='synapse-lie.q8-subwave-pairs-window.v1', label='lie-q8-subwave-pairs-ordered-20261105-r741',
    method_only_draft=True, predecessor_pending=build_plan['label'],
    predecessor_pending_plan_sha256=sha(build_home / 'masked-build-plan.json'),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
    local_inputs=local, staged_sha256={name: sha(root / path) for name, path in local.items()},
    staged_sizes={name: (root / path).stat().st_size for name, path in local.items()},
    installed_files=build_plan['installed_files'], boot_id=build_plan['boot_id'],
    model_assets=build_plan['model_assets'], registry_path=build_plan['registry_path'],
    fixture_argv={'numerical': ['../fixture-numerical', '--qualify', 'arrays.bin.gz']},
    preflight_identities={'fixture-numerical': proof['binary']['build_info']},
    child_plans={'numerical': child}, child_plan_sha256={'numerical': hashlib.sha256(
        (json.dumps(child, sort_keys=True, indent=2) + '\n').encode()).hexdigest()},
    loaded_images={'numerical': images}, case_image_files={role: 'expected-' + role + '.hsaco' for role in images},
    expected_image_sha256={'expected-' + role + '.hsaco': value['sha256'] for role, value in images.items()},
    image_role_purpose={'numerical': 'Exact selected R718 native96-function module and corrected R740 private one-function module;no numerical recompilation in this GPU scope.'},
    graph_symbols=proof['contract']['symbols'],
    array_archive_uncompressed_bytes=8+103*64+19*(80+32)*36+(11*(16384*80+32)+8*(13312*80+32))*34+103*2*(16384+32)*4,
    operation_contract=dict(full_output_pairs=103, encoded_operand_cases=19, FP64_witnesses=76,
        timed_complete_arrays=168, graph_replays=3, captured_graphs=5, captured_nodes=14,
        captured_edges=9, actual_graph_argument_values=42, numerical_cases=13,
        invalid_bindings_refused=21, timing_pairs_per_shape=14, predeclared_warmup_pairs=2,
        measured_pairs_per_shape=12, calls_per_timing_arm=96, conditioning_graph_replays_per_arm=8,
        distinct_timing_weight_banks_per_shape=3, original_model_inference=False),
    numerical_contract=dict(operator='q8-subwave-pairs', target='gfx1151', m=[16384,13312], k=2560, rows=1,
        native_threads=64, candidate_threads=32, native_rows_per_CTA=1, candidate_rows_per_CTA=2,
        original_Q8_0_weights=True, original_Q8_1_input=True, new_quantization=False,
        identical_ordered_FMA_and_butterfly=True, numerical_objects_recompiled=False,
        exactness_class='exact-to-parent', pair_abs=0, pair_rel=0, no_model_quality_claim=True),
    comparison_contract=dict(shapes=[16384,13312], k=2560, rounds_per_shape=14, predeclared_warmups=2,
        measured_pairs_per_shape=12, calls_per_timing_arm=96, distinct_weight_banks_per_shape=3,
        conditioning_graph_replays_per_arm=8, discard_slow_samples=False, minimum_gain_threshold=None,
        timing_scope='Same-process GPU events over32three-bank graph replays/96complete Q8calls per arm,equal8graph conditioning. Copies/archive/oracle excluded;not modelPP/TG.'),
    source_sha256={path: sha(root / path) for path in local.values() if Path(path).suffix == '.py'},
    build_proof_sha256=sha(workspace / 'build-receipt.json'),
    prior_CPU_static_preparation_sha256=sha(home.parent / 'r739-q8-subwave-pairs-component/failure-replay-result.json'),
    raw_array_collection='Full arrays hash-bound on .157 and complete independent CPU replay after release;metadata/images local,raw arrays outside Git.',
    hypothesis='One wave/two output rows,with two original adjacent logical lanes per thread.Original Q8 bytes/products/tenFMAs/reduction tree with two explicit final-partial F32 boundaries;actual zeroLDS/zero barriers/91VGPR/zero spill. Compare complete operator;static counts do not prove speed.',
    authorization='Standing user .157 test authorization,CPU100C,owner-waived leases/ports. One bounded synthetic comparison,no model/build/install/tuning/cleanup/future grant.')


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


source = (old / 'window-runner.py').read_text()
body = function(source, 'stage_bundle')
start = body.index('    if set(expected) != ')
end = body.index(':\n', start)
source = source.replace(body, body[:start] + '    if set(expected) != ' + repr(set(local)) + body[end:])
body = function(source, 'validate_scope')
node = next(n for n in ast.parse(body).body[0].body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
expected = {key: plan[key] for key in ast.literal_eval(node.value)}
start = body.index('    expected=')
end = body.index('\n', start)
source = source.replace(body, body[:start] + '    expected=' + repr(expected) + body[end:])
body = function(source, 'validate_preflight')
source = source.replace(body, 'def validate_preflight(info,name):\n    expected=' + repr(plan['preflight_identities']) +
    '\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")\n')
(home / 'window-runner.py').write_text(source)
(home / 'external-check.py').write_text((old / 'external-check.py').read_text().replace(prior['label'], plan['label']))
for field, name in (('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')):
    plan[field] = sha(home / name)
(home / 'method-draft.json').write_text(json.dumps(plan, sort_keys=True, indent=2) + '\n')
print(json.dumps(dict(prepared=True, GPU_used=False, staged_files=len(local), raw_archive_bytes=plan['array_archive_uncompressed_bytes'])))
