# SPDX-License-Identifier: MIT
"""Prepare complete SSM CU/WGP arrays and timing using the qualified keeper."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r743-q8-cu-mode-component'
B = E / 'r749-ssm-cu-mode-build-r2'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H / 'method-draft.json').exists()
bp = read(B / 'masked-build-plan.json')
assert read(B / 'verification.json')['passed']
w = B / bp['label'] / 'workspace'
proof = read(w / 'build-receipt.json')
assert proof['passed'] and proof['actual_CTests'] == 6
assert proof['numerical_translation_units_compiled'] == 1
assert proof['native_numerical_sources_recompiled'] == 0
binary = R / 'build/ssm-cu-mode-qualifier-r749/lie-ssm-cu-mode-qualify'
binary.parent.mkdir(parents=True, exist_ok=False)
assert sha(w / proof['binary']['path']) == proof['binary']['sha256']
shutil.copyfile(w / proof['binary']['path'], binary)
binary.chmod(0o500)
for n in ('launch-window.py', 'drive-window.py', 'replay.py', 'test-method.py', 'core-case.py'):
    shutil.copyfile(O / n, H / n)
(H / 'collect.py').write_bytes((E / 'r651-ssm-grid4-fixed-component/collect.py').read_bytes())
review = (E / 'r651-ssm-grid4-fixed-component/review.py').read_text().replace(
    'synapse-lie.ssm-grid4-fixed-window.v1', 'synapse-lie.ssm-cu-mode-window.v1').replace(
    'review-ssm-grid4-fixed.py', 'review-ssm-cu-mode.py')
(H / 'review.py').write_text(review)
images = {role: dict(bytes=(w / ('expected-' + role + '.hsaco')).stat().st_size,
    sha256=sha(w / ('expected-' + role + '.hsaco'))) for role in ('parent', 'candidate')}
local = {'fixture-numerical': str(binary.relative_to(R)),
    'core-case.py': str((H / 'core-case.py').relative_to(R)),
    'review.py': str((H / 'review.py').relative_to(R))}
for n in ('review-ssm-cu-mode.py', 'review-ssm-register-b.py', 'review-ssm-wave16.py'):
    local[n] = str((w / 'client-build' / n).relative_to(R))
for role in images:
    local['expected-' + role + '.hsaco'] = str((w / ('expected-' + role + '.hsaco')).relative_to(R))
child = dict(schema='synapse-lie.ssm-cu-mode-component.v1', cases=['fixture'],
    comparison_id=1, performance_assessed=False, operator_performance_planned=True,
    array_encoding='interleaved-16k-v1', staged_sha256={},
    function_symbols=proof['static_audit']['function_symbols'], loaded_images=images)
p = copy.deepcopy(read(O / 'method-draft.json'))
for key in ('previous_registry_event', 'previous_registry_sha256', 'predecessor',
            'method_checks_sha256', 'analysis_source_sha256', 'reader_verification_sha256'):
    p.pop(key, None)
ssm = read(E / 'r651-ssm-grid4-fixed-component/window-plan.json')
for key in ('operation_contract', 'numerical_contract', 'comparison_contract',
            'array_archive_uncompressed_bytes'):
    p[key] = ssm[key]
p['numerical_contract'].update(target='gfx1151', exactness_class='exact-to-parent',
    pair_abs=0, pair_rel=0, compiler_mode_native=1, compiler_mode_candidate=0,
    native_grid='selected fixed4', numerical_body_or_values_changed=False)
p.update(schema='synapse-lie.ssm-cu-mode-window.v1', label='lie-ssm-cu-mode-20261105-r750',
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    predecessor_pending=bp['label'], predecessor_pending_plan_sha256=sha(B / 'masked-build-plan.json'),
    method_only_draft=True, local_inputs=local,
    staged_sha256={n: sha(R / f) for n, f in local.items()},
    staged_sizes={n: (R / f).stat().st_size for n, f in local.items()},
    installed_files=bp['installed_files'], boot_id=bp['boot_id'],
    model_assets=bp['model_assets'], registry_path=bp['registry_path'],
    preflight_identities={'fixture-numerical': proof['binary']['build_info']},
    child_plans={'numerical': child}, child_plan_sha256={'numerical': hashlib.sha256(
        (json.dumps(child, sort_keys=True, indent=2) + '\n').encode()).hexdigest()},
    loaded_images={'numerical': images}, graph_symbols=child['function_symbols'],
    expected_image_sha256={'expected-' + role + '.hsaco': row['sha256'] for role, row in images.items()},
    image_role_purpose={'numerical': 'Selected native R718 fixed4 projection/boundary and separately compiled exact CU-mode SSM pair;both complete loaded images required.'},
    source_sha256={f: sha(R / f) for f in local.values() if Path(f).suffix == '.py'},
    build_proof_sha256=sha(w / 'build-receipt.json'),
    prior_CPU_static_preparation_sha256=sha(E / 'r747-ssm-cu-mode-preparation/build-preparation-result.json'),
    hypothesis='Change only compiler CU/WGP execution mode for the selected full SSM projection/convolution. Same original Q8 bytes, F16 reconstruction, ordered F32 WMMA, fixed4 tile, history/tail and native ABI. Measure both operator launches, exact arrays before timing interpretation.',
    authorization='Standing user .157 test authorization, CPU100C, owner-waived leases/ports. One bounded synthetic SSM comparison, no model/build/install/tuning/cleanup/future grant.')


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])


source = (O / 'window-runner.py').read_text()
body = function(source, 'stage_bundle')
start = body.index('    if set(expected) != ')
end = body.index(':\n', start)
source = source.replace(body, body[:start] + '    if set(expected) != ' + repr(set(local)) + body[end:])
body = function(source, 'validate_scope')
node = next(n for n in ast.parse(body).body[0].body if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
expected = {k: p[k] for k in ast.literal_eval(node.value)}
start = body.index('    expected=')
end = body.index('\n', start)
source = source.replace(body, body[:start] + '    expected=' + repr(expected) + body[end:])
body = function(source, 'validate_preflight')
source = source.replace(body, 'def validate_preflight(info,name):\n    expected=' +
    repr(p['preflight_identities']) + '\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")\n')
(H / 'window-runner.py').write_text(source)
old_label = read(O / 'method-draft.json')['label']
(H / 'external-check.py').write_text((O / 'external-check.py').read_text().replace(old_label, p['label']))
for field, n in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                 ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[field] = sha(H / n)
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
print(json.dumps(dict(prepared=True, GPU_used=False, stage_files=len(local),
    full_array_pairs=22, FP64_witness_pairs=44, array_bytes=p['array_archive_uncompressed_bytes'])))
