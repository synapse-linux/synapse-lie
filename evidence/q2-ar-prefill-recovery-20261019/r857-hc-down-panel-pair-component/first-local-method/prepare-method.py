# SPDX-License-Identifier: MIT
"""Bind the actual paired HC fixture; no new numerical code or GPU execution."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
import shutil
H=Path(__file__).resolve().parent
R=H.parents[2]
E=H.parent
O=E/'r764-hc-down-unroll4-component'
B=E/'r856-hc-down-panel-pair-client-build-r2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
assert not (H/'method-draft.json').exists()
bp=read(B/'masked-build-plan.json')
assert read(B/'verification.json')['external_passed']
recovery=read(B/'post-review/corrected-saved-CPU-artifact-review.json')
assert recovery['passed']and recovery['original_failure_preserved']and recovery['actual_CTests']==1
w=B/bp['label']/'workspace'
binary=w/'build/component/lie-hc-down-panel-pair-qualify'
assert sha(binary)==recovery['binary']['sha256']
symbols=recovery['function_symbols']
# Expected source-declared identity only; the new keeper must execute --build-info.
expected_preflight=dict(synthetic=True,model_inference=False,target='gfx1151',**{'operator':'hc-down-panel-pair'},private_rows=2048,parent_kernels=1,candidate_kernels=1,performance_assessed=False)
for name in ('launch-window.py', 'drive-window.py', 'collect.py'):
    shutil.copyfile(O / name, H / name)


def edit(source):
    return source.replace('hc-down-unroll4','hc-down-panel-pair').replace('paired-feature','paired-feature')


(H / 'core-case.py').write_text(edit((O / 'core-case.py').read_text()))
wrapper = edit((O / 'review-hc-down-unroll4-window.py').read_text())
wrapper = wrapper.replace('actual_native_control_and_unroll_module_bound', 'actual_native_control_and_panel_pair_module_bound')
(H / 'review-hc-down-panel-pair-window.py').write_text(wrapper)
local = {'core-case.py': str((H / 'core-case.py').relative_to(R)),
    'review-hc-down-panel-pair-window.py': str((H / 'review-hc-down-panel-pair-window.py').relative_to(R)),
    'review-hc-down-panel-pair.py': str((w / 'build/component/review-hc-down-panel-pair.py').relative_to(R)),
    'review-hc-down-panel-pair-base.py': str((w / 'build/component/review-hc-down-panel-pair-base.py').relative_to(R)),
    'fixture': str(binary.relative_to(R))}
image = w / 'inputs/panel-pair.hsaco'
images = {role: dict(sha256=sha(image), bytes=image.stat().st_size) for role in ('parent', 'candidate')}
for role in images:
    local['expected-' + role + '.hsaco'] = str(image.relative_to(R))
copies = {'fixture': 'fixture', 'review-hc-down-panel-pair.py': 'review-hc-down-panel-pair.py',
    'review-hc-down-panel-pair-base.py': 'review-hc-down-panel-pair-base.py',
    **{'loaded-images/expected-' + role + '.hsaco': 'expected-' + role + '.hsaco' for role in images}}
child = dict(schema='synapse-lie.hc-down-panel-pair-component.v1', cases=['fixture'],
    axis='original-F16-B-tile-two-feature-panels', variant_pair=[0, 1], function_symbols=symbols,
    array_encoding='hc-chain-typed-v1', performance_assessed=True, model_inference=False,
    quality_assessed=False, normal_default_changed=False, future_grant=False, loaded_images=images,
    staged_sha256={dest: sha(R / local[src]) for dest, src in copies.items()},
    staged_sizes={dest: (R / local[src]).stat().st_size for dest, src in copies.items()})
(H / 'component.json').write_text(json.dumps(child, sort_keys=True, indent=2) + '\n')
local['component.json'] = str((H / 'component.json').relative_to(R))
p = copy.deepcopy(read(O / 'window-plan.json'))
for key in ('analysis_source_sha256', 'previous_registry_event', 'previous_registry_sha256', 'predecessor',
            'method_checks_sha256', 'live_state_verified_for_new_scope'):
    p.pop(key, None)
for key in ('boot_id', 'registry_path', 'model_assets', 'installed_files'):
    p[key] = bp[key]
p['model_path'] = bp['model_assets']['qwen']['path']
p.update(schema='synapse-lie.hc-down-panel-pair-window.v1', label='lie-hc-down-panel-pair-20261107-r857',
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    method_only_draft=True, predecessor_pending=bp['label'],
    predecessor_pending_plan_sha256=sha(B / 'masked-build-plan.json'),
    cases=['paired-feature'], case_seconds={'paired-feature': 300},
    component_specs=[dict(case='paired-feature', directory='paired-feature', comparison_id=1, binary='fixture',
        plan_file='component.json', plan_sha256=sha(H / 'component.json'), copies=copies,
        function_symbols=symbols)], loaded_images=images,
    local_inputs=local, staged_sha256={n: sha(R / f) for n, f in local.items()},
    staged_sizes={n: (R / f).stat().st_size for n, f in local.items()},
    build_proof_sha256=sha(B / 'post-review/corrected-saved-CPU-artifact-review.json'),
    prior_CPU_static_preparation_sha256=sha(R / 'evidence/q2-ar-prefill-recovery-20261019/r845-hc-down-panel-pair-preparation/preparation.json'),
    hypothesis='Reuse each original F16 input tile across two feature panels with 2/2/1 tail groups. Same native arithmetic, two ordered F32 K16 chains, F32 and RN-half publication. Logical input requests fall by 83886080 bytes per complete operator; not a DRAM or speed claim. Full arrays/FP64/changed graphs/actual modules gate timing.',
    authorization='Standing user authorization for necessary .157 tests, CPU100C and owner-waived leases/ports. One bounded synthetic HC qualification, no model inference/build/install/tuning/cleanup/deployment/future grant.')
p['comparison_contract'].update(payload_alignment=256, arithmetic_oracle_unchanged=True)


def function(source, name):
    n = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == name)
    return ''.join(source.splitlines(keepends=True)[n.lineno - 1:n.end_lineno])


source = (O / 'window-runner.py').read_text()
body = function(source, 'stage_bundle')
a = body.index('    if set(expected) != ')
z = body.index(':\n', a)
source = source.replace(body, body[:a] + '    if set(expected) != ' + repr(set(local)) + body[z:])
body = function(source, 'validate_preflight')
source = source.replace(body, 'def validate_preflight(info,name="fixture"):\n    expected=' +
    repr({'fixture': expected_preflight}) + '\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")\n')
body = function(source, 'validate_scope')
node = next(n for n in ast.parse(body).body[0].body if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
expected = {k: p[k] for k in ast.literal_eval(node.value)}
a = body.index('    expected=')
z = body.index('\n', a)
source = source.replace(body, body[:a] + '    expected=' + repr(expected) + body[z:])
body = function(source, 'main')
source = source.replace(body, edit(body))
(H / 'window-runner.py').write_text(source)
(H / 'external-check.py').write_text((O / 'external-check.py').read_text().replace(
    read(O / 'window-plan.json')['label'], p['label']))
test = edit((O/'test-method.py').read_text())
test = test.replace("OLD=H.parent/'r626-hc-down-buffer-component'", "OLD=H.parent/'r764-hc-down-unroll4-component'")
a = test.index('main=source_function(')
z = test.index('assert ast.dump',a)
test = test[:a]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace('review-hc-down-unroll4-window.py','review-hc-down-panel-pair-window.py')\n"+test[z:]
(H/'test-method.py').write_text(test)
for field, name in (('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                    ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')):
    p[field] = sha(H / name)
p['source_sha256'] = {str((H / name).relative_to(R)): sha(H / name)
    for name in ('prepare-method.py', 'core-case.py', 'review-hc-down-panel-pair-window.py')}
(H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
print(json.dumps(dict(prepared=True, GPU_used=False, stage_files=len(local), full_array_pairs=120,
    FP64_witnesses=216, actual_GPU_qualification=False)))
