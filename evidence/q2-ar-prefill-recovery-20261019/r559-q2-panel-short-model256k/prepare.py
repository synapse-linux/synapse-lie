# SPDX-License-Identifier: MIT
"""Prepare the full-context automatic short-consumer comparison; no GPU use."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
OLD = E / 'r555-q2-panel-model256k'
PREV = E / 'r557-q2-panel-residency8k'
BUILD = E / 'r558-q2-panel-short-policy'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def function(source, name, replacement):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + replacement + '\n\n' + ''.join(lines[node.end_lineno:])


def write(name, value):
    (H / name).write_text(json.dumps(value, indent=2) + '\n')


assert not (H / 'method-draft.json').exists()
receipt = R / 'docs/development/validation/qwen-q2-panel-short-policy-2026-10-29.json'
b, build = read(receipt), read(BUILD / 'bound-build-receipt.json')
assert b['passed'] and b['actual_body_CPU_normal_ASan_UBSan_LSan_passed'] and b['all37_saved_GPU_images_byte_exact']
for group in [b['implementation_sha256'], build['source_dependency_sha256']]:
    for name, digest in group.items():
        assert sha(R / name) == digest, name
for row in b['binaries'].values():
    assert sha(R / row['path']) == row['sha256']
assert read(PREV / 'verification.json')['passed'] and read(PREV / 'independent-exact-CPU-replay.json')['passed']
p = read(OLD / 'window-plan.json')
prior = read(PREV / 'window-plan.json')
label = 'lie-q2-panel-short-model256k-20261029-r559'
for name in ['walk-review.py', 'reference-frontiers.json', 'created-storage.json', 'storage-inspect.py',
             'window_progress.py', 'launch-window.py', 'drive-window.py', 'collect.py', 'external-check.py',
             'replay.py', 'observe.py']:
    (H / name).write_text((OLD / name).read_text().replace(p['label'], label))
for role in ['parent', 'candidate']:
    source = OLD / ('expected-' + role + '.hsaco')
    assert sha(source) == p['expected_image'][role]['sha256']
    (H / source.name).write_bytes(source.read_bytes())
p.pop('predecessor')
for key in ['previous_registry_event', 'previous_registry_sha256', 'method_checks_sha256', 'analysis_source_sha256', 'previous_failed_scope']:
    p.pop(key, None)
p.update(schema='synapse-lie.q2-panel-short-model256k.v1', label=label, method_only_draft=True,
         predecessor_pending=prior['label'], predecessor_pending_plan_sha256=sha(PREV / 'window-plan.json'),
         source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
         source_has_frozen_uncommitted_qualification_updates=True,
         control_binary_sha256=b['binaries']['captured']['sha256'], candidate_binary_sha256=b['binaries']['captured']['sha256'],
         build_receipt_sha256=sha(receipt), hip_fatbin_sha256=b['hip_fatbin_sha256'],
         source_sha256=b['implementation_sha256'], source_dependencies_sha256=build['source_dependency_sha256'],
         variant_environment_by_arm={'OFF': '0', 'ON': None}, candidate_uses_automatic_default=True,
         panel_context_scope=[2048, 8192], candidate_panel_calls_per_profile=192,
         candidate_native_calls_per_profile=5952, control_native_calls_per_profile=6144,
         hypothesis='One shared C17consumer context policy:automatic panels only for ordinary2048-token chunks at physical2K..8K;native later/decode. Preserve all48mirrors/loans and charge long-context memory/preparation.',
         isolation='Same exact R558binary/path and original corpus/capacity/cache;OFFexplicit0 versus automatic default with selector absent. Two separate256K/TG1profiles,two full-process warmups,four full256KABBA walks. No new numerical image.',
         prior_model_evidence={'R555': 'Full-panel aggregate-1.669%,paired signs oppose;retain complete original record.',
                               'R557': 'Short same-binary netPP+0.885790%,6/6pairs/allfourcells positive;memory-native control-0.114441%.'})
p['expected_build_info'] = {name: build['masked_preflight_identities']['captured'] for name in ['qwen-control', 'qwen-candidate']}
p['qualification']['numerics'] = 'Saved R551 complete operator/FP64;R558actual-body CPU/sanitizer context and lifetime checks. Require every full128-ID vector,physical input and actual192panel/5952native candidate consumers versus6144native control.'
binding = read(OLD / 'binding.json')
binding.update(build_receipt_sha256=p['build_receipt_sha256'], binary_sha256=p['candidate_binary_sha256'],
               additional_qualified_image_sha256=build['additional_image_sha256'],
               automatic_short_policy=True, panel_context_scope=p['panel_context_scope'])
write('binding.json', binding)

case = (OLD / 'core-case.py').read_text()
case = case.replace(" env[p['selector']]='1'if spec['candidate']else'0'",
                    " if not spec['candidate']:env[p['selector']]='0'")
assert "env[p['selector']]='1'" not in case
(H / 'core-case.py').write_text(case)
review = (OLD / 'review.py').read_text()
review = function(review, 'environment', '''def environment(index,p,r):
 s=expected_specs()[index];stem=str(index)+'-'+s['name']
 env=dict(p['fixed_environment'],LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(r/(stem+'-images')),LIE_DIAG_IQ2_NARROW_COMMIT='0')
 assert p['selector']not in env
 if not s['candidate']:env[p['selector']]='0'
 return env''')
review = review.replace("assert panel['state']=='ready'and panel['slots']", "assert panel['consumer']=='short-prefill'\n  assert panel['state']=='ready'and panel['slots']")
review = review.replace('synapse-lie.q2-panel-model256k.v1', p['schema'])
review = review.replace("{'OFF':'0','ON':'1'}", "{'OFF':'0','ON':None}")
review = review.replace("assert p['profile_depths']==[262144]", "assert p['profile_depths']==[262144]and p['panel_context_scope']==[2048,8192]\n assert p['candidate_uses_automatic_default']is True and b['automatic_short_policy']is True")
(H / 'review.py').write_text(review)
profile = (OLD / 'profile-review.py').read_text()
profile = profile.replace(" native=plan['kernel_names']['parent'];", " assert plan['panel_context_scope']==[2048,8192]\n native=plan['kernel_names']['parent'];", 1)
profile = profile.replace('selected=panel if candidate else native', 'panel_selected=candidate and 2048<=frontier<=8192\n  selected=panel if panel_selected else native')
profile = profile.replace('counts[native if candidate else panel]', 'counts[native if panel_selected else panel]')
profile = profile.replace('if candidate:assert norm.pop(panel)', 'if panel_selected:assert norm.pop(panel)')
profile = profile.replace('panel_selected=candidate,native_calls=', 'panel_selected=panel_selected,native_calls=')
profile = profile.replace(' prefill=[row for chunk in chunks for row in chunk]',
    " assert sum(x['panel_calls']for x in proofs)==(192 if candidate else 0)\n assert sum(x['native_calls']for x in proofs)==(5952 if candidate else 6144)\n prefill=[row for chunk in chunks for row in chunk]")
(H / 'profile-review.py').write_text(profile)
names = ['binding.json', 'core-case.py', 'created-storage.json', 'expected-candidate.hsaco', 'expected-parent.hsaco',
         'profile-review.py', 'reference-frontiers.json', 'review.py', 'storage-inspect.py', 'walk-review.py', 'window_progress.py']
p['local_inputs'] = {name: str((H / name).relative_to(R)) for name in names}
p['local_inputs'].update({'qwen-control': b['binaries']['captured']['path'], 'qwen-candidate': b['binaries']['captured']['path'],
                          'tokens.json': read(OLD / 'window-plan.json')['local_inputs']['tokens.json']})
p['staged_sha256'] = {name: sha(R / path) for name, path in p['local_inputs'].items()}
p['staged_sizes'] = {name: (R / path).stat().st_size for name, path in p['local_inputs'].items()}
runner = (OLD / 'window-runner.py').read_text()
node = next(n for n in ast.parse(runner).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
scope = ast.get_source_segment(runner, node)
assign = next(n for n in ast.parse(scope).body[0].body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
fixed = {key: value for key, value in p.items() if key not in ['method_only_draft', 'predecessor_pending', 'predecessor_pending_plan_sha256',
         'local_inputs', 'staged_sha256', 'staged_sizes', 'source_commit', 'source_has_frozen_uncommitted_qualification_updates',
         'source_sha256', 'source_dependencies_sha256', 'runner_source_sha256', 'launcher_sha256', 'local_driver_sha256', 'external_checker_sha256']}
lines = scope.splitlines(keepends=True)
lines[assign.lineno-1:assign.end_lineno] = ['    fixed = ' + repr(fixed) + '\n']
runner = function(runner, 'validate_scope', ''.join(lines))
(H / 'window-runner.py').write_text(runner)
for key, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                  ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
    p[key] = sha(H / name)
write('method-draft.json', p)
for path in H.glob('*.py'):
    compile(path.read_text(), str(path), 'exec')
print(json.dumps(dict(prepared=True, GPU_used=False, model_processes=8, measured_frontiers=512,
                     warmup_frontiers=256, diagnostic_frontiers=2, automatic_default_without_override=True)))
