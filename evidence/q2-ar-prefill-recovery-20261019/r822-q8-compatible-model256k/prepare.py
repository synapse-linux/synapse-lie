# SPDX-License-Identifier: MIT
"""Bind the ABI-compatible R821 matched pair without changing the canonical corpus walker."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
OLD = E / 'r758-q8-cu-normal-model256k'
BUILD = E / 'r821-q8-compatible-model-build'
LABEL = 'lie-q8-compatible-model256k-20261106-r822'
SCHEMA = 'synapse-lie.q8-compatible-model256k.v1'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def function(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(True)[node.lineno - 1:node.end_lineno])


def replace_function(text, name, new):
    old = function(text, name)
    assert text.count(old) == 1
    return text.replace(old, new.rstrip() + '\n', 1)


def main():
    assert not (H / 'method-draft.json').exists(), 'No implicit overwrite of a qualified method'
    old = read(OLD / 'window-plan.json')
    build_plan = read(BUILD / 'masked-build-plan.json')
    br = BUILD / build_plan['label']
    verified, result = read(BUILD / 'verification.json'), read(BUILD / 'analysis.json')
    receipt = br / 'workspace/build/build-receipt.json'
    build = read(receipt)
    assert verified['passed'] and verified['external_passed'] and result['passed']
    assert build['passed'] and build['actual_CTests'] == 13 and build['numerical_GPU_compilations'] == 0
    assert result['six_linked_clients_with_40_exact_images_each']
    assert result['selected_parent_contract_inverse_exact'] and result['untouched_archive_members_exact']
    assert sha(receipt) == result['build_receipt_sha256']
    binaries = {arm: R / result['binaries'][arm]['captured']['path'] for arm in ('control', 'candidate')}
    for arm, path in binaries.items():
        assert sha(path) == result['binaries'][arm]['captured']['sha256']
    operator_plan = read(E / 'r806-q8-generic-cu-operator/window-plan.json')
    images = {role: R / operator_plan['local_inputs']['expected-' + role + '.hsaco']
              for role in ('parent', 'candidate')}
    assert sha(images['parent']) == 'c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e'
    assert sha(images['candidate']) == build['candidate_image_sha256']
    specs = copy.deepcopy(old['case_specs'])
    for s in specs[:2]:
        s.update(start=8192, maximum=8192, tg=4,
                 name='profile-' + ('candidate' if s['candidate'] else 'control') + '-8192')
    p = copy.deepcopy(old)
    for key in ('predecessor', 'analysis_source_sha256', 'method_checks_sha256',
                'previous_registry_event', 'previous_registry_sha256'):
        p.pop(key, None)
    native = 'void lie::qwen_hip::vector::mul_mat_vec_q8<1, false, 1, false, false, true, 1, false>(void const*, void const*, lie::hip_formats::block_q8_1 const*, float*, unsigned int, unsigned int, unsigned int, unsigned int)'
    candidate = native.replace('::mul_mat_vec_q8<', '::mul_mat_vec_q8_generic_cu<')
    sources = ['src/gpu_graphs.c', 'src/models/qwen_kernel_plan.c',
               'src/models/qwen_q8_generic_cu.c', 'src/models/qwen_q8_generic_cu_submit.c',
               'include/lie/qwen_q8_generic_cu.h', 'include/lie/gpu_graphs.h',
               'include/lie/qwen_matrix.h', 'adapters/gufo_matrix_plan.hpp',
               'kernels/hip/qwen_flash/q8_generic_cu_residency.hip',
               'tools/qualification/q8-generic-cu-model-compose.py',
               'tools/qualification/q8-generic-cu-model-build.py']
    sources = sorted(set(sources) | set(read(BUILD / 'preparation.json')['source_changes']))
    assert result['legacy_helper_signatures_preserved']
    assert result['retained_original_strong_executor_symbols'] == 61
    assert result['compiled_executor_strong_symbols'] == 64
    assert all(arm['all_original_strong_executor_symbols_preserved'] for arm in build['retained_executor_ABI'].values())
    pins = {name: sha(R / name) for name in sources}
    exported = read(BUILD / 'preparation.json')
    assert all(exported['source_changes'][name] == digest for name, digest in pins.items())
    p.update(label=LABEL, schema=SCHEMA, method_only_draft=True,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        source_sha256=pins, current_source_sha256=pins,
        base_preparation_receipt=str(receipt.relative_to(R)),
        base_preparation_receipt_sha256=sha(receipt), build_receipt_sha256=sha(receipt),
        candidate_binary_sha256=sha(binaries['candidate']), control_binary_sha256=sha(binaries['control']),
        native_kernel=native, candidate_kernel=candidate,
        expected_image={role: dict(bytes=path.stat().st_size, sha256=sha(path)) for role, path in images.items()},
        cases=[s['name'] for s in specs], case_specs=specs,
        profile_depths=[8192], profile_output_tokens=4,
        expected_target_dispatch_counts=dict(calls=488, candidate_calls=228,
            phase='ordinary AR', forwards=4, first_body='eager', following_bodies='capture then replay'),
        case_seconds={s['name']: (900 if s['profiled'] else 1500) for s in specs},
        candidate_is_normal_default=False, normal_default_changed=False,
        normal_selected='R757', control_is_saved_selected_R718=False,
        control_is_matched_R821_over_R757=True, normal_artifact_promoted=False,
        selector='Private same-source R821 macro0/1 over selected R757; shared C17 route policy; no selection environment override.',
        hypothesis='Retain only qualified Q8 generic CU shapes and execution routes; reject large-K CU and preserve prefill/MTP/native fallback.',
        isolation='Two 8K TG4 diagnostic traces; two full-process warmups; four ABBA walks through every physical 2K frontier to256K. PP2048/chunk2048/TG128,C1AR,noMTP,unchanged corpus/cache/checkpoint/capacity/Yarn2.',
        qualification='R806 complete arrays/FP64/changed graphs;R815 actual C17 graph/caller/observer controls;R821 matched model host links/13CTests/retained61ABI/40full GPU images each. Actual model selection and speed remain unproven.',
        predecessor_pending=build_plan['label'], predecessor_pending_plan_sha256=sha(BUILD / 'masked-build-plan.json'),
        compiled_source_receipt=str((BUILD / 'preparation.json').relative_to(R)),
        compiled_source_receipt_sha256=sha(BUILD / 'preparation.json'),
        authorization='Standing user authorization for .157 optimization tests,CPU100C,GLM off. Original five FD and port checks owner-waived. One frozen matched R821 model qualification;no install,tuning,foreign cleanup,model hash/conversion,build,production promotion or future grant.')
    critical = ['workspace/build/build-receipt.json', 'independent-review.json']
    for arm in ('control', 'candidate'):
        critical.append('workspace/' + build['binaries'][arm]['captured']['path'])
    strong = read(br / 'strong-closure.json')
    p['predecessor_artifact_hashes'] = {name: strong['artifact_hashes'][name] for name in critical}
    for name, digest in p['predecessor_artifact_hashes'].items():
        assert sha(br / name) == digest
    for name in ('core-case.py', 'walk-review.py', 'review.py', 'storage-inspect.py',
                 'window_progress.py', 'created-storage.json', 'launch-window.py', 'drive-window.py',
                 'external-check.py', 'window-runner.py', 'test-method.py', 'bootstrap.json', 'collect.py'):
        text = (OLD / name).read_text().replace(old['label'], LABEL).replace(old['schema'], SCHEMA)
        (H / name).write_text(text)
    function_specs = 'def expected_specs():\n return ' + repr(specs) + '\n'
    for name in ('review.py', 'window-runner.py'):
        text = replace_function((H / name).read_text(), 'expected_specs', function_specs)
        (H / name).write_text(text)
    text = (H / 'review.py').read_text()
    for a, b in [('output_limit=1)', "output_limit=s['tg'])"),
                 ("j['output_tokens']==1 and len(j['output_ids'])==1 and type(j['output_ids'][0])is int and 0<=j['output_ids'][0]<248320", "j['output_tokens']==s['tg'] and len(j['output_ids'])==s['tg'] and all(type(v)is int and 0<=v<248320 for v in j['output_ids'])"),
                 ("j['output_ids']==p['output_witness'][0][:1]", "j['output_ids']==p['output_witness'][0][:s['tg']]"),
                 ("p['candidate_is_normal_default']is True", "p['candidate_is_normal_default']is False"),
                 ("p['profile_depths']==[262144]", "p['profile_depths']==[8192]"),
                 ("[:1]\n return dict(passed=True", "[:p['profile_output_tokens']]\n return dict(passed=True"),
                 ("b['all38_selected_GPU_images_exact']", "b['all40_selected_GPU_images_exact']"),
                 ("normal_control_has_no_private_module=True", "normal_control_has_no_private_module=False")]:
        assert a in text, a
        text = text.replace(a, b)
    text = text.replace("return dict(HC_preparation=hc_ready(r,stem,p),", "return dict(catalog=P.catalog_check([json.loads(line) for line in (r/(stem+'.jsonl')).read_text().splitlines()],spec['candidate'],json.loads((r/'binding.json').read_text())),HC_preparation=hc_ready(r,stem,p),")
    (H / 'review.py').write_text(text)
    profile = (OLD / 'profile-review.py').read_text()
    helpers = '\n\n'.join(function(profile, name) for name in ('sha', 'totals', 'duration_map', 'geometry'))
    (H / 'profile-review.py').write_text('# SPDX-License-Identifier: MIT\nimport collections,csv,hashlib\nfrom pathlib import Path\n' + helpers + '\n\n' + (H / 'profile-method.py').read_text())
    # The reference catalog is selected R757, not the older R758 control.
    parent_rows = [json.loads(line) for line in (OLD / old['label'] / '1-profile-candidate-262144.jsonl').read_text().splitlines()]
    catalog, = [x['kernel_plan'] for x in parent_rows if x['event'] == 'kernel_dispatch']
    binding = dict(passed=True, shared_frontends=True, C17_phase_owner=True,
        all40_selected_GPU_images_exact=True, accepted_full_function_metadata_exact=True,
        actual_host_call_chain_verified=True, complete_model_overhead_included=True,
        build_receipt_sha256=sha(receipt),
        binary_sha256_by_arm={'OFF': sha(binaries['control']), 'ON': sha(binaries['candidate'])},
        new_precision_narrowing=False, new_quantization=False,
        native_kernel=native, candidate_kernel=candidate, expected_image=p['expected_image'],
        selected_parent_catalog=catalog, model_launch_verified=False,
        control_capture_roles_alias_same_native=True)
    (H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
    (H / 'reference-frontiers.json').write_bytes((OLD / 'reference-frontiers.json').read_bytes())
    inputs = dict(old['local_inputs'])
    for name in inputs:
        if (H / name).is_file():
            inputs[name] = str((H / name).relative_to(R))
    for arm, path in binaries.items():
        inputs['qwen-' + arm] = str(path.relative_to(R))
    for role, path in images.items():
        inputs['expected-' + role + '.hsaco'] = str(path.relative_to(R))
    p.update(local_inputs=inputs, staged_sha256={n: sha(R / f) for n, f in inputs.items()},
             staged_sizes={n: (R / f).stat().st_size for n, f in inputs.items()})
    runner = (H / 'window-runner.py').read_text()
    node = next(n for n in ast.parse(runner).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_scope')
    fixed = next(n for n in node.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'fixed' for t in n.targets))
    keys = set(ast.literal_eval(fixed.value)) | {'profile_output_tokens', 'control_is_matched_R821_over_R757'}
    lines = runner.splitlines(True)
    lines[fixed.lineno - 1:fixed.end_lineno] = ['    fixed = ' + repr({k: p[k] for k in sorted(keys)}) + '\n']
    (H / 'window-runner.py').write_text(''.join(lines))
    for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                        ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
        p[field] = sha(H / name)
    (H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
    for f in H.glob('*.py'):
        ast.parse(f.read_bytes(), filename=str(f))
    print(json.dumps(dict(passed=True, method_prepared=True, model_or_GPU_started=False,
        physical_frontiers=128, full_output_streams=768, diagnostic_tokens=4,
        matched_build='R821', source_changed=False, normal_promoted=False)))


if __name__ == '__main__':
    main()
