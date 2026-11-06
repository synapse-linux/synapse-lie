# SPDX-License-Identifier: MIT
"""Prepare an isolated GPU operator window from the independently closed build."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r777-attention-uniform-keys-component'
BUILD = E / 'r805-q8-generic-cu-build-retry'
LABEL = 'lie-q8-generic-cu-operator-20261106-r806'


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def function(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(source.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])


def replace(source, name, new):
    return source.replace(function(source, name), new.rstrip() + '\n')


def main():
    assert not (H / 'method-draft.json').exists()
    prior = read(BUILD / 'masked-build-plan.json')
    verified = read(BUILD / 'verification.json')
    assert verified['passed'] and verified['external_passed'] and verified['artifact_hashes_verified'] == 243
    run = BUILD / prior['label']
    strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
    assert strong['passed'] and release['passed'] and not release['future_grant']
    assert sha(run / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(run / 'release.json') == verified['release_sha256']
    for name, pin in strong['artifact_hashes'].items():
        assert sha(run / name) == pin, name
    workspace = run / 'workspace'
    proof = read(workspace / 'build/build-receipt.json')
    review = read(run / 'independent-review.json')
    assert proof['passed'] and review['passed'] and proof['actual_CTests'] == 16
    assert not proof['selected_native_recompiled'] and not proof['sentinel_linked']
    binary = workspace / proof['binary']['path']
    assert sha(binary) == proof['binary']['sha256'] == review['binary_sha256']
    checker = workspace / 'build/review/q8_cu_archive_normal'
    assert sha(checker) == strong['artifact_hashes'][str(checker.relative_to(run))]
    local = {'fixture-numerical': str(binary.relative_to(ROOT)),
        'fixture-checker': str(checker.relative_to(ROOT)),
        'core-case.py': str((H / 'core-case.py').relative_to(ROOT)),
        'review.py': str((H / 'review.py').relative_to(ROOT)),
        'review-q8-generic-cu.py': 'tools/qualification/review-q8-generic-cu.py'}
    assert sha(ROOT / local['review-q8-generic-cu.py']) == sha(workspace / local['review-q8-generic-cu.py'])
    image_paths = {'parent': workspace / 'inputs/native-vector.hsaco',
                   'candidate': workspace / 'build/images-candidate/co00.hsaco'}
    images = {}
    for role, path in image_paths.items():
        key = 'native' if role == 'parent' else 'CU_candidate'
        assert sha(path) == proof['roles'][key]['image_sha256']
        local['expected-' + role + '.hsaco'] = str(path.relative_to(ROOT))
        images[role] = dict(bytes=path.stat().st_size, sha256=sha(path))
    for name in ['launch-window.py', 'drive-window.py', 'test-loaded-review.py']:
        with (H / name).open('xb') as stream:
            stream.write((OLD / name).read_bytes())
    child = dict(schema='synapse-lie.q8-generic-cu-operator-case.v1', loaded_images=images,
        mask_sha256={}, numerical_pairs=90, full_FP64_rows=204408, array_records=594,
        graphs=21, changed_input_graph_replays=27, timing_rows=168, model_inference=False)
    p = copy.deepcopy(read(OLD / 'window-plan.json'))
    for key in ['analysis_source_sha256', 'previous_registry_event', 'previous_registry_sha256',
        'predecessor', 'method_checks_sha256', 'live_state_verified_for_new_scope',
        'reader_verification_sha256', 'predecessor_artifact_hashes', 'array_archive_uncompressed_bytes',
        'graph_symbols', 'prior_CPU_static_preparation_sha256']:
        p.pop(key, None)
    p.update(schema='synapse-lie.q8-generic-cu-operator-window.v1', label=LABEL,
        method_only_draft=True, predecessor_pending=prior['label'],
        predecessor_pending_plan_sha256=sha(BUILD / 'masked-build-plan.json'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        local_inputs=local, staged_sha256={name: sha(ROOT / path) for name, path in local.items()},
        staged_sizes={name: (ROOT / path).stat().st_size for name, path in local.items()},
        preflight_identities={'fixture-numerical': read(workspace / 'build/masked-build-info.stdout')},
        child_plans={'numerical': child},
        child_plan_sha256={'numerical': hashlib.sha256((json.dumps(child, sort_keys=True, indent=2) + '\n').encode()).hexdigest()},
        loaded_images={'numerical': images}, case_image_files={role: 'expected-' + role + '.hsaco' for role in images},
        expected_image_sha256={'expected-' + role + '.hsaco': value['sha256'] for role, value in images.items()},
        installed_files=prior['installed_files'], boot_id=prior['boot_id'], model_assets=prior['model_assets'],
        registry_path=prior['registry_path'], fixture_argv={'numerical': ['../fixture-numerical', '--qualify', 'arrays.bin.gz']},
        CPU_review_requires=[], archive_limits=dict(compressed_bytes=1024**3, total_collected_bytes=2 * 1024**3),
        operation_contract=dict(variant_axis='CU versus WGP scheduling mode only', wave=32,
            numerical_pairs=90, full_FP64_rows=204408, graphs=21, changed_input_graph_replays=27,
            timing_rows=168, array_records=594, reached_timed_shapes=[[2560,6144],[2560,640],
                [2560,2560],[10240,2560],[512,2560],[128,2560]], boundary_shapes=[[13,96],[1,32],[17,544]],
            encoded_operands='Original Q8_0 and Q8_1 bytes; independent C17 fixture and full-array reader',
            instruction_bytes_exact=True, arithmetic_changed=False, precision_changed=False,
            native_control_exact=True, original_weights_read=False),
        numerical_contract=dict(exactness_class='exact-to-native-bits', pair_abs=0, pair_rel=0,
            independent_C17_FP64_all_rows=True, immutable_operand_guards=True,
            all_changed_graph_and_timed_arrays_checked=True, no_model_quality_claim=True),
        comparison_contract=dict(scope='Consumer operator over fixed already-encoded operands; not quantizer or model PP/TG',
            routes=['eager','graph'], rounds_per_cell=14, warmup_rounds=2, measured_pairs_per_cell=12,
            conditioning_calls_per_arm=24, measured_calls_per_arm=96, rotating_banks=3,
            alternating_AB_BA=True, all_samples_retained=True, minimum_gain_threshold=None,
            shape_promotion_requires_model_qualification=True),
        image_role_purpose={'numerical':'Imported selected native module and independently audited CU module; WGP sentinel excluded'},
        build_proof_sha256=sha(workspace / 'build/build-receipt.json'),
        raw_array_collection='Full compressed array archive collected and hash-verified; no model or weight payload',
        hypothesis='Change only compiler CU/WGP scheduling mode for the reached generic Q8 consumer. Preserve native instructions, arithmetic, row planner, input binding, shapes and output order; compare fixed encoded operands before any model selection.',
        authorization='Standing user .157 optimization authorization. One bounded original-byte Q8 synthetic operator qualification, CPU100C, owner-waived FDs/ports. No build, model inference/payload hash/conversion, install, tuning, cleanup, deployment, default promotion or future grant.')
    p['source_sha256'] = {str((ROOT / path).relative_to(ROOT)): sha(ROOT / path)
                          for path in local.values() if (ROOT / path).suffix == '.py'}
    source = (OLD / 'window-runner.py').read_text()
    original = function(source, 'stage_bundle')
    at = original.index('    if set(expected) != ')
    end = original.index(':\n', at)
    source = replace(source, 'stage_bundle', original[:at] + '    if set(expected) != ' + repr(set(local)) + original[end:])
    original = function(source, 'validate_scope')
    node = next(n for n in ast.parse(original).body[0].body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'expected' for t in n.targets))
    keys = set(ast.literal_eval(node.value)) - {'array_archive_uncompressed_bytes', 'graph_symbols'}
    keys.add('archive_limits')
    expected = {key: p[key] for key in sorted(keys)}
    at = original.index('    expected=')
    end = original.index('\n', at)
    source = replace(source, 'validate_scope', original[:at] + '    expected=' + repr(expected) + original[end:])
    source = replace(source, 'validate_preflight', 'def validate_preflight(info,name):\n    expected=' +
        repr(p['preflight_identities']) + '\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
    (H / 'window-runner.py').write_text(source.rstrip() + '\n')
    (H / 'external-check.py').write_text((OLD / 'external-check.py').read_text().replace(read(OLD / 'window-plan.json')['label'], LABEL))
    test = (OLD / 'test-method.py').read_text()
    test = test.replace("OLD=H.parent/'r705-q8-fixed6144-component'", "OLD=H.parent/'r777-attention-uniform-keys-component'")
    assert "'replay.py'" in test
    test = test.replace("'replay.py'", "'collect.py'")
    (H / 'test-method.py').write_text(test)
    for field, name in [('runner_source_sha256','window-runner.py'), ('launcher_sha256','launch-window.py'),
                         ('local_driver_sha256','drive-window.py'), ('external_checker_sha256','external-check.py')]:
        p[field] = sha(H / name)
    (H / 'method-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
    print(json.dumps(dict(prepared=True, GPU_used=False, staged_files=len(local),
        selected_native_and_candidate_recompiled=False, numerical_pairs=90, timing_rows=168)))


if __name__ == '__main__':
    main()
