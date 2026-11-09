# SPDX-License-Identifier: MIT
"""Bind the new masked build payload to retained recipes; execute no build."""
import copy
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
R = H.parents[1]
sys.path.insert(0, str(R / 'tools/qualification'))
import qwen_f32_stack_build as builder

read = lambda path: json.loads(path.read_bytes())
BASE = R / ('evidence/q2-ar-prefill-recovery-20261019/'
            'r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886')


def main():
    assert not (H / 'build-method-delivery.json').exists()
    builder.require_masked()
    recipe_path = H / 'original-f32-build-recipes-full-deps-current.json'
    client_path = H / 'numerical-client-full-deps-current.json'
    assert builder.sha(recipe_path) == builder.RECIPE_SHA
    assert builder.sha(client_path) == builder.CLIENT_SHA
    recipe, client = read(recipe_path), read(client_path)
    previous = H / 'explicit-build-input-preparation.json'
    expected = copy.deepcopy(read(previous)['explicit_recipe_file_inputs'])
    original = H / 'build-method-initial-binding-failure.json'
    failure = read(original)
    assert failure['actual_exit_code'] == 1 and failure['original_preparation_sha256'] == builder.sha(previous)
    assert failure['builder_source_sha256'] == builder.sha(R / 'tools/qualification/qwen_f32_stack_build.py')
    # These are symbolic future output coordinates, never target file accesses.
    source = Path('/tmp/lie-original-f32-build-method-coordinate')
    out = source / 'build'
    required = builder.explicit_inputs(recipe, client, source, out)
    assert sorted(required - set(expected)) == failure['missing_actual_recipe_coordinates']
    assert not set(expected) - required

    strong = read(BASE / 'strong-closure.json')
    assert builder.sha(BASE / 'strong-closure.json') == recipe['parent_strong_sha256']
    parent_plan_path = BASE / 'plan.json'
    assert builder.sha(parent_plan_path) == strong['artifact_hashes']['plan.json']
    assert builder.sha(parent_plan_path) == '5a3a6692eaf00b20b012e5d96c5fe28e32fb77f9e9e9ab2ebf3aadd83f252a41'
    parent_plan = read(parent_plan_path)
    archive = recipe['matched_arms']['parent']['copy_archive']
    assert archive['source_sha256'] == strong['artifact_hashes']['workspace/build/model/libgufo_qwen38_flash_next.a']
    expected[archive['read_only_source']] = dict(expected_sha256=archive['source_sha256'],
        basis='Exact retained R886 model archive used by numerical-client link',
        fresh_exact_file_hash_observed=False, used_by=['numerical-client:link'])
    for name in ('/usr/bin/c++', '/usr/bin/cc'):
        rows = [row for row in parent_plan['installed_files'] if row['path'] == name]
        assert len(rows) == 1
        expected[name] = dict(expected_sha256=rows[0]['sha256'], bytes=rows[0]['bytes'],
            basis='Recorded driver in exact admitted R886 plan; fresh target check still required',
            fresh_exact_file_hash_observed=False, used_by=['compiler-driver'])
    assert required == set(expected) and len(required) == 123
    updated = dict(schema='lie.original-F32-explicit-build-inputs.v1',
        status='LOCAL_PREPARATION_NOT_ADMITTED', previous_preparation_sha256=builder.sha(previous),
        retained_parent_plan_sha256=builder.sha(parent_plan_path),
        expected_file_inputs=expected, unique_explicit_file_inputs=len(expected),
        all_fresh_target_hashes_verified=False, heavyweight_rocblas_hash_still_deferred=True,
        implicit_toolchain_and_runtime_dependencies_not_yet_qualified=True,
        remote_build_or_stage=False, GPU_used=False, future_grant=False)
    with (H / 'explicit-build-inputs-current.json').open('x') as target:
        json.dump(updated, target, indent=2);target.write('\n')

    materialized = []
    for arm in builder.ARMS:
        row = recipe['matched_arms'][arm]
        args = builder.substitute(row['compile']['argv'], out, source)
        before = list(args)
        discover = builder.preprocessing(args, out / arm / 'headers-before.d')
        assert args == before and args.count('-O2') == 2 and '-std=c++20' in args
        assert '-MD' in args and '-MMD' not in args
        assert discover.count('-M') == 1 and '-o' not in discover and '-c' not in discover
        materialized.append(dict(arm=arm, role='compile', argv=args,
                                 cwd=row['compile']['cwd'], executed=False))
        assert [entry['name'] for entry in row['link']] == ['link-normal-' + role for role in builder.CLIENTS]
        for role, link in zip(builder.CLIENTS, row['link'], strict=True):
            args = builder.substitute(link['argv'], out, source)
            assert str(out / arm / 'libgufo_qwen38_flash_next.a') in args
            assert Path(args[args.index('-o') + 1]).is_relative_to(out / arm)
            materialized.append(dict(arm=arm, role=role, argv=args, cwd=link['cwd'], executed=False))

    real_deps = {}
    for role in builder.CLIENTS:
        path = BASE / ('workspace/build/model/' + role + '-link.d')
        assert builder.sha(path) == strong['artifact_hashes'][str(path.relative_to(BASE))]
        cwd = recipe['matched_arms']['parent']['link'][builder.CLIENTS.index(role)]['cwd']
        paths = builder.dependencies(path, cwd)
        assert paths and not any(name.endswith(':') for name in paths)
        real_deps[role] = dict(dependency_file_sha256=builder.sha(path),
            parsed_dependency_paths=len(paths), remote_files_read_or_hashed=False)
    model_images = [pin for name, pin in sorted(strong['artifact_hashes'].items())
                    if name.startswith('review-images-server/') and name.endswith('.hsaco')]
    assert len(model_images) == 39
    relocatable_path = H / 'client-relocatable-link-audit.json'
    relocatable = read(relocatable_path)
    assert relocatable['passed'] and relocatable['actual_embedded_images'] == 6
    assert relocatable['retained_build_strong_sha256'] == recipe['parent_strong_sha256']
    fixture_images = list(builder.Counter(relocatable['actual_image_sha256_counts']).elements())
    assert len(fixture_images) == 6
    builder.check_images(fixture_images, fixture_images)

    thermal = read(H / 'build-method-thermal/result.json')
    log = (H / 'build-method-thermal/command.log').read_text()
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0
    assert 'Ran 9 tests' in log and log.rstrip().endswith('OK')
    source_files = [R / 'tools/qualification/qwen_f32_stack_build.py',
                    R / 'tools/qualification/test-qwen-f32-stack-build.py', Path(__file__)]
    record = dict(schema='lie.original-F32-build-payload-method-delivery.v1', passed=True,
        source_sha256={str(path.relative_to(R)): builder.sha(path) for path in source_files},
        initial_failed_binding_preserved_sha256=builder.sha(original),
        updated_explicit_input_record_sha256=builder.sha(H / 'explicit-build-inputs-current.json'),
        exact_prepared_loader_recipe_sha256=builder.RECIPE_SHA,
        exact_prepared_client_recipe_sha256=builder.CLIENT_SHA,
        actual_CPU_unit_methods=9, actual_CPU_unit_exit_code=0,
        test_thermal_result_sha256=builder.sha(H / 'build-method-thermal/result.json'),
        peak_local_test_cpu_sensor_c=max(thermal['peak_c'].values()),
        literal_file_inputs_before=120, required_literal_file_inputs=123,
        original_preparation_unchanged=True, passing_CPU_tests_not_rerun=True,
        matched_recipe_coordinates=materialized, real_retained_ld_dependency_records=real_deps,
        model_expected_image_sha256=model_images,
        fixture_expected_image_sha256=fixture_images,
        fixture_image_basis_sha256=builder.sha(relocatable_path),
        build_keeper_freezer_and_fresh_target_input_manifest_wired=False,
        actual_target_build_or_link=False, actual_GPU_loaded_images_verified=False,
        numerical_or_quality_or_performance_qualified=False,
        live_Mini_or_harness_changed=False, new_target_access=False,
        new_GPU_work=False, future_grant=False)
    with (H / 'build-method-delivery.json').open('x') as target:
        json.dump(record, target, indent=2);target.write('\n')
    print(json.dumps(dict(passed=True, CPU_unit_methods=9, required_literal_file_inputs=123,
        model_expected_images=39, fixture_expected_images=6, actual_target_build=False,
        initial_failed_binding_preserved=True, passing_tests_rerun=False)))


if __name__ == '__main__':
    main()
