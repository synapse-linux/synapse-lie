# SPDX-License-Identifier: MIT
"""Independently inspect matched loader build artifacts; never run a client."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import qwen_f32_stack_build as builder
from hip_codeobjects import extract_codeobjects


def require(value, message):
    if not value:
        raise ValueError(message)


def receipt_contract(receipt, contract):
    require(receipt.get('passed') is True and receipt.get('GPU_masked') is True,
            'Actual masked build did not complete')
    for key in ('GPU_used', 'model_inference', 'future_grant', 'GPU_numerical_units_recompiled',
                'actual_loaded_images_verified', 'dynamic_runtime_closure_verified',
                'numerical_or_quality_or_performance_qualified', 'normal_default_changed'):
        require(receipt.get(key) is False, 'Unexpected build qualification claim: ' + key)
    require(receipt.get('exactly_one_host_archive_member_changed_per_arm') is True and
            receipt.get('all_39_model_numerical_images_exact') is True,
            'Missing matched build postconditions')
    require(set(receipt.get('arms', {})) == set(builder.ARMS), 'Missing matched loader arm')
    for arm in builder.ARMS:
        data = receipt['arms'][arm]
        require(set(data.get('clients', {})) == set(builder.CLIENTS), 'Missing linked client')
        archive = data.get('archive', {})
        require(archive.get('changed_members') == ['device_model.cpp.o'] and
                archive.get('other_members_exact') is True, 'Unexpected archive mutation')
        for client in data['clients'].values():
            builder.check_images(client['embedded_image_sha256'], contract['expected_model_image_sha256'])
    numerical = receipt.get('numerical_client', {})
    require(numerical.get('private_loader_exercised') is False and numerical.get('GPU_executed') is False,
            'Numerical fixture wrongly claims loader or GPU execution')
    builder.check_images(numerical['embedded_image_sha256'], contract['expected_fixture_image_sha256'])


def expected_commands(recipe, client, root):
    """Reconstruct the literal commands from the immutable admitted recipes."""
    out = root / 'build'
    rows = []
    def add(name, argv, cwd=root):
        rows.append(dict(name=name, argv=[str(arg) for arg in argv], cwd=str(cwd)))
    for arm in builder.ARMS:
        folder = out / arm
        data = recipe['matched_arms'][arm]
        args = builder.substitute(data['compile']['argv'], out, root)
        add('discover-loader-headers', builder.preprocessing(args, folder / 'headers-before.d'), data['compile']['cwd'])
        add('compile-loader', args, data['compile']['cwd'])
        add('loader-sections', ['/usr/bin/readelf', '-SW', folder / 'device_model.cpp.o'])
        add('loader-symbols', ['/usr/bin/nm', '-C', folder / 'device_model.cpp.o'])
        old = data['copy_archive']['read_only_source']
        new = folder / 'libgufo_qwen38_flash_next.a'
        add('archive-members-before', ['/usr/bin/ar', 't', old])
        add('archive-bind-loader', ['/usr/bin/ar', 'r', new, folder / 'device_model.cpp.o'])
        add('archive-members-after', ['/usr/bin/ar', 't', new])
        for index, member in enumerate(recipe['actual_parent_archive_member_order']):
            add('archive-member-after-' + str(index), ['/usr/bin/ar', 'p', new, member])
            if member != 'device_model.cpp.o':
                add('archive-member-before-' + str(index), ['/usr/bin/ar', 'p', old, member])
        for role, entry in zip(builder.CLIENTS, data['link'], strict=True):
            args = builder.substitute(entry['argv'], out, root)
            add('link-' + role, args, entry['cwd'])
            binary = Path(args[args.index('-o') + 1])
            add('masked-' + role, [binary, '--help'] if role == 'server' else
                [binary, '--suite', 'core', '--build-info'])
    for role in ('compile', 'link'):
        add(role, builder.substitute(client[role]['argv'], out, root), client[role].get('cwd', root))
    return rows


def journal_contract(journal, expected):
    require(isinstance(journal, list) and len(journal) == len(expected), 'Incomplete actual command journal')
    for actual, wanted in zip(journal, expected, strict=True):
        require(type(actual.get('actual_exit_code')) is int and actual['actual_exit_code'] == 0 and
                actual.get('timed_out') is False and actual.get('launch_error') is None,
                'Build command failed, timed out or never launched')
        require(all(actual.get(key) == value for key, value in wanted.items()),
                'Executed command differs from pinned recipe: ' + wanted['name'])


def archive_check(old, new, replacement, members, command):
    """Compare actual original/new archive bytes rather than receipt flags."""
    before = command('original-members', ['/usr/bin/ar', 't', old]).decode().splitlines()
    after = command('new-members', ['/usr/bin/ar', 't', new]).decode().splitlines()
    require(before == after == members and len(set(before)) == len(before), 'Archive order or membership changed')
    hashes = {}
    for index, member in enumerate(before):
        value = command('new-member-' + str(index), ['/usr/bin/ar', 'p', new, member])
        expected = (replacement.read_bytes() if member == 'device_model.cpp.o' else
                    command('original-member-' + str(index), ['/usr/bin/ar', 'p', old, member]))
        require(value == expected, 'Unrelated or unbound archive member changed: ' + member)
        hashes[member] = hashlib.sha256(value).hexdigest()
    return hashes


def review(root):
    root = Path(root).resolve()
    builder.require_masked()
    admission = builder.require_admission(root)
    contract = builder.inputs(root)
    receipt = builder.read(root / 'build/build-result.json')
    recipe, client = builder.read(root / 'loader-recipes.json'), builder.read(root / 'client-recipe.json')
    out = root / 'review'
    out.mkdir(exist_ok=False)
    journal = []
    result = dict(passed=False, plan_sha256=admission['plan_sha256'], GPU_used=False,
                  client_executed=False, model_inference=False, future_grant=False)
    try:
        receipt_contract(receipt, contract)
        require(receipt['admission'] == admission, 'Build receipt belongs to another keeper')
        journal_contract(receipt['commands'], expected_commands(recipe, client, root))
        required = builder.explicit_inputs(recipe, client, root, root / 'build')
        require(required <= contract['external_input_sha256'].keys(), 'Literal inputs were not frozen')
        require(set(receipt['external_inputs_before']) == set(contract['external_input_sha256']),
                'Build input snapshot is incomplete')
        for name, pin in contract['external_input_sha256'].items():
            require(builder.check_file(name, pin) == receipt['external_inputs_before'][name],
                    'Retained build input identity changed')
        arms = {}
        for arm in builder.ARMS:
            folder = root / 'build' / arm
            own = out / arm
            own.mkdir()
            command = lambda name, argv: builder.run(own, journal, name, argv, root)
            object = folder / 'device_model.cpp.o'
            sections = command('actual-loader-sections', ['/usr/bin/readelf', '-SW', object]).decode()
            require('.hip_fatbin' not in sections and '.hipFatBinSegment' not in sections,
                    'Loader gained a numerical image')
            original = recipe['matched_arms'][arm]['copy_archive']['read_only_source']
            archive = folder / 'libgufo_qwen38_flash_next.a'
            members = archive_check(original, archive, object,
                recipe['actual_parent_archive_member_order'], command)
            require(builder.sha(archive) == receipt['arms'][arm]['archive']['sha256'], 'Archive changed after build')
            cwd = recipe['matched_arms'][arm]['compile']['cwd']
            require(builder.dependencies(folder / 'headers-before.d', cwd) ==
                    builder.dependencies(folder / 'device-model.d', cwd), 'Actual compile dependency set changed')
            headers = {name: builder.sha(name) for name in builder.dependencies(folder / 'device-model.d', cwd)}
            require(headers == receipt['arms'][arm]['actual_loader_header_sha256'], 'Actual loader headers changed')
            binaries = {}
            for role, entry in zip(builder.CLIENTS, recipe['matched_arms'][arm]['link'], strict=True):
                args = builder.substitute(entry['argv'], root / 'build', root)
                binary = Path(args[args.index('-o') + 1])
                observed = receipt['arms'][arm]['clients'][role]
                require(observed['path'] == str(binary.relative_to(root)) and
                        observed['sha256'] == builder.sha(binary) and observed['bytes'] == binary.stat().st_size,
                        'Linked model client identity changed')
                images = extract_codeobjects(binary, own / ('images-' + role))
                image_hashes = [builder.sha(path) for path in images]
                builder.check_images(image_hashes, contract['expected_model_image_sha256'])
                require(Counter(image_hashes) == Counter(observed['embedded_image_sha256']), 'Actual client images changed')
                dependencies = {name: builder.sha(name) for name in builder.dependencies(folder / (role + '-link.d'), entry['cwd'])}
                require(dependencies == observed['actual_link_dependency_sha256'], 'Actual linker dependencies changed')
                binaries[role] = dict(sha256=observed['sha256'], actual_image_sha256=image_hashes)
            arms[arm] = dict(member_sha256=members, loader_object_sha256=builder.sha(object), clients=binaries)
        numerical = root / 'build/numerical-client'
        binary = numerical / 'qwen-f32-stack-gpu'
        observed = receipt['numerical_client']
        require(observed['path'] == str(binary.relative_to(root)) and observed['sha256'] == builder.sha(binary),
                'Numerical client identity changed')
        images = extract_codeobjects(binary, out / 'numerical-client-images')
        builder.check_images([builder.sha(path) for path in images], contract['expected_fixture_image_sha256'])
        for name, cwd, field in [('client.d', root, 'actual_compile_dependency_sha256'),
                                ('link.d', client['link']['cwd'], 'actual_link_dependency_sha256')]:
            actual = {name: builder.sha(name) for name in builder.dependencies(numerical / name, cwd)}
            require(actual == observed[field], 'Actual numerical-client dependencies changed')
        builder.inputs(root)
        builder.require_admission(root)
        result.update(passed=True, arms=arms, numerical_client_sha256=builder.sha(binary),
            actual_recorded_build_commands=len(receipt['commands']),
            numerical_GPU_units_recompiled=False, loader_fixture_GPU_exercised=False,
            actual_loaded_images_verified=False, numerical_or_quality_or_performance_qualified=False,
            read_only_independent_replay=True, review_source_sha256=builder.sha(Path(__file__)),
            original_build_result_sha256=builder.sha(root / 'build/build-result.json'))
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        (out / 'review-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(args.output.resolve() == args.workspace.resolve().parent / 'independent-review.json',
            'Review output must belong to the admitted keeper')
    result = review(args.workspace)
    with args.output.open('x') as target:
        json.dump(result, target, indent=2);target.write('\n')
    print(json.dumps(dict(passed=True, GPU_used=False, client_executed=False, future_grant=False)))
