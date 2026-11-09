# SPDX-License-Identifier: MIT
"""Execute the pinned host-loader recipes inside an admitted masked keeper.

This payload neither stages nor admits a window. Its caller must retain the
existing owned keeper, thermal/resource guards and retirement protocol. Building
and inspecting ELF images does not qualify GPU execution, numerics or quality.
"""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from hip_codeobjects import extract_codeobjects

RECIPE_SHA = '978f0f0825069f8133a675ba0492eb98f1e102c67297bbcb63f24effc128c4f4'
CLIENT_SHA = 'f41fbf673a3514fce2ca60c2e5561d1251e41046231157b06fd7b675df89d556'
PRIVATE_SHA = '334d92f45283b57d1bf022b7705ce47b8093eefd862a599920bb63a32f7b8b98'
ARMS = ('parent', 'original-f32')
CLIENTS = ('bench', 'server', 'captured')
MASKS = ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')


def sha(path):
    if Path(path).suffix.lower() in ('.gguf', '.safetensors'):
        raise ValueError('Model payload is outside the build contract')
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest_value(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in '0123456789abcdef' for c in value))


def require_masked():
    if any(os.environ.get(key) != '-1' for key in MASKS):
        raise ValueError('Build payload requires masked GPU visibility')


def check_file(path, pin):
    path = Path(path)
    if path.suffix.lower() in ('.gguf', '.safetensors'):
        raise ValueError('Model payload is outside the build contract')
    before = path.stat()
    if not path.is_file() or not 0 <= before.st_size <= 512 * 1024**2:
        raise ValueError('Missing or oversized build input: ' + str(path))
    value = sha(path)
    after = path.stat()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if identity(before) != identity(after) or value != pin:
        raise ValueError('Build input changed: ' + str(path))
    return dict(bytes=before.st_size, sha256=value, resolved_path=str(path.resolve()))


def dependencies(path, cwd):
    path, cwd = Path(path), Path(cwd)
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError('Oversized dependency record')
    lines = [line.strip() for line in path.read_text().replace('\\\n', ' ').splitlines() if line.strip()]
    if not lines or ':' not in lines[0]:
        raise ValueError('Missing dependency target')
    # GNU ld also emits empty rules for inputs (like compiler -MP output).
    # They are targets, not additional files with a colon in their name.
    if any(':' not in line or line.split(':', 1)[1].strip() for line in lines[1:]):
        raise ValueError('Unexpected additional dependency rule')
    words = shlex.split(lines[0].split(':', 1)[1])
    if not words or len(words) > 20000:
        raise ValueError('Missing or excessive dependencies')
    return sorted({str((cwd / name).absolute()) for name in words})


def substitute(argv, build, source):
    result = [arg.replace('<BUILD_ROOT>', str(build)).replace('<SOURCE_ROOT>', str(source))
              for arg in argv]
    if any('<BUILD_ROOT>' in arg or '<SOURCE_ROOT>' in arg for arg in result):
        raise ValueError('Unresolved recipe coordinate')
    return result


def explicit_inputs(recipe, client, root, out):
    """Enumerate reached literal file arguments, excluding new owned outputs."""
    commands = [part for arm in recipe['matched_arms'].values()
                for part in [arm['compile'], *arm['link']]]
    commands += [client['compile'], client['link']]
    found = set()
    for command in commands:
        argv = substitute(command['argv'], out, root)
        output_position = argv.index('-o') + 1
        cwd = Path(command.get('cwd', root))
        for index, value in enumerate(argv):
            if index == output_position or value.startswith('-'):
                continue
            if index and not re.search(r'\.(?:a|o|c|cpp|so(?:\.[\w.-]+)?)$', value):
                continue
            path = (cwd / value).absolute()
            if not path.is_relative_to(root):
                found.add(str(path))
    return found


def preprocessing(argv, destination):
    """Discover actual system/project headers before the unchanged compile."""
    if (argv.count('-c') != 1 or argv.count('-o') != 1 or
            argv.count('-MF') != 1 or argv.count('-MD') != 1 or '-MMD' in argv):
        raise ValueError('Expected one complete-dependency compile recipe')
    result = list(argv)
    for option in ('-o', '-MF'):
        position = result.index(option)
        del result[position:position + 2]
    result.remove('-c')
    result.remove('-MD')
    return result + ['-M', '-MF', str(destination)]


def run(out, journal, name, argv, cwd, timeout=600):
    """Retain actual failures; a retry requires a different owned output root."""
    argv = [str(arg) for arg in argv]
    code, timed_out, launch_error = None, False, None
    with (out / (name + '.stdout')).open('xb') as stdout, (out / (name + '.stderr')).open('xb') as stderr:
        try:
            code = subprocess.run(argv, cwd=cwd, stdout=stdout, stderr=stderr,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
        except OSError as error:
            launch_error = repr(error)
            stderr.write((launch_error + '\n').encode())
    journal.append(dict(name=name, argv=argv, cwd=str(cwd), actual_exit_code=code,
                        timed_out=timed_out, launch_error=launch_error))
    (out / 'commands.json').write_text(json.dumps(journal, indent=2) + '\n')
    if launch_error or timed_out or code:
        raise SystemExit(127 if launch_error else 124 if timed_out else code if code > 0 else 128 - code)
    return (out / (name + '.stdout')).read_bytes()


def archive_replacement(old, new, member, run_command):
    """Change one host member, preserving order and every other member byte."""
    old, new, member = Path(old), Path(new), Path(member)
    if new.exists() or member.name != 'device_model.cpp.o':
        raise ValueError('Archive output must be new and replacement must be the loader')
    before = run_command('archive-members-before', ['/usr/bin/ar', 't', old]).decode().splitlines()
    if len(before) != len(set(before)) or before.count(member.name) != 1:
        raise ValueError('Ambiguous original loader archive')
    shutil.copyfile(old, new)
    run_command('archive-bind-loader', ['/usr/bin/ar', 'r', new, member])
    after = run_command('archive-members-after', ['/usr/bin/ar', 't', new]).decode().splitlines()
    if after != before:
        raise ValueError('Loader replacement changed archive member order')
    for index, name in enumerate(before):
        actual = run_command('archive-member-after-' + str(index), ['/usr/bin/ar', 'p', new, name])
        expected = (member.read_bytes() if name == member.name else
                    run_command('archive-member-before-' + str(index), ['/usr/bin/ar', 'p', old, name]))
        if actual != expected:
            raise ValueError('Unexpected changed archive member: ' + name)
    return dict(member_order=after, changed_members=[member.name], other_members_exact=True,
                sha256=sha(new))


def check_images(actual, expected):
    if not expected or any(not digest_value(pin) for pin in expected):
        raise ValueError('Missing exact expected image inventory')
    if Counter(actual) != Counter(expected):
        raise ValueError('Embedded numerical image multiset changed')


def require_admission(root):
    """Check the existing keeper identity, never create a new admission."""
    parent = root.parent
    raw = (parent / 'plan.json').read_bytes()
    plan, admission = json.loads(raw), read(parent / 'admission.json')
    if (plan.get('GPU_masked') is not True or
            admission.get('GPU_masked') is not True or
            admission.get('plan_sha256') != hashlib.sha256(raw).hexdigest() or
            plan.get('lease_policy') != 'owner-waived-five-fds' or
            plan.get('leases') != [] or plan.get('ports') != []):
        raise ValueError('Separate masked owner-waived build admission is required')
    pid, start = admission['supervisor_pid'], admission['supervisor_start_ticks']
    fields = Path('/proc', str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()
    if fields[0] in ('Z', 'X') or int(fields[19]) != start:
        raise ValueError('Admitting keeper identity is no longer live')
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != plan['boot_id']:
        raise ValueError('Build admission boot changed')
    tail = json.loads(Path(plan['registry_path']).read_bytes().splitlines()[-1])
    if (tail.get('event') != 'window_admit' or tail.get('label') != plan['label'] or
            tail.get('receipt') != str(parent / 'admission.json') or
            tail.get('receipt_sha256') != sha(parent / 'admission.json')):
        raise ValueError('Registry no longer names this admitted build')
    kfd = Path('/sys/class/kfd/kfd/proc')
    if not kfd.is_dir() or list(kfd.iterdir()):
        raise ValueError('Masked build requires empty KFD')
    return dict(plan_sha256=admission['plan_sha256'], keeper_pid=pid,
                keeper_start_ticks=start, lease_policy=plan['lease_policy'])


def inputs(root):
    contract = read(root / 'build-inputs.json')
    if contract.get('schema') != 'lie.original-f32-matched-build-input.v1':
        raise ValueError('Wrong original-F32 build contract')
    pins = contract.get('source_sha256', {})
    required = {'loader-recipes.json', 'client-recipe.json', 'original-f32-device-model.cpp',
                'tools/qualification/qwen_f32_stack_gpu.c',
                'tools/qualification/qwen_f32_stack_oracle.h',
                'tools/qualification/qwen_f32_stack_build.py',
                'tools/qualification/hip_codeobjects.py'}
    if not required <= pins.keys() or len(pins) > 512:
        raise ValueError('Missing frozen build payload sources')
    fixed = {'loader-recipes.json': RECIPE_SHA, 'client-recipe.json': CLIENT_SHA,
             'original-f32-device-model.cpp': PRIVATE_SHA}
    for name, pin in pins.items():
        relative = Path(name)
        if (not digest_value(pin) or relative.is_absolute() or '..' in relative.parts or
                str(relative) != name or not (root / relative).resolve().is_relative_to(root)):
            raise ValueError('Invalid frozen build source path or digest')
        check_file(root / relative, pin)
    if any(pins[name] != pin for name, pin in fixed.items()):
        raise ValueError('Prepared matched recipes or private loader changed')
    for key, count in [('expected_model_image_sha256', 39), ('expected_fixture_image_sha256', 6)]:
        values = contract.get(key)
        if not isinstance(values, list) or len(values) != count or any(not digest_value(v) for v in values):
            raise ValueError('Missing complete retained image identity: ' + key)
    external = contract.get('external_input_sha256')
    if (not isinstance(external, dict) or not external or len(external) > 20000 or
            any(not Path(name).is_absolute() or not digest_value(pin) for name, pin in external.items())):
        raise ValueError('Missing frozen external build input identity')
    return contract


def build(root):
    root = Path(root).resolve()
    require_masked()
    admission = require_admission(root)
    contract = inputs(root)
    recipe, client = read(root / 'loader-recipes.json'), read(root / 'client-recipe.json')
    out = root / 'build'
    out.mkdir(exist_ok=False)
    journal = []
    record = dict(passed=False, GPU_masked=True, GPU_used=False, model_inference=False,
                  admission=admission, commands=journal, future_grant=False)
    try:
        required = explicit_inputs(recipe, client, root, out)
        if not required <= contract['external_input_sha256'].keys():
            raise ValueError('Reached literal build inputs are not all frozen')
        before = {name: check_file(name, pin) for name, pin in contract['external_input_sha256'].items()}
        record['external_inputs_before'] = before
        shutil.copyfile(root / 'original-f32-device-model.cpp', out / 'original-f32-device-model.cpp')
        # The source recipes are pinned byte-for-byte. Their numerical codegen,
        # frontend objects and optimizer flags are not reconstructed here.
        for arm in ARMS:
            prepared = recipe['matched_arms'][arm]
            folder = out / arm
            folder.mkdir()
            call = lambda name, argv, cwd=root: run(folder, journal, name, argv, cwd)
            argv = substitute(prepared['compile']['argv'], out, root)
            cwd = prepared['compile']['cwd']
            discovered = folder / 'headers-before.d'
            call('discover-loader-headers', preprocessing(argv, discovered), cwd)
            header_paths = dependencies(discovered, cwd)
            header_pins = {name: sha(name) for name in header_paths}
            call('compile-loader', argv, cwd)
            actual_deps = dependencies(folder / 'device-model.d', cwd)
            if actual_deps != header_paths or any(sha(name) != pin for name, pin in header_pins.items()):
                raise ValueError('Actual loader dependencies differ or changed during compilation')
            sections = call('loader-sections', ['/usr/bin/readelf', '-SW', folder / 'device_model.cpp.o']).decode()
            if '.hip_fatbin' in sections or '.hipFatBinSegment' in sections:
                raise ValueError('Host loader unexpectedly contains numerical images')
            symbols = call('loader-symbols', ['/usr/bin/nm', '-C', folder / 'device_model.cpp.o']).decode()
            if any(not any(' T ' in line and name in line for line in symbols.splitlines())
                   for name in recipe['original_HC_methods_present']):
                raise ValueError('HC model methods were lost by the host compile')
            archive = prepared['copy_archive']
            check_file(archive['read_only_source'], archive['source_sha256'])
            archive_proof = archive_replacement(archive['read_only_source'],
                Path(substitute([archive['new_destination']], out, root)[0]),
                folder / 'device_model.cpp.o', call)
            linked = {}
            for role, link in zip(CLIENTS, prepared['link'], strict=True):
                args = substitute(link['argv'], out, root)
                call('link-' + role, args, link['cwd'])
                binary = Path(args[args.index('-o') + 1])
                images = extract_codeobjects(binary, folder / ('images-' + role))
                hashes = [sha(path) for path in images]
                check_images(hashes, contract['expected_model_image_sha256'])
                dep = folder / (role + '-link.d')
                link_deps = {name: sha(name) for name in dependencies(dep, link['cwd'])}
                call('masked-' + role, [binary, '--help'] if role == 'server' else
                     [binary, '--suite', 'core', '--build-info'])
                linked[role] = dict(path=str(binary.relative_to(root)), sha256=sha(binary),
                    bytes=binary.stat().st_size, embedded_image_sha256=hashes,
                    actual_link_dependency_sha256=link_deps)
            record.setdefault('arms', {})[arm] = dict(archive=archive_proof, clients=linked,
                actual_loader_header_sha256=header_pins)
        folder = out / 'numerical-client'
        folder.mkdir()
        for role in ('compile', 'link'):
            args = substitute(client[role]['argv'], out, root)
            cwd = client[role].get('cwd', str(root))
            run(folder, journal, role, args, cwd)
        binary = folder / 'qwen-f32-stack-gpu'
        images = extract_codeobjects(binary, folder / 'images')
        check_images([sha(path) for path in images], contract['expected_fixture_image_sha256'])
        record['numerical_client'] = dict(path=str(binary.relative_to(root)), sha256=sha(binary),
            embedded_image_sha256=[sha(path) for path in images],
            actual_compile_dependency_sha256={name: sha(name) for name in dependencies(folder / 'client.d', root)},
            actual_link_dependency_sha256={name: sha(name) for name in dependencies(folder / 'link.d', client['link']['cwd'])},
            private_loader_exercised=False, GPU_executed=False)
        for name, pin in contract['external_input_sha256'].items():
            if check_file(name, pin) != before[name]:
                raise ValueError('Retained input identity changed during build')
        inputs(root)
        require_admission(root)
        record.update(passed=True, exactly_one_host_archive_member_changed_per_arm=True,
            all_39_model_numerical_images_exact=True, GPU_numerical_units_recompiled=False,
            actual_loaded_images_verified=False, dynamic_runtime_closure_verified=False,
            numerical_or_quality_or_performance_qualified=False, normal_default_changed=False)
    except BaseException as error:
        record['error'] = repr(error)
        raise
    finally:
        (out / 'build-result.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    result = build(args.workspace)
    print(json.dumps(dict(passed=result['passed'], host_loader_arms=2,
                          model_clients=6, GPU_used=False, future_grant=False)))
