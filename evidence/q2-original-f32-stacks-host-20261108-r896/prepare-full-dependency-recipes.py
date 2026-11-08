# SPDX-License-Identifier: MIT
"""Prepare complete dependency metadata; CPU objects only, no link/device work."""
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
CONTROLS = HOME / 'full-dependency-controls'
CONTROLS.mkdir()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
    assert os.environ.get(key) == '-1'


def replace_metadata(argv):
    assert argv.count('-MMD') == 1 and '-MD' not in argv
    result = list(argv)
    result[result.index('-MMD')] = '-MD'
    return result


def only_dependency_flag(before, after):
    return after == replace_metadata(before)


def deps(path):
    text = path.read_text().replace('\\\n', ' ')
    assert ':' in text
    return set(shlex.split(text.split(':', 1)[1]))


commands = []


def run(name, argv):
    done = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                          check=False, timeout=45)
    for suffix, value in [('stdout', done.stdout), ('stderr', done.stderr)]:
        (CONTROLS / (name + '.' + suffix)).write_text(value)
    commands.append(dict(name=name, argv=[str(v) for v in argv],
                         actual_exit_code=done.returncode))
    assert done.returncode == 0, name
    return done.stdout


record = dict(schema='lie.original-F32-full-dependency-preparation.v1', passed=False,
              commands=commands, CPU_only=True, source_GGUF_or_model_payload_read=False,
              remote_build_or_stage=False, GPU_used=False, actual_client_linked=False,
              actual_CPP_loader_compiled=False, numerical_or_quality_or_speed_qualified=False,
              live_server_or_harness_changed=False, future_grant=False)
try:
    original = HOME / 'original-f32-build-recipes-complete.json'
    client = HOME / 'numerical-client-activation-link-preparation.json'
    a, b = read(original), read(client)
    assert a['status'] == 'LOCAL_PREPARATION_NOT_ADMITTED' and not a['build_executed']
    record['input_sha256'] = {str(p.relative_to(ROOT)): sha(p) for p in (original, client)}
    assert sha(ROOT / 'tools/qualification/qwen_f32_stack_gpu.c') == b['fixture_source_sha256']
    assert sha(ROOT / 'tools/qualification/qwen_f32_stack_oracle.h') == b['oracle_source_sha256']
    changed, numerical = copy.deepcopy(a), copy.deepcopy(b)
    for name, arm in changed['matched_arms'].items():
        arm['compile']['argv'] = replace_metadata(arm['compile']['argv'])
        assert only_dependency_flag(a['matched_arms'][name]['compile']['argv'], arm['compile']['argv'])
        assert arm['link'] == a['matched_arms'][name]['link']
        assert arm['source_sha256'] == a['matched_arms'][name]['source_sha256']
    changed['only_added_compile_flags'] = replace_metadata(changed['only_added_compile_flags'])
    numerical['compile']['argv'] = replace_metadata(numerical['compile']['argv'])
    assert numerical['link'] == b['link']
    negative = list(numerical['compile']['argv'])
    negative[negative.index('-O2')] = '-O3'
    assert not only_dependency_flag(b['compile']['argv'], negative)
    negative = list(numerical['compile']['argv'])
    negative[negative.index('-c') + 1] += '.different'
    assert not only_dependency_flag(b['compile']['argv'], negative)

    # Test the actual current C17 numerical client, unlinked. Keep every source
    # and code-generation option equal; only dependency mode/output paths vary.
    outputs = {}
    dependency_sets = {}
    for mode in ('MMD', 'MD'):
        obj, dep = [CONTROLS / (mode + suffix) for suffix in ('.o', '.d')]
        argv = ['/usr/bin/cc', '-std=c17', '-O2', '-g', '-Wall', '-Wextra', '-Werror',
                '-fno-fast-math', '-ffp-contract=off', '-I' + str(ROOT / 'include'),
                '-I' + str(ROOT / 'tools/qualification'), '-' + mode, '-MF', str(dep),
                '-c', str(ROOT / 'tools/qualification/qwen_f32_stack_gpu.c'), '-o', str(obj)]
        run('client-' + mode, argv)
        outputs[mode] = sha(obj)
        dependency_sets[mode] = deps(dep)
    assert outputs['MMD'] == outputs['MD'], 'Local metadata modes changed the object bytes'
    assert dependency_sets['MMD'] < dependency_sets['MD']
    assert any(p.startswith('/usr/include/') for p in dependency_sets['MD'] - dependency_sets['MMD'])
    imports = run('client-MD-imports', ['nm', '-u', str(CONTROLS / 'MD.o')])
    required = sorted({line.split()[-1] for line in imports.splitlines()
                       if line.split() and line.split()[-1].startswith('lie_')})
    assert required == sorted(b['required_project_symbols'])
    record.update(passed=True,local_C17_object_bytes_identical=True,
                  local_C17_object_sha256=outputs['MD'],project_imports=required,
                  dependency_counts={k: len(v) for k, v in dependency_sets.items()},
                  actual_local_dependency_sha256={p: sha(Path(p)) for p in sorted(dependency_sets['MD'])},
                  original_recipe_files_unchanged=True,
                  changed_code_generation_or_link_options=False,
                  remote_toolchain_and_actual_CPP_header_closure_qualified=False,
                  local_proof_does_not_qualify_future_target_compiler=True)
    for value, source in ((changed, original), (numerical, client)):
        value['derived_from_preparation_sha256'] = sha(source)
        value['dependency_capture'] = dict(mode='-MD', system_headers_included=True,
            prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            source_program_sha256=sha(Path(__file__)),
            actual_target_dependency_output_verified=False)
    for name, value in [('original-f32-build-recipes-full-deps.json', changed),
                        ('numerical-client-full-deps-preparation.json', numerical)]:
        with (HOME / name).open('x') as file:
            json.dump(value, file, indent=2)
            file.write('\n')
        record.setdefault('output_sha256', {})[name] = sha(HOME / name)
except BaseException as error:
    record['error'] = repr(error)
finally:
    record['source_program_sha256'] = sha(Path(__file__))
    with (HOME / 'full-dependency-preparation-result.json').open('x') as file:
        json.dump(record, file, indent=2)
        file.write('\n')
    print(json.dumps({k: v for k, v in record.items() if k not in
                     ('commands', 'actual_local_dependency_sha256', 'project_imports')}))
raise SystemExit(0 if record['passed'] else 1)
