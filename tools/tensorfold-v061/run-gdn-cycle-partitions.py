# SPDX-License-Identifier: MIT
"""Finish all original cycle controls with fresh-process sanitizer geometries."""
import argparse
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
a = p.parse_args()
if a.attempt not in ('native-gdn-cycle-qualification-r7', 'native-gdn-cycle-qualification-r8') or len(a.capsule) != 16 or any(
        c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the owned partition campaign/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
BASE = ROOT / 'capsules/801f56ba21ff5eba'
PRIOR = ROOT / 'evidence/native-gdn-cycle-qualification-r6'
BUILD = ROOT / 'builds/native-gdn-cycle-qualification-r6'
FIXED_VALIDATION = a.attempt == 'native-gdn-cycle-qualification-r8'
NEW_BUILD = ROOT / 'builds' / a.attempt
WINDOW = ROOT / 'capsules/a6afa8490362bf21'
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
OUT = ROOT / 'evidence' / a.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


o = module('partition_observer', SOURCE / 'tools/spark-run.py')
r = module('partition_runner', SOURCE / 'tools/spark-container.py')
e = module('partition_evidence', Path(__file__).with_name('gdn-cycle-evidence.py'))
record = {'scope': __doc__, 'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'exit_code': 125, 'errors': [], 'arms': [],
          'numerical_qualified': False, 'complete_model_qualified': False,
          'complete_conversion_accepted': False, 'performance_accepted': False,
          'production_model_selection': False, 'numerical_runtime_changed': False,
          'numerical_coverage_reduced': False, 'sanitizer_process_partitioned': True,
          'case_order': [6, 0, 1, 2, 3, 4, 5, 7],
          'fixed_storage_diagnostic_validation': FIXED_VALIDATION}
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
acquired = False
before = None
sources = [CAP]
artifacts = {}


def preserved():
    for source in sources:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(source / name) != h:
                raise RuntimeError('Frozen source changed: ' + str(source / name))
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    for name, h in artifacts.items():
        if digest(Path(name)) != h:
            raise RuntimeError('Frozen artifact changed: ' + name)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease changed')
    if digest(PRIOR / 'result.json') != '936b3713778d6c1357cfcefebc8ba6d66b3d33fb475419a0ec6005a50991f1d0':
        raise RuntimeError('Prior OOM result changed')
    prior = json.loads((PRIOR / 'result.json').read_text())
    identity = o.identity(prior['supervisor']['pid'])
    if (prior['exit_code'] != 125 or prior['numerical_qualified'] or not prior.get('ended_ns') or
            (identity and identity['start_ticks'] == prior['supervisor']['start_ticks']) or
            not all(prior.get(k) is True for k in ('sources_and_artifacts_preserved',
                'reference_stopped', 'reference_configuration_preserved', 'gpu_free'))):
        raise RuntimeError('Previous campaign/postflight not retired')
    if [(x['name'], x['exit_code']) for x in prior['arms']] != [
            ('sdk-build', 0), ('cpu-cycle-ordinary', 0), ('cpu-cycle-asan', 0),
            ('equal-input-ordinary', 0), ('equal-input-memcheck', 0),
            ('equal-input-initcheck', 0), ('equal-input-racecheck', 9)]:
        raise RuntimeError('Previous OOM campaign coverage differs')
    failed = json.loads((PRIOR / 'equal-input-racecheck/result.json').read_text())
    if failed['state_after']['OOMKilled'] is not True or failed['signals']:
        raise RuntimeError('Actual OOM/no-signals evidence missing')
    record['previous_oom_result_sha256'] = digest(PRIOR / 'result.json')
    frozen = Path(prior['frozen_witness'])
    if digest(frozen / 'result.json') != prior['frozen_witness_result_sha256']:
        raise RuntimeError('Original complete frozen witness changed')
    artifacts[str(frozen / 'result.json')] = prior['frozen_witness_result_sha256']
    sources += [Path(x) for x in prior['source_files_verified'] if Path(x) not in sources]
    artifacts.update(prior['retained_artifacts_sha256'])
    artifacts.update({str(BUILD / name): h for name, h in prior['candidate_artifacts_sha256'].items()})
    # Only numerical code/flags in this owned diagnostic compiler cache are
    # immutable. Torch's transient lock/version bookkeeping may be created.
    for path in (BUILD / 'cache/torch').rglob('*'):
        if path.is_file() and (path.suffix == '.so' or path.name == 'build.ninja'):
            artifacts[str(path)] = digest(path)
    old_probe = Path(prior['capsule']) / 'tools/tensorfold-v061/probe-gdn-cycle.py'
    new_probe = CAP / 'tools/tensorfold-v061/probe-gdn-cycle.py'
    if FIXED_VALIDATION:
        failed_path = ROOT / 'evidence/native-gdn-cycle-qualification-r7/result.json'
        if digest(failed_path) != 'e75d02dcffeca0974eebb121c87a303f729ceeb9ba10166c71d97a1ef257e9ea':
            raise RuntimeError('Previous single-case OOM changed')
        failed_partition = json.loads(failed_path.read_text())
        ident = o.identity(failed_partition['supervisor']['pid'])
        if failed_partition['exit_code'] != 125 or not failed_partition.get('ended_ns') or (ident and ident['start_ticks'] == failed_partition['supervisor']['start_ticks']):
            raise RuntimeError('Previous single-case supervisor not retired')
        if not all(failed_partition.get(k) is True for k in ('sources_and_artifacts_preserved', 'reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
            raise RuntimeError('Previous single-case postflight incomplete')
        record['previous_single_case_oom_sha256'] = digest(failed_path)
        artifacts[str(failed_path)] = digest(failed_path)
    def functions(path):
        tree = ast.parse(path.read_text())
        if FIXED_VALIDATION:
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == 'Case':
                    node.body = [item for item in node.body if not (isinstance(item, ast.FunctionDef) and item.name == 'validation')]
        return {node.name: ast.dump(node, include_attributes=False) for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != 'main'}
    if functions(old_probe) != functions(new_probe):
        raise RuntimeError('Original diagnostic arithmetic/events/case body changed')
    record['complete_case_body_unchanged'] = not FIXED_VALIDATION
    record['case_body_unchanged_except_diagnostic_validation'] = FIXED_VALIDATION
    controls = {}
    original = None
    original_source = None
    for mode in ('ordinary', 'memcheck', 'initcheck'):
        arm = PRIOR / ('equal-input-' + mode)
        data = json.loads((arm / 'operator/result.json').read_text())
        observer = 'api-synchronized' if mode == 'initcheck' else 'asynchronous'
        bound = e.audit_report(data, event_observer=observer)
        numerical = {key: bound[key] for key in ('fields', 'inputs')}
        source = {key: data[key] for key in ('original_sources_sha256', 'original_compiler')}
        if original is None:
            original, original_source = numerical, source
        if numerical != original or source != original_source:
            raise RuntimeError('Retained complete control differs')
        log = (arm / 'command.log').read_text()
        if mode != 'ordinary' and 'ERROR SUMMARY: 0 errors' not in log:
            raise RuntimeError('Retained CUDA control missing')
        controls[mode] = {'cases': 8, 'rounds': 72, 'fields_exact': 1032,
                         'exact_bytes': data['exact_bytes'], 'retained_from': str(arm),
                         'result_sha256': digest(arm / 'operator/result.json'),
                         'command_log_sha256': digest(arm / 'command.log')}
        artifacts[str(arm / 'operator/result.json')] = controls[mode]['result_sha256']
        artifacts[str(arm / 'command.log')] = controls[mode]['command_log_sha256']
    if FIXED_VALIDATION:
        NEW_BUILD.mkdir(exist_ok=False)
    preserved()
    record['retained_artifacts_sha256'] = artifacts
    if o.reference_processes():
        raise RuntimeError('Reference active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU occupied')
    # Nested writable cache is owned by this diagnostic fork. Runtime/source
    # mounts and all previously qualified archives/binaries remain read-only.
    mounts = [(str(x), str(x), False) for x in sources]
    mounts += [(str(BUILD), str(BUILD), False), (str(PRIOR), str(PRIOR), False),
               (str(frozen), str(frozen), False),
               (str(BUILD / 'cache'), str(BUILD / 'cache'), True), (str(OUT), str(OUT), True)]
    for path in artifacts:
        parent = Path(path).parent
        if not any(parent.is_relative_to(Path(x[0])) for x in mounts):
            mounts.append((str(parent), str(parent), False))
    if FIXED_VALIDATION:
        mounts.append((str(NEW_BUILD), str(NEW_BUILD), True))
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'TENSORFOLD_NO_UPDATE_CHECK': '1', 'MAX_JOBS': '2',
           'TORCH_EXTENSIONS_DIR': str(BUILD / 'cache/torch'),
           'TRITON_CACHE_DIR': str(BUILD / 'cache/triton'),
           'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    def arm(name, argv, gpu):
        dest = OUT / name
        dest.mkdir()
        record['arms'].append({'name': name, 'exit_code': None, 'argv': argv})
        save('result.json', record)
        code = r.run(ROOT, SOURCE, dest, argv, mounts=mounts,
                     env=env if gpu else dict(env, CUDA_VISIBLE_DEVICES=''), gpu=gpu,
                     budget_mib=16384 if gpu else 4096, timeout=3600, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned partition/validator failed: ' + name)
        return dest
    if FIXED_VALIDATION:
        helper = NEW_BUILD / 'libcycle-byte-validation.so'
        arm('byte-validator-build', ['nvcc', '--shared', '--cudart=shared', '-Xcompiler=-fPIC',
            '-std=c++17', '-O3', '-arch=sm_121',
            str(CAP / 'tests/cuda_gdn_cycle_byte_validation.cu'), '-o', str(helper)], False)
        record['diagnostic_validator_sha256'] = digest(helper)
        artifacts[str(helper)] = record['diagnostic_validator_sha256']
        validation_controls = {}
        for tool in ('ordinary', 'memcheck', 'initcheck', 'racecheck', 'synccheck'):
            name = 'byte-validator-' + tool
            argv = ['python3', '-B', str(CAP / 'tools/tensorfold-v061/probe-cycle-byte-validation.py'),
                    '--library', str(helper), '--output', str(OUT / name / 'validation.json')]
            if tool != 'ordinary':
                argv = ['compute-sanitizer', '--tool', tool, '--error-exitcode', '99', *argv]
            dest = arm(name, argv, True)
            proof = json.loads((dest / 'validation.json').read_text())
            if proof['exit_code'] or not proof['or_retention_verified'] or proof['invalid_admissions_refused'] != 4 or proof['boundary_corruptions'] < 30:
                raise RuntimeError('Actual whole-byte validator controls missing')
            log = (dest / 'command.log').read_text()
            expected = '0 errors, 0 warnings' if tool == 'racecheck' else 'ERROR SUMMARY: 0 errors'
            if tool != 'ordinary' and expected not in log:
                raise RuntimeError('Actual validator sanitizer summary missing')
            validation_controls[tool] = {'result_sha256': digest(dest / 'validation.json'),
                                        'command_log_sha256': digest(dest / 'command.log'), 'exit_code': 0}
        record['diagnostic_validation_controls'] = validation_controls
        controls = {}  # All five complete modes rerun with the bounded validator.
    for mode in (('racecheck', 'ordinary', 'memcheck', 'initcheck', 'synccheck') if FIXED_VALIDATION else ('racecheck', 'synccheck')):
        parts = []
        proofs = []
        for index in record['case_order']:
            name = 'equal-input-' + mode + '-case-' + str(index)
            dest = OUT / name
            argv = ['python3', '-B',
                    str(new_probe), '--original-root', str(BASE), '--native-library', str(BUILD / 'libgdn-cycle.so'),
                    '--window-probe', str(WINDOW / 'tools/tensorfold-v061/probe-window-shift.py'),
                    '--abi-witness', str(BUILD / 'abi.json'), '--frozen-witness', prior['frozen_witness'],
                    '--case', str(index), '--output', str(dest / 'operator')]
            if FIXED_VALIDATION:
                argv += ['--validation-library', str(helper)]
            if mode == 'initcheck':
                argv += ['--event-observer', 'api-synchronized']
            if mode != 'ordinary':
                argv = ['compute-sanitizer', '--tool', mode, '--error-exitcode', '99', *argv]
            dest = arm(name, argv, True)
            code = 0
            data = json.loads((dest / 'operator/result.json').read_text())
            log = (dest / 'command.log').read_text()
            expected = '0 errors, 0 warnings' if mode == 'racecheck' else 'ERROR SUMMARY: 0 errors'
            if mode != 'ordinary' and expected not in log:
                raise RuntimeError('Actual partition sanitizer summary missing')
            if {key: data[key] for key in original_source} != original_source:
                raise RuntimeError('Partition original source/compiler differs')
            parts.append(data)
            proofs.append({'case': index, 'arm': name, 'exit_code': code,
                           'result_sha256': digest(dest / 'operator/result.json'),
                           'command_log_sha256': digest(dest / 'command.log')})
        observer = 'api-synchronized' if mode == 'initcheck' else 'asynchronous'
        combined = e.merge_partitions(parts, event_observer=observer)
        bound = e.audit_report(combined, event_observer=observer)
        if {key: bound[key] for key in ('fields', 'inputs')} != original:
            raise RuntimeError('Complete partitioned numerical witnesses differ')
        save(mode + '-combined.json', combined)
        controls[mode] = {'cases': 8, 'rounds': 72, 'fields_exact': 1032,
                         'exact_bytes': combined['exact_bytes'], 'process_count': 8, 'partitions': proofs,
                         'result_sha256': digest(OUT / (mode + '-combined.json'))}
        save('controls.json', controls)
        record['completed_controls'] = list(controls)
        save('result.json', record)
    save('controls.json', controls)
    record.update(numerical_qualified=True, original_compiler=original_source['original_compiler'],
                  actual_controls=controls, gpu_numerical_run=True, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    if acquired:
        try:
            o.check_lease(fd, ROOT / 'coordination/gpu.lock')
            preserved()
            after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
            save('reference-after.json', after)
            if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:
                raise RuntimeError('Reference state changed')
            if before:
                for key in ('Id', 'Image', 'Config', 'HostConfig'):
                    if before[key] != after[key]:
                        raise RuntimeError('Reference configuration changed')
                canonical = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
                if canonical(before['Mounts']) != canonical(after['Mounts']):
                    raise RuntimeError('Reference mounts changed')
            if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('Owned GPU processes remain')
            record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                          reference_configuration_preserved=True, gpu_free=True)
        except BaseException as error:
            record['exit_code'] = 125
            record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)})
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
