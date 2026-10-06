# SPDX-License-Identifier: MIT
"""Immutable evidence, artifact and process-retirement verification only"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capsule', required=True)
parser.add_argument('--attempt', required=True)
args = parser.parse_args()
if args.attempt != 'native-qwen-dynamic-verify-r1' or len(args.capsule) != 16 or any(c not in '0123456789abcdef' for c in args.capsule):
    parser.error('Expected owned dynamic evidence verification attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules'/args.capsule
MODEL = ROOT/'evidence/native-qwen-dynamic-model-r2'
SOURCE = ROOT/'builds/native-qwen-dynamic-build-r1/source'
OUT = ROOT/'evidence'/args.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError('Expected immutable regular file: '+str(path))
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


o = module('dynamic_verification_observer', SOURCE/'tools/spark-run.py')
inputs = module('dynamic_verification_inputs', CAP/'tools/tensorfold-v061/qwen-dynamic-verify-inputs.py')
record = dict(scope=__doc__, started_ns=time.time_ns(), supervisor=o.identity(os.getpid()),
              capsule=str(CAP), exit_code=125, errors=[], arms=[], gpu_model_forward=False,
              numerical_reexecution=False, algorithmic_parity_accepted=False,
              performance_accepted=False)
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
acquired = False


def save():
    data = json.dumps(record, indent=2)+'\n'
    (OUT/'verification.json').write_text(data)
    (OUT/'result.json').write_text(data)


def absent(identity):
    current = o.identity(identity['pid'])
    if current and current['start_ticks'] == identity['start_ticks']:
        raise RuntimeError('Qualified process remains live: '+str(identity['pid']))


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    if os.uname().machine != 'aarch64' or os.environ.get('SSH_CONNECTION', '').split()[2] != '192.168.5.158':
        raise RuntimeError('Expected dedicated .158 AArch64 SSH host')
    path = MODEL/'result.json'
    if digest(path) != inputs.MODEL_RESULT_SHA256:
        raise RuntimeError('Qualified model result differs')
    result = json.loads(path.read_text())
    # Preserve actual failure125. Numerical evidence verification does not
    # promote this failed campaign to algorithm/model/performance acceptance.
    required = ('prefill_qsa_boundary_qualified', 'mapped_ple_actual_model_path',
                'sources_and_artifacts_preserved', 'reference_stopped',
                'reference_configuration_preserved', 'gpu_free')
    if (result['exit_code'] != 125 or not result.get('ended_ns') or
        result['errors'] != [{'type': 'RuntimeError', 'message': 'Actual dynamic cache extent/accounting differs'}] or
        any(result.get(k) is not True for k in required) or
        any(result.get(k) is not False for k in ('complete_model_qualified', 'algorithmic_parity_accepted', 'performance_accepted', 'complete_conversion_accepted'))):
        raise RuntimeError('Retained failed dynamic campaign differs')
    if result['sdk_postflight_sha256'] != inputs.SDK_RESULT_SHA256 or digest(ROOT/'evidence/native-qwen-dynamic-build-r1/result.json') != inputs.SDK_RESULT_SHA256:
        raise RuntimeError('Source-bound dynamic SDK result differs')
    if result['compiled_source_manifest_sha256'] != inputs.SOURCE_MANIFEST_SHA256 or digest(SOURCE/'source-manifest.json') != inputs.SOURCE_MANIFEST_SHA256:
        raise RuntimeError('Current source binding differs')
    absent(result['supervisor'])
    expected_arms = ['observer-build', 'trace-control', 'runtime-control', 'native', 'original-v061']
    if [(v['name'], v['exit_code']) for v in result['arms']] != [(v, 0) for v in expected_arms]:
        raise RuntimeError('Qualified arm exits differ')
    retired = []
    for name in expected_arms:
        arm = json.loads((MODEL/name/'result.json').read_text())
        if arm['exit_code'] or arm['errors'] or not arm['container_removed'] or not arm.get('ended_ns'):
            raise RuntimeError('Qualified arm retirement incomplete: '+name)
        for process in [arm['supervisor'], arm['child'], *arm['owned_processes']]:
            absent(process)
        checked = subprocess.run(['docker', 'inspect', arm['container']], capture_output=True, timeout=10)
        if checked.returncode != 1:
            raise RuntimeError('Qualified container remains or inspection failed')
        retired.append(dict(name=name, container=arm['container'], child=arm['child'],
                            exit_code=0, container_absent=True, owned_processes_absent=True))
    sources = {}
    for folder, count in result['source_files_verified'].items():
        source = Path(folder)
        if not source.is_relative_to(ROOT) or source.is_symlink():
            raise RuntimeError('Source outside owned persistent root')
        manifest = json.loads((source/'source-manifest.json').read_text())
        if len(manifest) != count:
            raise RuntimeError('Qualified source inventory differs')
        for name, expected in manifest.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or digest(source/relative) != expected:
                raise RuntimeError('Qualified source bytes differ: '+name)
        sources[folder] = dict(files=count, manifest_sha256=digest(source/'source-manifest.json'))
    artifacts = dict(result['retained_artifacts_sha256'])
    binary = ROOT/'builds/native-qwen-dynamic-model-r2/capture-model'
    artifacts[str(binary)] = result['observer_executable_sha256']
    for name, expected in artifacts.items():
        path = Path(name)
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise RuntimeError('Qualified retained artifact differs: '+name)
    fields_path = MODEL/'fields.json'
    if digest(fields_path) != inputs.FIELDS_SHA256:
        raise RuntimeError('Qualified complete field inventory differs')
    fields = json.loads(fields_path.read_text())
    if len(fields) != 2090 or sum(v['bytes'] for v in fields.values()) != 2829270416:
        raise RuntimeError('Complete field byte coverage differs')
    samples = json.loads((MODEL/'device-samples.json').read_text())
    original = json.loads((MODEL/'original.json').read_text())
    ids = original['requests'][0]['ids']
    if len(samples) != 256 or len(ids) != 256:
        raise RuntimeError('Complete sample sequence missing')
    binary_fields = {}
    for backend in ('native', 'original'):
        folder = MODEL/(backend+'-activations')
        expected_names = set(fields)
        if backend == 'native':
            expected_names |= {f'sample-{i:03d}.bin' for i in range(256)}
        if {p.name for p in folder.glob('*.bin')} != expected_names:
            raise RuntimeError('Actual complete activation inventory differs')
        for name, witness in fields.items():
            if Path(name).name != name or not name.endswith('.bin') or not 0 < witness['bytes'] <= 67108864:
                raise RuntimeError('Invalid bounded activation witness')
            path = folder/name
            if path.stat().st_size != witness['bytes'] or digest(path) != witness[backend+'_sha256'] or witness['equal'] is not True or witness['native_sha256'] != witness['original_sha256']:
                raise RuntimeError('Actual complete activation bytes differ: '+backend+'/'+name)
            binary_fields[str(path.relative_to(ROOT))] = witness[backend+'_sha256']
    for ordinal, witness in enumerate(samples):
        path = MODEL/'native-activations'/f'sample-{ordinal:03d}.bin'
        data = path.read_bytes()
        if len(data) != 8 or witness['ordinal'] != ordinal or witness['status'] or witness['token'] != ids[ordinal]:
            raise RuntimeError('Qualified device sample metadata differs')
        if struct.unpack('<iI', data) != (ids[ordinal], 0) or digest(path) != witness['sha256']:
            raise RuntimeError('Actual device sample bytes differ')
        binary_fields[str(path.relative_to(ROOT))] = witness['sha256']
    native_cache = json.loads((MODEL/'native-activations/cache-admission.json').read_text())
    original_cache = json.loads((MODEL/'original-activations/cache-admission.json').read_text())
    if len(native_cache) != 256 or len(original_cache) != 255:
        raise RuntimeError('Retained cache control counts differ')
    for observations, groups in ((native_cache, 12), (original_cache, 13)):
        if observations[0]['needed'] != 131080 or observations[0]['position'] != 0 or observations[0]['before_capacity'] != 256:
            raise RuntimeError('Retained whole-prompt growth differs')
        if any(v['capacity'] != 139264 or v['accounted_bytes'] != groups*139264*1408 for v in observations):
            raise RuntimeError('Retained physical extent/group accounting differs')
        if sum(v['capacity'] != v['before_capacity'] for v in observations) != 1:
            raise RuntimeError('Retained actual growth count differs')
    if native_cache[1]['needed'] != 131080 or native_cache[1]['position'] != 131072 or original_cache[1]['needed'] != 131081 or original_cache[1]['position'] != 131073:
        raise RuntimeError('Retained first-decode control difference changed')
    keys = ('needed', 'position', 'before_capacity', 'capacity', 'accounted_bytes')
    exact_control_equal = ([{k: v[k] for k in keys} for v in native_cache] ==
                           [{k: v[k] for k in keys} for v in original_cache])
    if exact_control_equal:
        raise RuntimeError('Failed cache controls unexpectedly match')
    allocator = json.loads((MODEL/'original-activations/allocator-settings.json').read_text())
    settings = allocator['allocator_settings']
    if (allocator['backend'] != 'native' or allocator['torch_version'] != '2.13.0a0+9186a08b2c.nv26.07' or
        allocator['cuda_version'] != '13.3' or settings['PYTORCH_CUDA_ALLOC_CONF'] != '' or
        settings['max_split_size'] != -1 or settings['garbage_collection_threshold'] != 0 or
        settings['expandable_segments'] is not False or settings['max_round_threshold'] != -1 or
        settings['max_cached_size'] != -1 or any(settings['roundup_power2_divisions'].values()) or
        any(allocator['environment'].values())):
        raise RuntimeError('Observed default native allocator profile differs')
    record['retained_failed_model_exit_code'] = 125
    record['diagnostic_numerical_fields_verified'] = True
    record['cache_difference'] = dict(native_checks=256, original_checks=255,
        native_groups=12, original_groups=13, actual_capacity=139264,
        native_accounted_bytes=2353004544, original_accounted_bytes=2549088256,
        extra_original_group_bytes=196083712, exact_control_call_sequence_equal=False,
        allocation_and_memory_gate_parity_accepted=False)
    record['installed_default_native_allocator_profile_observed'] = True
    metadata = {}
    for path in sorted(MODEL.rglob('*')):
        if path.suffix in ('.json', '.jsonl', '.log') and path.is_file():
            if path.stat().st_size > 16*1024**2:
                raise RuntimeError('Metadata file exceeds bounded inventory')
            metadata[str(path.relative_to(MODEL))] = digest(path)
    if len(metadata) != 48 or len(binary_fields) != 4436:
        raise RuntimeError('Complete evidence inventory differs')
    after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    before = json.loads((MODEL/'reference-before.json').read_text())
    if after['State']['Running'] or after['State']['Pid'] or o.reference_processes():
        raise RuntimeError('Frozen reference state changed')
    if any(before[k] != after[k] for k in ('Id', 'Image', 'Config', 'HostConfig')):
        raise RuntimeError('Frozen reference configuration changed')
    canonical = lambda values: sorted(json.dumps(v, sort_keys=True) for v in values)
    if canonical(before['Mounts']) != canonical(after['Mounts']):
        raise RuntimeError('Frozen reference mounts changed')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU not free at read-only verification')
    record.update(exit_code=0, model_result_sha256=inputs.MODEL_RESULT_SHA256,
                  fields_sha256=inputs.FIELDS_SHA256, fields_verified=2090,
                  matched_field_bytes=2829270416, complete_binary_files_verified=4436,
                  device_samples_verified=256, metadata_sha256=metadata,
                  complete_binary_sha256=binary_fields, source_manifests_verified=sources,
                  artifacts_sha256=artifacts, retired_arms=retired,
                  reference_stopped=True, reference_configuration_preserved=True,
                  gpu_free=True, model_supervisor_absent=True)
except BaseException as error:
    record['errors'].append(dict(type=type(error).__name__, message=str(error)))
finally:
    if acquired:
        try:
            o.check_lease(fd, ROOT/'coordination/gpu.lock')
        except BaseException as error:
            record['exit_code'] = 125
            record['errors'].append(dict(phase='lease-postflight', type=type(error).__name__, message=str(error)))
    record['ended_ns'] = time.time_ns()
    save()
    os.close(fd)
print(json.dumps({k: v for k, v in record.items() if k not in ('complete_binary_sha256', 'artifacts_sha256', 'metadata_sha256', 'source_manifests_verified')}, sort_keys=True), flush=True)
raise SystemExit(record['exit_code'])
