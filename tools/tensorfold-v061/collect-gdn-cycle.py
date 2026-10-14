# SPDX-License-Identifier: MIT
"""Immutable complete cycle evidence in bounded partitions and fresh retirement checks."""
from pathlib import Path
import argparse
import fcntl
import importlib.util
import json
import os
import re
import tarfile
import time

p = argparse.ArgumentParser(description=__doc__)
for key in ('capsule', 'attempt'):
    p.add_argument('--' + key, required=True)
p.add_argument('--postflight', action='store_true')
a = p.parse_args()
match = re.fullmatch(r'native-gdn-cycle-collection-(meta|case-[0-7])-r1', a.attempt)
if not match or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected a known owned cycle evidence partition/capsule')
raw_case = None if match[1] == 'meta' else int(match[1][-1])
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
CAMPAIGN = ROOT / 'evidence/native-gdn-cycle-qualification-r4'
WITNESSES = ROOT / 'evidence/native-gdn-cycle-qualification-r2'
FAILED = ROOT / 'evidence/native-gdn-cycle-qualification-r1'
MOUNT_FAILED = ROOT / 'evidence/native-gdn-cycle-qualification-r3'
BUILD = ROOT / 'builds/native-gdn-cycle-qualification-r4'
OUT = ROOT / 'evidence' / a.attempt
QUALIFICATION_SHA256 = 'FREEZE_AFTER_ACTUAL_QUALIFICATION'
if a.postflight:
    OUT.resolve(strict=True)
else:
    OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


o = module('cycle_collection_observer', SOURCE / 'tools/spark-run.py')
e = module('cycle_collection_evidence', ROOT / 'capsules' / a.capsule / 'tools/tensorfold-v061/gdn-cycle-evidence.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'exit_code': 125, 'errors': [],
          'scope': 'Immutable evidence, artifact and process-retirement verification only',
          'postflight': a.postflight, 'raw_case': raw_case, 'production_model_selection': False,
          'complete_conversion_accepted': False, 'performance_accepted': False}


def save(name, value):
    with (OUT / name).open('x') as handle:
        handle.write(json.dumps(value, indent=2) + '\n')


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    if e.digest(CAMPAIGN / 'result.json') != QUALIFICATION_SHA256:
        raise RuntimeError('Frozen complete cycle numerical qualification changed')
    gate = json.loads((CAMPAIGN / 'result.json').read_text())
    expected = [('sdk-build', 0), ('cpu-cycle-ordinary', 0), ('cpu-cycle-asan', 0)]
    expected += [('equal-input-' + mode, 0) for mode in e.MODES]
    if gate['exit_code'] or not gate.get('ended_ns') or [(x['name'], x['exit_code']) for x in gate['arms']] != expected:
        raise RuntimeError('Actual cycle qualification arm coverage differs')
    if not gate['numerical_qualified'] or not gate['gpu_numerical_run'] or not gate['sources_and_artifacts_preserved'] or any(
            gate[key] for key in ('production_model_selection', 'complete_conversion_accepted',
                                 'performance_accepted', 'graph_owner_qualified', 'hardware_cuda_fault_qualified')):
        raise RuntimeError('Cycle qualification acceptance scope differs')
    for name, _ in expected:
        arm = json.loads((CAMPAIGN / name / 'result.json').read_text())
        if arm['exit_code'] or arm['errors'] or arm.get('signals') or not arm['container_removed'] or (
                arm['container_exit_code'] or arm['state_after']['Running'] or arm['state_after']['Pid'] or
                arm['state_after']['ExitCode'] or arm['gpu'] != name.startswith('equal-input-') or
                arm['image'] != 'sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a'):
            raise RuntimeError('Actual owned container result/retirement differs: ' + name)
    record['owned_containers_removed'] = len(expected)
    for name, h in gate['retained_artifacts_sha256'].items():
        if e.digest(Path(name)) != h:
            raise RuntimeError('Retained qualified artifact changed')
    if len(gate['retained_artifacts_sha256']) != 89:
        raise RuntimeError('Preserved artifact inventory differs')
    for name, h in gate['candidate_artifacts_sha256'].items():
        if e.digest(BUILD / name) != h:
            raise RuntimeError('Candidate artifact changed')
    sources = [Path(name) for name in gate['source_files_verified']]
    sources.append(ROOT / 'capsules' / a.capsule)
    if Path(gate['capsule']).name != 'a49a1e2bcd203484':
        raise RuntimeError('Qualified numerical source capsule differs')
    for source in sources:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if e.digest(source / name) != h:
                raise RuntimeError('Immutable source changed')
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    failed = json.loads((FAILED / 'result.json').read_text())
    if failed['exit_code'] != 125 or not failed.get('ended_ns') or (
            [(x['name'], x['exit_code']) for x in failed['arms']] != [('sdk-build', 1)]):
        raise RuntimeError('First actual template failure changed')
    failed_arm = json.loads((FAILED / 'sdk-build/result.json').read_text())
    if failed_arm['gpu'] or failed_arm['container_exit_code'] != 1 or not failed_arm['container_removed']:
        raise RuntimeError('First failure was not the retired CPU SDK template arm')
    if e.digest(WITNESSES / 'result.json') != '4c8a666ff074d9fc58f0f975f7fbb0f4571456b40c746b05291b0a58a78ebc65' or (
            e.digest(WITNESSES / 'equal-input-ordinary/operator/result.json') !=
            '88358289e96e7afff52b492c6a0267c7f549b7fa05805e77e81db9acb9665d4e'):
        raise RuntimeError('Immutable second attempt/frozen complete witness changed')
    if e.digest(MOUNT_FAILED / 'result.json') != '7509a6d010d369abe5a522359a7ffc9aac469cfe08070461a925269814b658eb':
        raise RuntimeError('Previous immutable witness mount failure changed')
    audited = e.audit_operators(CAMPAIGN, raw_case, WITNESSES)
    raw_files = audited.pop('raw_files')
    record.update(audited)
    before = json.loads((CAMPAIGN / 'reference-before.json').read_text())
    current = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:
        raise RuntimeError('Reference is active')
    for key in ('Config', 'HostConfig', 'Image', 'Id'):
        if before[key] != current[key]:
            raise RuntimeError('Reference configuration changed')
    canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
    if canon(before['Mounts']) != canon(current['Mounts']):
        raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    record.update(qualification_sha256=QUALIFICATION_SHA256,
                  reference_stopped=True, reference_configuration_preserved=True, gpu_free=True)
    files = {}
    identities = [gate['supervisor'], failed['supervisor']]
    for campaign in (CAMPAIGN, WITNESSES, FAILED, MOUNT_FAILED):
        for path in sorted(campaign.rglob('*')):
            if path.is_symlink():
                raise RuntimeError('Evidence symlink refused')
            if not path.is_file():
                continue
            if path.suffix == '.gz' and campaign == WITNESSES:
                continue
            if path.suffix not in ('.json', '.jsonl', '.log'):
                raise RuntimeError('Uninventoried cycle evidence member')
            if raw_case is None:
                files[str(path.relative_to(ROOT / 'evidence'))] = e.digest(path)
            if path.name.endswith('result.json'):
                item = json.loads(path.read_text())
                candidates = [item.get(k) for k in ('supervisor', 'child', 'collector')] + item.get('owned_processes', [])
                identities.extend(x for x in candidates if x and 'pid' in x and 'start_ticks' in x)
    for name, h in raw_files.items():
        files[name] = h
    original = json.loads((WITNESSES / 'equal-input-ordinary/operator/result.json').read_text())
    declared = {item['archive'] for kind in ('fields', 'inputs') for item in original[kind].values()}
    paths = list(WITNESSES.rglob('*.gz'))
    actual = {path.name for path in paths}
    if actual != declared or len(paths) != 1064 or any(
            path.parent != WITNESSES / 'equal-input-ordinary/operator' for path in paths):
        raise RuntimeError('Whole-campaign compressed witness inventory differs')
    record['original_jit_artifacts_sha256'] = {str(path.relative_to(BUILD)): e.digest(path)
        for path in sorted((BUILD / 'cache').rglob('*')) if path.is_file() and not path.is_symlink()}
    if a.postflight:
        prior = json.loads((OUT / 'verification.json').read_text())
        if prior['exit_code'] or files != prior['files'] or (
                record['original_jit_artifacts_sha256'] != prior['original_jit_artifacts_sha256']):
            raise RuntimeError('Archived cycle evidence/compiler artifacts changed')
        if e.digest(OUT / 'evidence.tar.gz') != prior['archive_sha256']:
            raise RuntimeError('Archive changed')
        identities.append(prior['supervisor'])
        record.update(archive_bytes=prior['archive_bytes'], archive_sha256=prior['archive_sha256'])
    unique = {(x['pid'], x['start_ticks']): x for x in identities}
    for pid, ticks in unique:
        live = o.identity(pid)
        if live and live['start_ticks'] == ticks:
            raise RuntimeError('Recorded owned process remains')
    record.update(owned_identities_absent=len(unique), files_verified=len(files))
    if not a.postflight:
        record.update(files=files, identities=identities)
        with tarfile.open(OUT / 'evidence.tar.gz', 'w:gz', compresslevel=1) as tf:
            for name in files:
                tf.add(ROOT / 'evidence' / name, arcname=name, recursive=False)
        record['archive_bytes'] = (OUT / 'evidence.tar.gz').stat().st_size
        if record['archive_bytes'] > 4 * 1024**3:
            raise RuntimeError('Archive exceeds bounded transport')
        record['archive_sha256'] = e.digest(OUT / 'evidence.tar.gz')
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns()
    save('postflight.json' if a.postflight else 'verification.json', record)
    os.close(fd)
print(json.dumps({k: v for k, v in record.items() if k not in ('files', 'identities', 'original_jit_artifacts_sha256')}), flush=True)
raise SystemExit(record['exit_code'])
