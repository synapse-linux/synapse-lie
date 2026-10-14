# SPDX-License-Identifier: MIT
"""CPU byte-parser corruption fixtures only: no model math, GPU or performance."""
from pathlib import Path
import argparse
import copy
import hashlib
import io
import json
import struct
import subprocess
import sys
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
ROOT = Path(__file__).resolve().parents[1]
if not a.output.resolve().is_relative_to(ROOT / 'evidence'):
    p.error('Private parser evidence must remain within this worktree')
a.output.mkdir(parents=True, exist_ok=False)
PRIOR = 'native-gdn-multi-qualification-r1/'
CURRENT = 'native-gdn-multi-qualification-r2/'
FIXTURES = PRIOR + 'original-fixtures/'
SCOPE = 'Immutable evidence, artifact and process-retirement verification only'
controls = ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck')
arms = [('diagnostic-build', 0), ('preserved-original-verification', 0), ('comparison-negative', 99)]
arms += [('equal-input-' + name, 0) for name in controls]
report = {'scope': __doc__, 'exit_code': 125, 'arms': [], 'errors': []}


def encode(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


cases = []
packets = {}
raws = {}
for index in range(34):
    name = f'case-{index:03}'
    params = [1, 1, 1, 1, 8, 24, 17, index % 2, 897988541, 1]
    # Tiny opaque bytes deliberately cannot represent a model tensor. This
    # fixture exercises complete serialization/reconstruction and refusals.
    final = [bytes([index, field, 0x5a]) for field in range(17)]
    initial = [bytes([index, field, 0xa5]) for field in range(17)]
    raw = b''.join(final)
    packet = b'LIEGMU1\0' + struct.pack('<10I', *params)
    packet += b''.join(struct.pack('<Q', 3) + before + after for before, after in zip(initial, final))
    packets[FIXTURES + name + '.bin'] = packet
    raws[FIXTURES + name + '-original.bin'] = raw
    cases.append({'index': index, 'params': params, 'field_bytes': [3] * 17,
                  'expected_bytes': len(raw), 'sha256': sha(raw)})
base_original = {'exit_code': 0, 'case_count': 34, 'cases': cases, 'fixture_manifest': {
    Path(name).name: {'bytes': len(raw), 'sha256': sha(raw)} for name, raw in {**packets, **raws}.items()}}


def members(mode, mutate=None):
    original = copy.deepcopy(base_original)
    data = dict(packets if mode == 'packets' else raws if mode == 'original' else {})
    if mode == 'native':
        for index in range(34):
            name = f'case-{index:03}'
            raw = raws[FIXTURES + name + '-original.bin']
            data[CURRENT + 'native-fields/' + name + '-native.bin'] = raw
            if index < 32:
                data[PRIOR + 'native-fields/' + name + '-native.bin'] = raw
    if mutate:
        mutate(data, original)
    original_raw = encode(original)
    gate = {'exit_code': 0, 'numerical_qualified': True, 'all_fields_exact': True,
            'operator_cases_exact': 34, 'fixture_report_sha256': sha(original_raw),
            'arms': [{'name': name, 'exit_code': code} for name, code in arms],
            'production_model_selection': False, 'complete_conversion_accepted': False,
            'performance_accepted': False}
    data[FIXTURES + 'result.json'] = original_raw
    data[CURRENT + 'result.json'] = encode(gate)
    return data


def run(name, mode, expected, mutate=None, tar_mutate=None, proof_mutate=None, dependencies=None):
    attempt = a.output / name
    attempt.mkdir()
    data = members(mode, mutate)
    archive = attempt / 'evidence.tar.gz'
    manifest = {key: sha(value) for key, value in data.items()}
    with tarfile.open(archive, 'w:gz') as tf:
        for key, raw in data.items():
            member = tarfile.TarInfo(key)
            member.size = len(raw)
            if tar_mutate and tar_mutate(tf, member, raw, manifest):
                continue
            tf.addfile(member, io.BytesIO(raw))
    proof = {'exit_code': 0, 'scope': SCOPE, 'mode': mode, 'archive_bytes': archive.stat().st_size,
             'archive_sha256': sha(archive.read_bytes()), 'files': manifest,
             'files_verified': len(manifest), 'qualification_sha256': sha(data[CURRENT + 'result.json'])}
    if proof_mutate:
        proof_mutate(proof)
    verification = attempt / 'verification.json'
    verification.write_bytes(encode(proof))
    output = attempt / 'verified'
    argv = [sys.executable, '-B', str(ROOT / 'tools/tensorfold-v061/verify-gdn-multi-archive.py'),
            '--archive', str(archive), '--verification', str(verification), '--output', str(output)]
    if dependencies:
        argv += ['--packets-output', str(dependencies[0]), '--original-output', str(dependencies[1])]
    result = subprocess.run(argv, capture_output=True)
    (attempt / 'stdout.log').write_bytes(result.stdout)
    (attempt / 'stderr.log').write_bytes(result.stderr)
    value = json.loads((output / 'result.json').read_text())
    report['arms'].append({'name': name, 'actual_exit_code': result.returncode,
                           'expected_exit_code': expected, 'errors': value['errors']})
    if result.returncode != expected or value['exit_code'] != expected:
        raise RuntimeError('Actual parser exit differs: ' + name)
    return output


def packet_change(transform, update_manifest=True):
    def mutate(data, original):
        key = FIXTURES + 'case-000.bin'
        data[key] = transform(data[key])
        if update_manifest:
            original['fixture_manifest']['case-000.bin'] = {'bytes': len(data[key]), 'sha256': sha(data[key])}
    return mutate


try:
    pp = run('valid-packets', 'packets', 0)
    oo = run('valid-original', 'original', 0)
    run('valid-native', 'native', 0, dependencies=(pp, oo))
    for name, transform in (
            ('packet-magic', lambda b: b'X' + b[1:]),
            ('packet-params', lambda b: b[:8] + struct.pack('<I', 2) + b[12:]),
            ('packet-size', lambda b: b[:48] + struct.pack('<Q', 4) + b[56:]),
            ('packet-over-budget', lambda b: b[:48] + struct.pack('<Q', 512 * 1024**2 + 1) + b[56:]),
            ('packet-truncated-header', lambda b: b[:47]),
            ('packet-truncated-length', lambda b: b[:52]),
            ('packet-truncated-initial', lambda b: b[:57]),
            ('packet-truncated-final', lambda b: b[:60]),
            ('packet-truncated-last-field', lambda b: b[:-1]),
            ('packet-trailing', lambda b: b + b'X'),
            ('packet-final-corruption', lambda b: b[:59] + bytes([b[59] ^ 1]) + b[60:])):
        run(name, 'packets', 125, mutate=packet_change(transform))
    run('packet-manifest-mismatch', 'packets', 125, mutate=packet_change(lambda b: b[:-1] + b'X', False))
    run('archive-size', 'packets', 125, proof_mutate=lambda x: x.update(archive_bytes=x['archive_bytes'] + 1))
    run('archive-hash', 'packets', 125, proof_mutate=lambda x: x.update(archive_sha256='0' * 64))
    run('archive-count', 'packets', 125, proof_mutate=lambda x: x.update(files_verified=x['files_verified'] + 1))
    run('qualification-binding', 'packets', 125, proof_mutate=lambda x: x.update(qualification_sha256='0' * 64))
    run('collection-failed', 'packets', 125, proof_mutate=lambda x: x.update(exit_code=125))
    run('duplicate-case', 'packets', 125, mutate=lambda d, x: x['cases'][1].update(index=0))
    run('field-total', 'packets', 125, mutate=lambda d, x: x['cases'][0].update(expected_bytes=52))
    run('field-count', 'packets', 125, mutate=lambda d, x: x['cases'][0].update(field_bytes=[3] * 16))
    run('original-manifest-binding', 'packets', 125,
        mutate=lambda d, x: x['fixture_manifest']['case-000-original.bin'].update(sha256='0' * 64))

    def malformed(kind):
        once = [False]
        def mutate(tf, member, raw, manifest):
            if once[0]:
                return False
            once[0] = True
            if kind == 'missing':
                return True
            if kind == 'duplicate':
                tf.addfile(member, io.BytesIO(raw))
                return False
            if kind == 'hash':
                tf.addfile(member, io.BytesIO(bytes([raw[0] ^ 1]) + raw[1:]))
                return True
            old = member.name
            if kind in ('traversal', 'absolute', 'noncanonical'):
                member.name = ('../escape' if kind == 'traversal' else '/escape' if kind == 'absolute' else './' + old)
                manifest[member.name] = manifest.pop(old)
            elif kind == 'symlink':
                member.type = tarfile.SYMTYPE
                member.linkname = '/escape'
                member.size = 0
            elif kind == 'oversize':
                member.size = 1024**3 + 1
                # A malicious size header needs no giant CPU allocation. The
                # verifier must refuse before trying to consume its body.
                header = member.tobuf(format=tarfile.USTAR_FORMAT)
                tf.fileobj.write(header)
                tf.offset += len(header)
                return True
            tf.addfile(member, None if kind == 'symlink' else io.BytesIO(raw))
            return True
        return mutate

    for kind in ('missing', 'duplicate', 'hash', 'traversal', 'absolute', 'noncanonical', 'symlink', 'oversize'):
        run('archive-member-' + kind, 'packets', 125, tar_mutate=malformed(kind))
    run('native-no-controls', 'native', 125)
    run('native-corruption', 'native', 125, dependencies=(pp, oo),
        mutate=lambda d, x: d.update({CURRENT + 'native-fields/case-000-native.bin': b'X' + d[CURRENT + 'native-fields/case-000-native.bin'][1:]}))
    run('prior-native-corruption', 'native', 125, dependencies=(pp, oo),
        mutate=lambda d, x: d.update({PRIOR + 'native-fields/case-000-native.bin': b'X' + d[PRIOR + 'native-fields/case-000-native.bin'][1:]}))
    for directory, filename, name in (
            (pp, 'expected-fields/case-000-expected.bin', 'local-packet-witness-corruption'),
            (oo, 'raw/' + FIXTURES + 'case-000-original.bin', 'local-original-witness-corruption')):
        path = directory / filename
        old = path.read_bytes()
        try:
            path.write_bytes(b'X' + old[1:])
            run(name, 'native', 125, dependencies=(pp, oo))
        finally:
            path.write_bytes(old)
    value = json.loads((pp / 'result.json').read_text())
    try:
        (pp / 'result.json').write_bytes(encode(dict(value, qualification_sha256='0' * 64)))
        run('local-source-binding', 'native', 125, dependencies=(pp, oo))
    finally:
        (pp / 'result.json').write_bytes(encode(value))
    report.update(exit_code=0, passing_controls=3, refusals=len(report['arms']) - 3,
                  gpu_run=False, cpu_model_forward=False)
except BaseException as error:
    report['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    (a.output / 'result.json').write_bytes(encode(report))
print(json.dumps({key: value for key, value in report.items() if key != 'arms'}))
raise SystemExit(report['exit_code'])
