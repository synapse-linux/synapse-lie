# SPDX-License-Identifier: MIT
"""Directly compare the two verified current GPU captures without extraction."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import importlib.util
import json
import struct
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RAW = ROOT / 'evidence/native-deferred-flow-state-logits-observation-r1/raw'
CAMPAIGN = 'native-deferred-flow-state-logits-r1'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


proof = dict(exit_code=1, errors=[], started_ns=time.time_ns(),
             scope='Direct local byte comparison of every548 equivalent-frontier computed GPU fields and256 actual eight-byte device samples; original final pending recurrent candidate excluded',
             command=['python3', '-B', str(Path(__file__).relative_to(ROOT))],
             complete_conversion_accepted=False, performance_accepted=False,
             script_sha256=digest(Path(__file__)))
try:
    helper = ROOT / 'tools/tensorfold-v061/deferred-flow-evidence.py'
    spec = importlib.util.spec_from_file_location('deferred_evidence', helper)
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    qualified = load(ROOT / 'evidence/native-deferred-flow-qualification-observation-r3/raw/result.json')
    gate = load(RAW / 'result.json')
    checks.qualification(qualified)
    checks.activation(gate, qualified)
    comparison = load(RAW / 'field-comparison.json')
    fields = {v['name']: v for v in comparison['fields']}
    if len(fields) != 548 or len(comparison['fields']) != 548:
        raise RuntimeError('Computed field coverage differs')
    if {name for name in fields if name.startswith('logits-')} != {f'logits-{i:03d}.bin' for i in range(256)}:
        raise RuntimeError('Complete vocabulary capture coverage differs')
    outputs = load(RAW / 'output-comparison.json')
    ids = outputs['original_ids']
    if len(ids) != 256 or outputs['native_ids'] != ids or outputs['device_selected_ids'] != ids:
        raise RuntimeError('Complete generated sequence differs')
    manifest = load(RAW / 'activation-manifest.json')
    samples = {}
    seen = {'native': set(), 'original': set()}
    archives = {}
    for side in ('native', 'original'):
        base = ROOT / ('evidence/native-deferred-flow-state-' + side + '-collection-r1')
        audit = load(base / 'archive/members-verification.json')
        collection = load(base / 'metadata-r1/raw/verification.json')
        postflight = load(base / 'metadata-r1/raw/postflight.json')
        archive = base / 'archive/evidence.tar.gz'
        if any(v['exit_code'] for v in (audit, collection, postflight)):
            raise RuntimeError('Archive or independent postflight not verified')
        if collection['compiled_source_manifest_sha256'] != gate['compiled_source_manifest_sha256']:
            raise RuntimeError('Archive/source binding differs')
        sha = digest(archive)
        if any(v['archive_sha256'] != sha or v['archive_bytes'] != archive.stat().st_size
               for v in (audit, collection, postflight)):
            raise RuntimeError('Verified archive changed')
        archives[side] = (archive, collection)

    def binaries(tf, side):
        prefix = CAMPAIGN + '/' + side + '-activations/'
        expected_members = archives[side][1]['files']
        for member in tf:
            path = Path(member.name)
            if (not member.isfile() or path.is_absolute() or '..' in path.parts
                    or member.name not in expected_members or member.name in seen[side]):
                raise RuntimeError('Unexpected or duplicate archive member')
            seen[side].add(member.name)
            if not member.name.endswith('.bin'):
                continue
            if not member.name.startswith(prefix):
                raise RuntimeError('Binary capture outside its selected side')
            name = member.name[len(prefix):]
            with tf.extractfile(member) as handle:
                if name.startswith('sample-'):
                    if side != 'native' or member.size != 8 or name in samples:
                        raise RuntimeError('Sample ABI or coverage differs')
                    index = int(name[7:10])
                    if name != f'sample-{index:03d}.bin' or not 0 <= index < 256:
                        raise RuntimeError('Unexpected device sample index')
                    raw = handle.read()
                    token, status = struct.unpack('<iI', raw)
                    if status != 0 or not 0 <= token < 248320 or token != ids[index]:
                        raise RuntimeError('Actual device token/status differs')
                    if hashlib.sha256(raw).hexdigest() != manifest[side + '-activations/' + name]:
                        raise RuntimeError('Device sample manifest differs')
                    samples[name] = dict(token=token, status=status)
                    continue
                if name not in fields or member.size != fields[name]['bytes']:
                    raise RuntimeError('Computed field name or size differs')
                yield name, handle, member.size
        if seen[side] != set(expected_members):
            raise RuntimeError('Archive member coverage differs')

    compared = []
    with ExitStack() as stack:
        tables = {side: stack.enter_context(tarfile.open(value[0], 'r|gz'))
                  for side, value in archives.items()}
        native = iter(binaries(tables['native'], 'native'))
        original = iter(binaries(tables['original'], 'original'))
        while True:
            left, right = next(native, None), next(original, None)
            if left is None or right is None:
                if left is not None or right is not None:
                    raise RuntimeError('Computed capture count differs')
                break
            name, ln, size = left
            if name != right[0] or size != right[2]:
                raise RuntimeError('Computed capture ordering or size differs')
            hashes = [hashlib.sha256(), hashlib.sha256()]
            count = 0
            while True:
                a, b = ln.read(1024 * 1024), right[1].read(1024 * 1024)
                if a != b:
                    offset = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    raise RuntimeError(f'Computed GPU bytes differ: {name} at {count + offset}')
                if not a:
                    break
                hashes[0].update(a)
                hashes[1].update(b)
                count += len(a)
            if count != size:
                raise RuntimeError('Computed capture length differs')
            for side, h in zip(('native', 'original'), hashes):
                if h.hexdigest() != fields[name][side + '_sha256'] or h.hexdigest() != manifest[side + '-activations/' + name]:
                    raise RuntimeError('Actual computed field manifest differs')
            if name.startswith('logits-') and size != 248320 * 2:
                raise RuntimeError('Complete vocabulary vector size differs')
            compared.append(dict(name=name, bytes=size, exact=True, sha256=hashes[0].hexdigest()))
    if {v['name'] for v in compared} != set(fields) or len(compared) != 548 or len(samples) != 256:
        raise RuntimeError('Complete field/sample coverage differs')
    captured = 2 * sum(v['bytes'] for v in compared) + 256 * 8
    if captured != gate['captured_bytes']:
        raise RuntimeError('Raw capture byte accounting differs')
    proof.update(exit_code=0, fields=compared, computed_fields_exact=548,
                 full_vocab_logit_vectors=256, actual_device_samples=samples,
                 actual_sampled_ids_verified=256, captured_bytes=captured,
                 archives_sha256={side: digest(value[0]) for side, value in archives.items()},
                 members_verified={side: len(value) for side, value in seen.items()},
                 compiled_source_manifest_sha256=gate['compiled_source_manifest_sha256'],
                 native_executable_sha256=gate['native_executable_sha256'],
                 helper_sha256=digest(helper), pending_last_recurrent_row_excluded=True)
except BaseException as error:
    proof['errors'].append(dict(type=type(error).__name__, message=str(error)))
finally:
    proof['ended_ns'] = time.time_ns()
    with (OUT / 'result.json').open('x') as handle:
        handle.write(json.dumps(proof, indent=2) + '\n')
print(json.dumps({k: v for k, v in proof.items() if k not in ('fields', 'actual_device_samples')}))
raise SystemExit(proof['exit_code'])
