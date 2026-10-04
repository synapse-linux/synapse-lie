# SPDX-License-Identifier: MIT
"""Locally verify every archived operator operand and actual original/native byte pair."""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive', type=Path, required=True)
p.add_argument('--verification', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--prior-raw', type=Path)
a = p.parse_args()
a.output.mkdir(exist_ok=False)
record = {'scope': 'Local archive, full serialized operands and complete GPU original/native byte verification; no model forward',
          'exit_code': 125, 'errors': []}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


try:
    verification = json.loads(a.verification.read_text())
    if verification['exit_code'] or verification['scope'] != 'Immutable evidence, artifact and process-retirement verification only':
        raise RuntimeError('Collection is not verified')
    if a.archive.stat().st_size != verification['archive_bytes'] or digest(a.archive) != verification['archive_sha256']:
        raise RuntimeError('Archive identity differs')
    manifest = verification['files']
    raw_root = a.output / 'raw'
    seen, total = set(), 0
    with tarfile.open(a.archive, 'r:gz') as tf:
        for member in tf:
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts or member.name in seen or member.name not in manifest:
                raise RuntimeError('Unexpected archive member')
            if not 0 <= member.size <= 128 * 1024**2:
                raise RuntimeError('Unbounded archive member')
            total += member.size
            if total > 4 * 1024**3:
                raise RuntimeError('Unbounded uncompressed archive')
            data = tf.extractfile(member).read()
            if len(data) != member.size or hashlib.sha256(data).hexdigest() != manifest[member.name]:
                raise RuntimeError('Archive member identity differs')
            target = raw_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            seen.add(member.name)
    if seen != set(manifest) or len(seen) != verification['files_verified']:
        raise RuntimeError('Archive coverage differs')
    top = {Path(name).parts[0] for name in seen}
    if len(top) != 1:
        raise RuntimeError('Unexpected campaign count')
    campaign = raw_root / top.pop()
    gate = json.loads((campaign / 'result.json').read_text())
    if gate['exit_code'] or digest(campaign / 'result.json') != verification['qualification_sha256']:
        raise RuntimeError('Campaign binding differs')
    fixtures = campaign / 'original-fixtures'
    original = json.loads((fixtures / 'result.json').read_text())
    count = original['case_count']
    if original['exit_code'] or count not in (142, 154) or len(original['cases']) != count:
        raise RuntimeError('Original case coverage differs')
    for name, item in original['fixture_manifest'].items():
        path = fixtures / name
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise RuntimeError('Original raw identity differs')
    fields, numerical_bytes, live = [], 0, []
    for item in original['cases']:
        name = 'case-' + str(item['index']).zfill(3)
        packet = (fixtures / (name + '.bin')).read_bytes()
        if packet[:8] != b'LIEGDN1\0':
            raise RuntimeError('Invalid operand packet')
        header = list(struct.unpack_from('<20I', packet, 8))
        if header != item['params'] or header[0] != 1:
            raise RuntimeError('Actual operand metadata differs')
        at, blobs = 88, []
        for _ in range(23 + (4 * header[16] if header[1] else 0)):
            size, = struct.unpack_from('<Q', packet, at)
            at += 8
            if at + size > len(packet):
                raise RuntimeError('Truncated actual operand')
            blobs.append(packet[at:at + size])
            at += size
        if at != len(packet):
            raise RuntimeError('Trailing operand packet bytes')
        expected = blobs[20] + blobs[21] + blobs[22]
        old = (fixtures / (name + '-original.bin')).read_bytes()
        new = (campaign / 'native-fields' / (name + '-native.bin')).read_bytes()
        if expected != old or old != new or len(old) != item['expected_bytes'] or hashlib.sha256(new).hexdigest() != item['original_sha256']:
            raise RuntimeError('Actual complete numerical bytes differ')
        fields.append({'name': name, 'bytes': len(new), 'sha256': hashlib.sha256(new).hexdigest(), 'exact': True})
        numerical_bytes += len(old) + len(new)
        if item['index'] >= 142:
            plan = struct.unpack('<' + 'i' * (len(blobs[8]) // 4), blobs[8])
            read_slot, written_slot = max(plan[1::3]), max(plan[2::3])
            if written_slot != header[8] - 1 or read_slot != header[8] - 1 or header[19] != header[8]:
                raise RuntimeError('Actual high-slot read/write coverage differs')
            live.append({'case': item['index'], 'capacity': header[8], 'highest_slot_read': read_slot,
                         'highest_slot_written': written_slot, 'key_type': header[7]})
    if a.prior_raw:
        if count != 154:
            raise RuntimeError('Prior comparison requires extended matrix')
        for i in range(142):
            name = 'case-' + str(i).zfill(3)
            for suffix in ('.bin', '-original.bin'):
                if (fixtures / (name + suffix)).read_bytes() != (a.prior_raw / 'original-fixtures' / (name + suffix)).read_bytes():
                    raise RuntimeError('Actual original prefix operands/output changed')
        record['preceding_operand_output_pairs_unchanged'] = 142
    record.update(archive_sha256=verification['archive_sha256'], archive_members_verified=len(seen),
                  archive_uncompressed_bytes=total, complete_raw_pairs_verified=count, numerical_raw_bytes_compared=numerical_bytes,
                  raw_fields=fields, actual_live_slots_verified=live, production_model_selected=False,
                  complete_conversion_accepted=False, performance_accepted=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({k: v for k, v in record.items() if k not in ('raw_fields', 'actual_live_slots_verified')}), flush=True)
raise SystemExit(record['exit_code'])
