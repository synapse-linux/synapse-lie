# SPDX-License-Identifier: MIT
"""Stream-verify every collected multi member and reconstruct complete packet outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import tarfile
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive', type=Path, required=True)
p.add_argument('--verification', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--packets-output', type=Path)
p.add_argument('--original-output', type=Path)
a = p.parse_args()
ROOT = Path(__file__).resolve().parents[2]
for path in (a.archive, a.verification, a.output, a.packets_output, a.original_output):
    if path and not path.resolve().is_relative_to(ROOT / 'evidence'):
        p.error('Every path must be within this worktree private evidence')
a.output.mkdir(exist_ok=False)
record = {'scope': 'Local complete archive/packet/raw GPU byte verification only; no model or performance acceptance',
          'exit_code': 125, 'errors': [], 'started_ns': time.time_ns()}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def copy_bytes(source, n, destination=None):
    h = hashlib.sha256()
    while n:
        block = source.read(min(n, 1024 * 1024))
        if not block: raise RuntimeError('Truncated actual packet field')
        n -= len(block); h.update(block)
        if destination: destination.write(block)
    return h.hexdigest()


def equal(paths):
    size = paths[0].stat().st_size
    if any(path.stat().st_size != size for path in paths): raise RuntimeError('Complete raw lengths differ')
    files = [path.open('rb') for path in paths]
    try:
        for block in iter(lambda: files[0].read(1024 * 1024), b''):
            if any(handle.read(len(block)) != block for handle in files[1:]):
                raise RuntimeError('Actual complete raw bytes differ')
        if any(handle.read(1) for handle in files[1:]): raise RuntimeError('Complete raw suffix differs')
    finally:
        for handle in files: handle.close()
    return size * len(paths)


try:
    verification = json.loads(a.verification.read_text()); mode = verification['mode']
    if verification['exit_code'] or verification['scope'] != 'Immutable evidence, artifact and process-retirement verification only' or (
            mode not in ('packets', 'original', 'native')):
        raise RuntimeError('Collection is not verified')
    if a.archive.stat().st_size != verification['archive_bytes'] or digest(a.archive) != verification['archive_sha256']:
        raise RuntimeError('Archive identity differs')
    manifest = verification['files']; raw_root = a.output / 'raw'; seen = set(); total = 0
    with tarfile.open(a.archive, 'r:gz') as tf:
        for member in tf:
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts or relative.as_posix() != member.name or member.name in seen or member.name not in manifest:
                raise RuntimeError('Unexpected archive member')
            if not 0 <= member.size <= 1024**3: raise RuntimeError('Unbounded archive member')
            total += member.size
            if total > 8 * 1024**3: raise RuntimeError('Unbounded uncompressed collection')
            target = raw_root / relative; target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256(); got = 0
            with tf.extractfile(member) as source, target.open('xb') as dest:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    got += len(block); h.update(block); dest.write(block)
            if got != member.size or h.hexdigest() != manifest[member.name]:
                raise RuntimeError('Actual archive member identity differs')
            seen.add(member.name)
    if seen != set(manifest) or len(seen) != verification['files_verified']:
        raise RuntimeError('Archive coverage differs')
    if {Path(name).parts[0] for name in seen} != {'native-gdn-multi-qualification-r1', 'native-gdn-multi-qualification-r2'}:
        raise RuntimeError('Unexpected campaign inventory')
    prior = raw_root / 'native-gdn-multi-qualification-r1'
    campaign = raw_root / 'native-gdn-multi-qualification-r2'
    gate = json.loads((campaign / 'result.json').read_text())
    qualification_hash = digest(campaign / 'result.json')
    expected_arms = [('diagnostic-build', 0), ('preserved-original-verification', 0), ('comparison-negative', 99)]
    expected_arms += [('equal-input-' + name, 0) for name in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck')]
    if gate['exit_code'] or qualification_hash != verification['qualification_sha256'] or not gate['numerical_qualified'] or (
            not gate['all_fields_exact'] or gate['operator_cases_exact'] != 34 or
            [(x['name'], x['exit_code']) for x in gate['arms']] != expected_arms or
            gate['production_model_selection'] or gate['complete_conversion_accepted'] or gate['performance_accepted']):
        raise RuntimeError('Qualification binding differs')
    fixtures = prior / 'original-fixtures'; original = json.loads((fixtures / 'result.json').read_text())
    if original['exit_code'] or original['case_count'] != 34 or len(original['cases']) != 34 or (
            digest(fixtures / 'result.json') != gate['fixture_report_sha256']):
        raise RuntimeError('Original fixture binding differs')
    if [x['index'] for x in original['cases']] != list(range(34)):
        raise RuntimeError('Original case inventory differs')
    for item in original['cases']:
        if len(item['params']) != 10 or len(item['field_bytes']) != 17 or any(
                type(n) != int or n < 0 or n > 512 * 1024**2 for n in item['field_bytes']) or (
                sum(item['field_bytes']) != item['expected_bytes']):
            raise RuntimeError('Original field inventory differs')
        name = f'case-{item["index"]:03}'
        if original['fixture_manifest'][name + '-original.bin'] != {'bytes': item['expected_bytes'], 'sha256': item['sha256']}:
            raise RuntimeError('Original raw manifest binding differs')
    raw_fields = []; bytes_verified = 0; prior_bytes_verified = 0
    if mode == 'packets':
        expected_root = a.output / 'expected-fields'; expected_root.mkdir()
        for item in original['cases']:
            name = f'case-{item["index"]:03}'; packet = fixtures / (name + '.bin')
            expected = expected_root / (name + '-expected.bin'); fields = []
            packet_record = original['fixture_manifest'][name + '.bin']
            if packet.stat().st_size != packet_record['bytes'] or digest(packet) != packet_record['sha256']:
                raise RuntimeError('Original packet manifest binding differs')
            with packet.open('rb') as handle, expected.open('xb') as output:
                head = handle.read(48)
                if len(head) != 48 or head[:8] != b'LIEGMU1\0' or list(struct.unpack('<10I', head[8:])) != item['params']:
                    raise RuntimeError('Actual complete packet header differs')
                for index in range(17):
                    word = handle.read(8)
                    if len(word) != 8: raise RuntimeError('Truncated field length')
                    size, = struct.unpack('<Q', word)
                    if size != item['field_bytes'][index] or size > 512 * 1024**2:
                        raise RuntimeError('Actual field geometry differs')
                    before = copy_bytes(handle, size); after = copy_bytes(handle, size, output)
                    fields.append({'index': index, 'bytes': size, 'initial_sha256': before, 'final_sha256': after})
                if handle.read(1): raise RuntimeError('Trailing actual packet bytes')
            if expected.stat().st_size != item['expected_bytes'] or digest(expected) != item['sha256']:
                raise RuntimeError('Complete packet output reconstruction differs')
            raw_fields.append({'name': name, 'bytes': item['expected_bytes'], 'sha256': item['sha256'], 'fields': fields})
            bytes_verified += packet.stat().st_size
        record.update(complete_packets_verified=34, complete_expected_fields_reconstructed=34, packet_bytes_verified=bytes_verified)
    elif mode == 'original':
        for item in original['cases']:
            name = f'case-{item["index"]:03}'; path = fixtures / (name + '-original.bin')
            if path.stat().st_size != item['expected_bytes'] or digest(path) != item['sha256']:
                raise RuntimeError('Actual complete original raw fields differ')
            bytes_verified += path.stat().st_size
            raw_fields.append({'name': name, 'bytes': item['expected_bytes'], 'sha256': item['sha256']})
        record.update(complete_original_witnesses_verified=34, original_raw_bytes_verified=bytes_verified)
    else:
        if not a.packets_output or not a.original_output: raise RuntimeError('Native verification requires complete packet/original controls')
        for directory, expected_mode in ((a.packets_output, 'packets'), (a.original_output, 'original')):
            result = json.loads((directory / 'result.json').read_text())
            if result['exit_code'] or result['mode'] != expected_mode or (
                    result['qualification_sha256'] != qualification_hash or result['fixture_report_sha256'] != gate['fixture_report_sha256']):
                raise RuntimeError('Earlier local collection verification is incomplete')
        for item in original['cases']:
            name = f'case-{item["index"]:03}'; native = campaign / 'native-fields' / (name + '-native.bin')
            orig = a.original_output / 'raw/native-gdn-multi-qualification-r1/original-fixtures' / (name + '-original.bin')
            expected = a.packets_output / 'expected-fields' / (name + '-expected.bin')
            if native.stat().st_size != item['expected_bytes'] or digest(native) != item['sha256']:
                raise RuntimeError('Complete native witness differs')
            bytes_verified += equal([native, orig, expected])
            if item['index'] < 32:
                prior_bytes_verified += equal([native, prior / 'native-fields' / (name + '-native.bin')])
            raw_fields.append({'name': name, 'bytes': item['expected_bytes'], 'sha256': item['sha256'], 'all_three_sources_exact': True})
        record.update(complete_raw_pairs_verified=34, complete_packet_output_pairs_verified=34,
                      preceding_raw_pairs_preserved=32, direct_raw_bytes_compared_including_all_three_sources=bytes_verified,
                      preceding_raw_bytes_compared_including_both_sides=prior_bytes_verified,
                      direct_raw_bytes_compared_including_all_sources_and_prior=bytes_verified + prior_bytes_verified)
    record.update(mode=mode, archive_sha256=verification['archive_sha256'], archive_members_verified=len(seen),
                  qualification_sha256=qualification_hash, fixture_report_sha256=gate['fixture_report_sha256'],
                  archive_uncompressed_bytes=total, raw_fields=raw_fields, production_model_selected=False,
                  complete_conversion_accepted=False, performance_accepted=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns(); (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({k: v for k, v in record.items() if k != 'raw_fields'}), flush=True)
raise SystemExit(record['exit_code'])
