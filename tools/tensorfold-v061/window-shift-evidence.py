# SPDX-License-Identifier: MIT
"""Opaque GPU witness/archive validation only; no model arithmetic."""
from pathlib import Path
import gzip
import hashlib
import json
import struct
import tarfile

MODES = ('ordinary', 'memcheck', 'initcheck', 'racecheck', 'synccheck')
PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
SOURCE_SHA = 'f0c89a55f101cac9491c2f948be701003e003e343642b70686f463d60639a28a'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def raw_witness(path, expected_bytes):
    if type(expected_bytes) is not int or not 0 <= expected_bytes <= 512 * 1024**2:
        raise RuntimeError('Unbounded declared GPU witness')
    h = hashlib.sha256()
    size = 0
    with gzip.open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            size += len(block)
            if size > expected_bytes:
                raise RuntimeError('Compressed witness exceeds declared raw prefix')
            h.update(block)
    if size != expected_bytes:
        raise RuntimeError('Compressed witness raw length differs')
    return h.hexdigest()


def unpack_archive(archive, manifest, destination):
    seen = set()
    total = 0
    with tarfile.open(archive, 'r:gz') as tf:
        for member in tf:
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts or (
                    relative.as_posix() != member.name or member.name in seen or member.name not in manifest):
                raise RuntimeError('Unexpected archive member')
            if not 0 <= member.size <= 1024**3:
                raise RuntimeError('Unbounded archive member')
            total += member.size
            if total > 8 * 1024**3:
                raise RuntimeError('Unbounded uncompressed collection')
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            size = 0
            with tf.extractfile(member) as source, target.open('xb') as dest:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    size += len(block)
                    h.update(block)
                    dest.write(block)
            if size != member.size or h.hexdigest() != manifest[member.name]:
                raise RuntimeError('Actual archive member identity differs')
            seen.add(member.name)
    if seen != set(manifest):
        raise RuntimeError('Archive coverage differs')
    return len(seen), total


def audit_operators(campaign):
    geometries = [list(x) + list(y) for x in ((5120, 8240, 3), (10240, 16480, 3), (10240, 10240, 9))
                  for y in ((1, 1, 1), (2, 3, 33), (36, 3, 65), (2, 1, 2048))]
    geometries += [[256, 512, taps, 2, 3, 33] for taps in (1, 2, 4, 7, 16, 31, 32)]
    frozen = {}
    controls = {}
    archive_count = raw_bytes = 0
    for mode in MODES:
        arm = campaign / ('equal-input-' + mode)
        report = json.loads((arm / 'operator/result.json').read_text())
        if report['exit_code'] or report['case_count'] != 19 or report['control_count'] != 475 or (
                len(report['cases']) != 19 or report['errors'] or report['original_pin'] != PIN or
                report['original_source_sha256'] != SOURCE_SHA):
            raise RuntimeError('Incomplete original/native source/control binding: ' + mode)
        text = (arm / 'command.log').read_text()
        if mode in ('memcheck', 'initcheck', 'synccheck') and 'ERROR SUMMARY: 0 errors' not in text:
            raise RuntimeError('Actual CUDA sanitizer summary differs: ' + mode)
        if mode == 'racecheck' and '0 errors, 0 warnings' not in text:
            raise RuntimeError('Actual racecheck summary differs')
        for index, case in enumerate(report['cases']):
            if case['case'] != index or case['geometry'] != geometries[index] or len(case['controls']) != 25:
                raise RuntimeError('Case/geometry/kept/graph coverage differs')
            c, width, taps, layers, streams, rows = case['geometry']
            window_bytes = streams * layers * taps * c * 2
            projection_bytes = layers * (rows + 4) * width * 2
            replay_modes = ('ordinary', 'guard-zero', 'guard-one', 'graph-zero', 'graph-one')
            names = {str(index) + '-' + label + '.bin.gz' for label in ('projection', 'initial-window')}
            names |= {str(index) + '-' + str(policy) + '-' + replay + '-window-equal.bin.gz'
                      for policy in range(5) for replay in replay_modes}
            if set(case['archives']) != names:
                raise RuntimeError('Complete compressed member inventory differs')
            for name, item in case['archives'].items():
                path = arm / 'operator' / name
                if path.is_symlink() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                    raise RuntimeError('Compressed raw member changed: ' + name)
                size = projection_bytes if name.endswith('-projection.bin.gz') else window_bytes
                raw_sha = raw_witness(path, size)
                raw_bytes += size
                archive_count += 1
                key = (index, name)
                if mode == 'ordinary':
                    frozen[key] = raw_sha
                elif frozen.get(key) != raw_sha:
                    raise RuntimeError('Complete raw witness differs across sanitizer arms: ' + name)
            lengths = [rows // streams + (i < rows % streams) for i in range(streams)]
            starts = [0]
            for length in lengths:
                starts.append(starts[-1] + length)
            policies = [[0] * streams, [min(1, length) for length in lengths],
                        [max(0, length - 1) for length in lengths], lengths,
                        [min(i % 3, length) for i, length in enumerate(lengths)]]
            expected_bytes = {'window': window_bytes, 'projection': projection_bytes,
                              'table': layers * streams * 8, 'counts': streams * 4,
                              'starts': (streams + 1) * 4, 'guard': 4}
            for ci, control in enumerate(case['controls']):
                policy, replay = ci // 5, replay_modes[ci % 5]
                name = str(index) + '-' + str(policy) + '-' + replay
                if (control['name'], control['mode'], control['kept']) != (name, replay, policies[policy]):
                    raise RuntimeError('Accepted-prefix/capture control coverage differs')
                fields = control['fields']
                if set(fields) != set(expected_bytes) or any(fields[k]['bytes'] != n for k, n in expected_bytes.items()):
                    raise RuntimeError('Complete compared field byte inventory differs')
                window = fields['window']
                if window['archive'] != name + '-window-equal.bin.gz' or (
                        window['sha256'] != frozen[(index, window['archive'])] or
                        window['archive_sha256'] != case['archives'][window['archive']]['sha256'] or
                        fields['projection']['sha256'] != frozen[(index, str(index) + '-projection.bin.gz')]):
                    raise RuntimeError('Compared raw field binding differs')
                if (replay.endswith('one') or not any(policies[policy])) and (
                        window['sha256'] != frozen[(index, str(index) + '-initial-window.bin.gz')]):
                    raise RuntimeError('Suppressed/zero-accept window witness differs')
                for label, words in (('counts', policies[policy]), ('starts', starts), ('guard', [int(replay.endswith('one'))])):
                    if fields[label]['sha256'] != hashlib.sha256(struct.pack('<' + 'i' * len(words), *words)).hexdigest():
                        raise RuntimeError('Immutable control witness differs: ' + label)
                if control['exact_bytes'] != sum(expected_bytes.values()):
                    raise RuntimeError('Control byte accounting differs')
        total = sum(v['exact_bytes'] for case in report['cases'] for v in case['controls'])
        if total != report['exact_bytes']:
            raise RuntimeError('Comparison byte accounting differs')
        controls[mode] = {'cases': 19, 'controls': 475, 'exact_bytes': total,
                          'result_sha256': digest(arm / 'operator/result.json'),
                          'command_log_sha256': digest(arm / 'command.log')}
    return {'actual_controls': controls, 'compressed_raw_members_verified': archive_count,
            'complete_raw_bytes_verified': raw_bytes}
