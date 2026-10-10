# SPDX-License-Identifier: MIT
"""Verify every archived prefill operand and complete original/native byte pair."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive', type=Path, required=True)
p.add_argument('--verification', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('prefill_archive_verifier', Path(__file__).with_name('gdn-prefill-evidence.py'))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
record = {'scope': 'Local archive, full serialized operands and complete GPU original/native byte verification; no model forward',
          'exit_code': 125, 'errors': []}
try:
    proof = v.read(a.verification)
    if proof['exit_code'] or proof['scope'] != 'Immutable evidence, artifact and process-retirement verification only':
        raise RuntimeError('Prefill collection is not verified')
    if a.archive.stat().st_size != proof['archive_bytes'] or v.digest(a.archive) != proof['archive_sha256']:
        raise RuntimeError('Prefill archive identity differs')
    manifest = proof['files']
    raw_root, seen, total = a.output / 'raw', set(), 0
    with tarfile.open(a.archive, 'r:gz') as tf:
        for member in tf:
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts or member.name in seen or member.name not in manifest:
                raise RuntimeError('Unexpected prefill archive member')
            if not 0 <= member.size <= 512 * 1024**2:
                raise RuntimeError('Unbounded prefill archive member')
            total += member.size
            if total > 4 * 1024**3:
                raise RuntimeError('Unbounded uncompressed prefill archive')
            data = tf.extractfile(member).read()
            if len(data) != member.size or hashlib.sha256(data).hexdigest() != manifest[member.name]:
                raise RuntimeError('Prefill archive member identity differs')
            target = raw_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            seen.add(member.name)
    if seen != set(manifest) or len(seen) != proof['files_verified'] or {Path(name).parts[0] for name in seen} != {'native-gdn-prefill-restore-r1'}:
        raise RuntimeError('Prefill archive coverage differs')
    actual = v.verify_operator(raw_root / 'native-gdn-prefill-restore-r1')
    for key in ('qualification_sha256', 'operator_cases_exact', 'original_native_raw_pairs_verified', 'actual_controls', 'numerical_raw_bytes_compared'):
        if actual[key] != proof[key]:
            raise RuntimeError('Prefill archive qualification binding differs')
    record.update(actual, archive_sha256=proof['archive_sha256'], archive_members_verified=len(seen),
                  archive_uncompressed_bytes=total, production_model_selected=False,
                  complete_conversion_accepted=False, performance_accepted=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({k: value for k, value in record.items() if k not in ('raw_fields', 'actual_controls')}), flush=True)
raise SystemExit(record['exit_code'])
