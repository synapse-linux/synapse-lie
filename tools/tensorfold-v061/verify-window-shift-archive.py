# SPDX-License-Identifier: MIT
"""Validate every complete window archive member locally; no model arithmetic."""
from pathlib import Path
import argparse
import importlib.util
import json
import time

p = argparse.ArgumentParser(description=__doc__)
for key in ('archive', 'verification', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
ROOT = Path(__file__).resolve().parents[2]
for path in (a.archive, a.verification, a.output):
    if not path.resolve().is_relative_to(ROOT / 'evidence'):
        p.error('All paths must remain within this worktree private evidence')
a.output.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('window_archive_evidence', Path(__file__).with_name('window-shift-evidence.py'))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
record = {'scope': 'Local complete window archive/raw GPU witness verification only; no model/performance acceptance',
          'exit_code': 125, 'errors': [], 'started_ns': time.time_ns()}
try:
    proof = json.loads(a.verification.read_text())
    if proof['exit_code'] or proof['scope'] != 'Immutable evidence, artifact and process-retirement verification only':
        raise RuntimeError('Collection is not verified')
    if a.archive.stat().st_size != proof['archive_bytes'] or e.digest(a.archive) != proof['archive_sha256']:
        raise RuntimeError('Archive identity differs')
    if {Path(name).parts[0] for name in proof['files']} != {'native-window-shift-qualification-r1'}:
        raise RuntimeError('Unexpected campaign inventory')
    count, size = e.unpack_archive(a.archive, proof['files'], a.output / 'raw')
    if count != proof['files_verified']:
        raise RuntimeError('Archive member coverage differs')
    campaign = a.output / 'raw/native-window-shift-qualification-r1'
    gate = json.loads((campaign / 'result.json').read_text())
    expected = [('sm121-build', 0), ('cpu-contract-ordinary', 0), ('cpu-contract-asan', 0)]
    expected += [('equal-input-' + mode, 0) for mode in e.MODES]
    if gate['exit_code'] or e.digest(campaign / 'result.json') != proof['qualification_sha256'] or (
            not gate['numerical_qualified'] or not gate['sources_and_artifacts_preserved'] or
            [(x['name'], x['exit_code']) for x in gate['arms']] != expected or
            gate['production_model_selection'] or gate['complete_conversion_accepted'] or gate['performance_accepted']):
        raise RuntimeError('Qualification binding/scope differs')
    audit = e.audit_operators(campaign)
    if any(audit[k] != proof[k] for k in audit):
        raise RuntimeError('Actual complete raw witness inventory differs from collection')
    record.update(audit, qualification_sha256=proof['qualification_sha256'],
                  archive_sha256=proof['archive_sha256'], files_verified=count, archived_member_bytes=size,
                  gpu_run=False, cpu_model_forward=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
record['ended_ns'] = time.time_ns()
(a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
