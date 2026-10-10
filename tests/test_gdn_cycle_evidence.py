# SPDX-License-Identifier: MIT
"""CPU metadata corruption refusals on retained GPU reports; no model arithmetic."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--report', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
ROOT = Path(__file__).resolve().parents[1]
if not a.output.resolve().is_relative_to(ROOT / 'evidence'):
    p.error('Parser fixtures must stay in this worktree evidence directory')
a.output.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('cycle_evidence_fixture', ROOT / 'tools/tensorfold-v061/gdn-cycle-evidence.py')
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
original = json.loads(a.report.read_text())
record = {'scope': __doc__, 'exit_code': 125, 'errors': [], 'controls': [],
          'input_report_sha256': hashlib.sha256(a.report.read_bytes()).hexdigest(),
          'gpu_run': False, 'cpu_model_forward': False}


def control(name, mutation=None):
    report = copy.deepcopy(original)
    if mutation:
        mutation(report)
    refused = False
    try:
        e.audit_report(report)
    except (RuntimeError, KeyError, ValueError, TypeError):
        refused = True
    record['controls'].append({'name': name, 'refused': refused, 'expected_refusal': bool(mutation)})
    if refused != bool(mutation):
        raise RuntimeError('Actual metadata parser refusal differs: ' + name)


def forge_zero_window(report):
    label = 'case-00-round-04-conv-after-commit'
    report['fields'][label]['sha256'] = '0' * 64
    report['cases'][0]['rounds'][4]['fields']['conv-after-commit']['sha256'] = '0' * 64


try:
    control('complete-original-GPU-metadata')
    control('missing-case', lambda r: r['cases'].pop())
    control('wrong-geometry', lambda r: r['cases'][7].update(capacity_rows=2047))
    control('wrong-action', lambda r: r['cases'][0]['rounds'][8].update(action='full'))
    control('cohort-reordering', lambda r: r['cases'][1]['rounds'][1].update(ids=[101, 102, 103]))
    control('early-parity-publication', lambda r: r['cases'][0]['rounds'][0]['before'].update(current_parity=1))
    control('failed-commit-publication', lambda r: r['cases'][0]['rounds'][8]['after'].update(phase=0))
    control('missing-pending-bank', lambda r: r['fields'].pop('case-00-initial-k'))
    control('raw-prefix-only', lambda r: r['fields']['case-00-initial-recurrent'].update(bytes=4))
    control('input-inventory', lambda r: r['inputs'].pop('case-07-initial-bias'))
    control('top-round-binding', lambda r: r['cases'][0]['rounds'][0]['fields']['q'].update(sha256='0' * 64))
    control('zero-accept-window-mutation', forge_zero_window)
    control('comparison-accounting', lambda r: r.update(exact_bytes=r['exact_bytes'] - 1))
    control('invented-performance-acceptance', lambda r: r.update(performance_accepted=True))
    control('event-observation-missing', lambda r: r['cases'][0].update(actual_not_ready_polls=0))
    record.update(exit_code=0, passing_controls=1, refusals=14)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
(a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
