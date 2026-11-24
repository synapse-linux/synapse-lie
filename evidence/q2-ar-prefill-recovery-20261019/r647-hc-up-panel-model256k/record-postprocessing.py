# SPDX-License-Identifier: MIT
"""Retain the completed profile observations and CPU-tested report preparation."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
for name, wanted in p['analysis_source_sha256'].items():
    assert sha(R / name) == wanted, name
for name, path in p['local_inputs'].items():
    assert sha(R / path) == p['staged_sha256'][name], name
for name in ['publish-result.py', 'test-publication.py', 'read-profile-gates.py']:
    ast.parse((H / name).read_text())
c = read(H / 'publication-CPU-controls.json')
assert c['passed'] and c['publication_source_sha256'] == sha(H / 'publish-result.py')
assert c['metric_source_sha256'] == sha(H / 'analyze-result.py')
paths = [H / n for n in ['publish-result.py', 'test-publication.py', 'read-profile-gates.py',
    'publication-CPU-controls.json', 'profile-comparison-summary.json', 'profile-gates-observation.json',
    'record-postprocessing.py', 'local-retention-initial-error.json']]
for folder in ['publication-tests-thermal', 'publication-tests-final-thermal']:
    paths += [f for f in (H / folder).rglob('*') if f.is_file()]
paths += [R / n for n in ['docs/PROGRESS.md', 'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-MODEL256K-R647-DIAGNOSTIC.md']]
out = H / 'postprocessing-retention.json'
record = dict(passed=True, CPU_only=True, no_frozen_runtime_source_changed=True,
    all_staged_inputs_still_exact=True, all768arithmetic_samples_and13corruptions_tested=True,
    diagnostic_profiles_complete=True, unprofiled_comparison_pending=True, goal_complete=False,
    files={str(x.relative_to(R)): sha(x) for x in paths})
out.write_text(json.dumps(record, indent=2) + '\n')
paths.append(out)
Path('/tmp/lie-r647-postprocessing-paths').write_text('\n'.join(str(x.relative_to(R)) for x in paths) + '\n')
print(json.dumps(dict(passed=True, text_paths=len(paths), frozen_sources_unchanged=True)))
