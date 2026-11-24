# SPDX-License-Identifier: MIT
"""Reuse the qualified read-only observer with count-only boundary projection."""
import hashlib
import json
from pathlib import Path


H = Path(__file__).resolve().parent
R = H.parents[1]
base = H / 'inspect-active-task.py'
module = R / 'tools/qualification/mini_trajectory_boundary.py'
qualified = json.loads((H / 'live-audit-qualification.json').read_bytes())
expected = next(row['sha256'] for row in qualified['source_pins']
                if row['path'] == str(base.relative_to(R)))
assert hashlib.sha256(base.read_bytes()).hexdigest() == expected
extra = module.read_text()
dependency = 'from mini_trajectory_audit import fingerprint, summarize\n'
assert extra.count(dependency) == 1
# The observer embeds the exact shared count module first. Reuse those two
# definitions directly; no new package is imported or installed on the target.
extra = extra.replace(dependency, '')
source = base.read_text()
replacements = {
    "source = AUDIT.read_text() + '\\n' + r'''":
        "source = AUDIT.read_text() + '\\n' + " + repr(extra) + " + '\\n' + r'''",
    'trajectory=summarize(trajectory)': 'trajectory=boundary(trajectory)',
    "'active-task-audit-'": "'active-repetition-boundary-'",
    'record = dict(actual_exit_code=result.returncode, read_only=True,':
        'record = dict(actual_exit_code=result.returncode, read_only=True,\n'
        + '              boundary_module_sha256=' + repr(hashlib.sha256(module.read_bytes()).hexdigest()) + ',\n'
        + '              base_observer_sha256=' + repr(expected) + ',',
    "out['task_verdict_inferred'] = False": r'''out['task_verdict_inferred'] = False
out['context_telemetry'] = {}
def numeric_projection(value, prefix='', depth=0):
    assert depth <= 8
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = prefix + '.' + key if prefix else key
            if type(child) in (int, float, bool):
                result[path] = child
            elif isinstance(child, dict):
                result.update(numeric_projection(child, path, depth + 1))
    return result
for name in ('diagnostics', 'cache', 'prompt_budget', 'preparation'):
    out['context_telemetry'][name] = numeric_projection(after.get(name))
''',
}
for old, new in replacements.items():
    assert source.count(old) == 1, old
    source = source.replace(old, new)
exec(compile(source, str(base), 'exec'))
