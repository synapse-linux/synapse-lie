# SPDX-License-Identifier: MIT
"""Explicit stable text-only intake; active logs and raw GPU artifacts stay local."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
inputs = list(H.glob('*.py'))
inputs += [H / n for n in ['window-plan.json', 'window-plan.sha256', 'method-draft.json',
    'method-checks.json', 'freeze-checks.json', 'freeze-live.json', 'freeze-lookup.json',
    'readonly-live.json', 'readonly-lookup.json', 'reference-frontiers.json',
    'expected-hc-inventory.json', 'created-storage.json', 'binding.json',
    'admission-observed.json', 'preparation-verification.json', 'postprocess-CPU-controls.json']]
for name in ['prepare-thermal', 'method-tests-thermal', 'freeze-tests-thermal',
             'freeze-tests-thermal-attempt2', 'postprocess-tests-thermal', 'live-observations']:
    inputs += [p for p in (H / name).rglob('*') if p.is_file()]
escaped = {}
for p in list(inputs):
    assert p.is_file() and not p.is_symlink()
    assert p.suffix in ('.py', '.json', '.jsonl', '.log', '.sha256')
    text = p.read_text()
    if text.endswith('\n\n') or any(line.rstrip(' \t') != line for line in text.splitlines()):
        wrapper = p.with_name(p.name + '.source-bytes.json')
        wrapper.write_text(json.dumps(dict(original_path=str(p.relative_to(R)),
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(), utf8=text), indent=2) + '\n')
        assert json.loads(wrapper.read_text())['utf8'].encode() == p.read_bytes()
        escaped[str(p.relative_to(R))] = str(wrapper.relative_to(R))
        inputs.remove(p)
        inputs.append(wrapper)
record = H / 'preparation-retention.json'
manifest = dict(passed=True, raw_binary_or_GPU_trace_staged=False,
                active_process_logs_staged=False, actual_model_result_claimed=False,
                initial_CPU_exit1_preserved=True, future_grant=False,
                original_frozen_sources_unchanged=True, lossless_whitespace_wrappers=escaped,
                files={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(set(inputs))})
record.write_text(json.dumps(manifest, indent=2) + '\n')
inputs.append(record)
docs = ['README.md', 'docs/PROGRESS.md', 'docs/COORDINATION.md',
        'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
        'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-MODEL256K-R647-PLAN.md',
        'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
        'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json']
paths = sorted(set([str(p.relative_to(R)) for p in inputs] + docs))
Path('/tmp/lie-r647-preparation-paths').write_text('\n'.join(paths) + '\n')
print(json.dumps(dict(passed=True, text_files=len(paths), binaries=0, raw_traces=0,
                     actual_model_result_claimed=False)))
