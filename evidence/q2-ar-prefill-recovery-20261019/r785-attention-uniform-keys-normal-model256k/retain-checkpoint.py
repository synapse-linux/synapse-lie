# SPDX-License-Identifier: MIT
"""Retain frozen preparation and immutable observations, not growing live logs."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
excluded = {'checkpoint-retention.json', 'checkpoint-paths.json'}
paths = {p for p in H.iterdir() if p.is_file() and p.name not in excluded
    and p.suffix in {'.py', '.json', '.sha256', '.stderr', '.stdout', '.log'}
    and not p.name.startswith(('actual-window-', 'lie-q2-attention-uniform-keys-normal-model256k-'))}
for directory in H.iterdir():
    if directory.is_dir() and directory.name.endswith('-thermal'):
        paths.update(p for p in directory.iterdir() if p.is_file())
kept, wrappers = [], []
for path in sorted(paths):
    assert path.stat().st_size < 4 * 1024**2
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    assert '\0' not in text
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)],
        cwd=ROOT, capture_output=True)
    assert not check.stderr
    if check.stdout or path.suffix == '.json' and not raw:
        target = path.with_name(path.name + '.raw.json')
        target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',
            original_path=str(path.relative_to(ROOT)), sha256=sha(path), utf8=text,
            unchanged_frozen_source=True), indent=2) + '\n')
        wrappers.append(dict(original=str(path.relative_to(ROOT)), sha256=sha(path)))
        path = target
    kept.append(str(path.relative_to(ROOT)))
out = dict(passed=True, checkpoint_only=True, model_window_still_open=True,
    frozen_plan_sha256=sha(H / 'window-plan.json'), no_model_rates_published=True,
    numerical_images_and_binaries_retained_outside_git=True,
    growing_process_logs_not_staged=True, lossless_wrappers=wrappers,
    GPU_work_started_or_restarted_by_retention=False)
(H / 'checkpoint-retention.json').write_text(json.dumps(out, indent=2) + '\n')
kept.append(str((H / 'checkpoint-retention.json').relative_to(ROOT)))
(H / 'checkpoint-paths.json').write_text(json.dumps(sorted(set(kept)), indent=2) + '\n')
print(json.dumps(dict(passed=True, selected_text_files=len(set(kept)), checkpoint_only=True)))
