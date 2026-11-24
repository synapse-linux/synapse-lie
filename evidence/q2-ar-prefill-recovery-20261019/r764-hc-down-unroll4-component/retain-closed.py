# SPDX-License-Identifier: MIT
"""Retain bounded text evidence; pin large raw artifacts without adding them to Git."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert read(H / 'result.json')['passed'] and read(H / 'verification.json')['passed']
dirs = ['r758-q8-cu-normal-model256k', 'r762-hc-down-unroll4-build',
        'r763-hc-down-unroll4-build-r2', 'r764-hc-down-unroll4-component']
paths = set()
ledgers = []
excluded = []


def retain(path):
    assert path.is_file() and not path.is_symlink()
    if path.stat().st_size > 2 * 1024**2:
        excluded.append(dict(path=str(path.relative_to(R)), bytes=path.stat().st_size, sha256=sha(path)))
        return
    raw = path.read_bytes()
    value = raw.decode('utf-8')
    assert '\0' not in value
    if any(line.endswith((' ', '\t')) for line in value.splitlines()) or value.endswith('\n\n'):
        target = path.with_name(path.name + '.raw.json')
        target.write_text(json.dumps(dict(schema='lie.frozen-text.v1', original_path=str(path.relative_to(R)),
            sha256=hashlib.sha256(raw).hexdigest(), utf8=value, unchanged_frozen_source=True), indent=2) + '\n')
        assert read(target)['utf8'].encode() == raw
        paths.add(target)
    else:
        paths.add(path)


text_extensions = {'.py', '.json', '.jsonl', '.sha256', '.csv', '.xml', '.txt', '.log', '.stderr', '.stdout'}
for name in dirs:
    d = E / name
    plan_name = 'window-plan.json' if name in (dirs[0], dirs[3]) else 'masked-build-plan.json'
    p = read(d / plan_name)
    run = d / p['label']
    strong = read(run / 'strong-closure.json')
    ledgers.append(dict(label=p['label'], plan_sha256=sha(d / plan_name),
        artifact_hashes=strong['artifact_hashes'], strong_sha256=sha(run / 'strong-closure.json'),
        release_sha256=sha(run / 'release.json'),
        model_payload_hashed=False, raw_arrays_committed=False,
        verification=str((d / 'verification.json').relative_to(R))))
    for path in d.iterdir():
        if path.is_file() and (path.suffix in text_extensions or path.name.endswith('.first-failure')):
            retain(path)
    for sub in d.iterdir():
        if sub.is_dir() and sub.name.endswith('thermal'):
            for path in sub.iterdir():
                if path.is_file(): retain(path)
    for n in ('strong-closure.json', 'release.json', 'independent-review.json', 'admission.json',
              'keeper-progress.jsonl', 'plan.json', 'build-case-result.json',
              'build.stderr.log', 'build.stdout.log', 'review.log', 'review.log.stderr'):
        if (run / n).is_file(): retain(run / n)
    if name == dirs[0]:
        for pattern in ('*-case-review.json', '*-command.json', '*-exit.json', '*-storage.json'):
            for path in run.glob(pattern): retain(path)
        for pattern in ('*/loaded-codeobjects.json', 'case-*.usage.json'):
            for path in run.glob(pattern): retain(path)
    elif name in dirs[1:3]:
        for n in ('build-hc.py', 'input-contract.json', 'retained/native-record.json'):
            retain(d / 'package-inputs' / n)
        workspace = run / 'workspace'
        for path in workspace.iterdir():
            if path.is_file() and path.suffix in {'.json', '.stdout', '.stderr', '.xml'}:
                retain(path)
        for prefix in ('workspace/numerical-images', 'independent-numerical-images'):
            for n in ('audit.json', 'parent-ISA.txt', 'candidate-ISA.txt'):
                if (run / prefix / n).is_file(): retain(run / prefix / n)
    else:
        for path in (run / 'k16-unroll4').iterdir():
            if path.is_file() and path.suffix in text_extensions: retain(path)
        retain(run / 'k16-unroll4/loaded-images/loaded-codeobjects.json')

manifest = dict(passed=True, closed_windows=ledgers, large_text_not_committed=excluded,
    compressed_archives_and_executable_images_not_committed=True,
    full_float_arrays_not_committed=True, no_GPU_work=True,
    normal_selected='R757', HC_unroll4_OFF=True)
(H / 'closed-evidence-retention.json').write_text(json.dumps(manifest, indent=2) + '\n')
paths.add(H / 'closed-evidence-retention.json')
paths.add(E / 'CURRENT.json')
for n in ('README.md', 'docs/PROGRESS.md', 'docs/COORDINATION.md',
          'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
          'tools/qualification/hc_down_unroll4_component/CMakeLists.txt'):
    paths.add(R / n)
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
for pattern in ('Q8-CU-NORMAL-MODEL256K-R758*', 'HC-DOWN-UNROLL4-COMPONENT-R764*'):
    paths.update(D.glob(pattern))
for n in ('LATEST-EXPERIMENT-TESTS.md', 'HC-DOWN-UNROLL4-PREPARATION-R760.md', 'HC-DOWN-UNROLL4-QUALIFIER-R761.md'):
    paths.add(D / n)
paths.update((R / 'docs/development/validation').glob('*r758-2026-11-05.json'))
paths.update((R / 'docs/development/validation').glob('*r764-2026-11-05.json'))
for path in paths:
    assert path.is_file() and path.suffix not in ('.o', '.a', '.gz', '.zst', '.hsaco')
    path.read_bytes().decode('utf-8')
names = sorted(str(x.relative_to(R)) for x in paths)
(H / 'commit-paths.json').write_text(json.dumps(names, indent=2) + '\n')
print(json.dumps(dict(passed=True, retained_text_files=len(names),
    retained_text_bytes=sum((R / n).stat().st_size for n in names),
    large_text_files_hash_pinned_only=len(excluded), binary_or_full_array_files_added=0)))
