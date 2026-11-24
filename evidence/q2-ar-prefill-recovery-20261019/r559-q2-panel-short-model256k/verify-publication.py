# SPDX-License-Identifier: MIT
"""Independently reconstruct published rates from all saved sample timings."""
import csv
import hashlib
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda path: json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


result_path = R/'docs/development/validation/qwen-q2-panel-short-model256k-result-2026-10-29.json'
d = read(result_path)
p = read(H/'window-plan.json')
root = H/p['label']
review = read(root/'independent-review.json')
strong = read(root/'strong-closure.json')
external = read(H/'external-check.json')
assert d['passed'] and read(H/'postprocess-result.json')['passed']
assert sha(root/'independent-review.json') == strong['artifact_hashes']['independent-review.json']
assert sha(root/'strong-closure.json') == d['strong_sha256']
assert sha(root/'release.json') == d['release_sha256'] == external['release_sha256']
assert external['passed'] and len(external['scans']) == 2
assert d['leases'] == [] and d['lease_policy'] == 'owner-waived-five-fds'
assert not d['normal_default_changed'] and not d['quality_assessed']
for name, digest in d['outputs'].items():
    assert sha(R/name) == digest
base = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
curve_path = base/'Q2-PANEL-SHORT-MODEL256K-R559.csv'
samples_path = base/'Q2-PANEL-SHORT-MODEL256K-R559-SAMPLES.csv'
for path in [curve_path, samples_path, H/'PROFILE-PHASES.csv', H/'PROFILE-STAGES.csv']:
    raw = path.read_bytes()
    assert raw.endswith(b'\n') and b'\r' not in raw
curve = list(csv.DictReader(curve_path.open()))
samples = list(csv.DictReader(samples_path.open()))
assert len(curve) == 128 and len(samples) == 768
assert [int(x['context']) for x in curve] == list(range(2048, 262145, 2048))
original = {(run['case'], point['context']): (run, point) for run in review['runs'] for point in run['points']}
assert len(original) == len(samples)
seen = set()
for row in samples:
    identity = row['case'], int(row['context'])
    assert identity not in seen
    seen.add(identity)
    run, point = original[identity]
    assert row['candidate'] == str(run['candidate'])
    assert row['measured'] == str(run['performance_assessed'])
    assert row['warmup'] == str(run['predeclared_process_warmup'])
    for key in ['prefill_ns', 'decode_ns', 'total_ns', 'checkpoint_capture_ns',
                'checkpoint_restore_ns', 'snapshot_payload_bytes']:
        assert int(row[key]) == point[key]
    for field, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        assert math.isclose(float(row[field]), tokens*1e9/int(row[key]), rel_tol=1e-12)
assert seen == set(original)
measured = [row for row in samples if row['measured'] == 'True']
assert len(measured) == 512 and len([row for row in samples if row['warmup'] == 'True']) == 256


def rate(rows, key, tokens):
    assert rows
    return tokens*len(rows)*1e9/sum(int(row[key]) for row in rows)


for row, point in zip(curve, d['points'], strict=True):
    for candidate, arm in [('False', 'control'), ('True', 'candidate')]:
        rows = [x for x in measured if x['context'] == row['context'] and x['candidate'] == candidate]
        assert len(rows) == 2
        for field, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
            expected = rate(rows, key, tokens)
            assert math.isclose(expected, point[arm][field], rel_tol=1e-12)
            assert math.isclose(expected, float(row[arm+'_'+field]), rel_tol=1e-12)
for region in d['regions'].values():
    low, high = region['context']
    for candidate, arm in [('False', 'control'), ('True', 'candidate')]:
        rows = [x for x in measured if low <= int(x['context']) <= high and x['candidate'] == candidate]
        for field, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
            assert math.isclose(rate(rows, key, tokens), region['arms'][arm][field], rel_tol=1e-12)
record = dict(passed=True, GPU_used=False, result_sha256=sha(result_path), curve_rows=128,
    sample_rows=768, measured_rows=512, warmup_rows=256, independent_equal_token_arithmetic=True,
    all_raw_timing_fields_preserved=True, CSV_line_endings='LF', no_excluded_samples=True,
    strong_sha256=d['strong_sha256'], release_sha256=d['release_sha256'],
    source_sha256=sha(Path(__file__)), normal_default_changed=False)
(H/'publication-verification.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
