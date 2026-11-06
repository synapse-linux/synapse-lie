# SPDX-License-Identifier: MIT
"""Reconcile earlier decode intake with the final collected strong inventory."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


plan = read(H / 'window-plan.json')
root = H / plan['label']
verification = read(H / 'verification.json')
assert verification['passed'] and read(H / 'publication-verification.json')['passed']
assert read(H / 'finish-closed-result.json')['passed']
strong = read(root / 'strong-closure.json')
assert sha(root / 'strong-closure.json') == verification['strong_sha256']
source = read(H / 'closed-decode-source.json')
attribution = read(H / 'closed-decode-attribution.json')
assert attribution['passed'] and attribution['source_sha256'] == sha(H / 'closed-decode-source.json')
assert source['plan_sha256'] == sha(H / 'window-plan.json')
for profile in source['profiles']:
    for key in ('review', 'trace'):
        name = profile[key + '_path']
        assert sha(root / name) == profile[key + '_sha256'] == strong['artifact_hashes'][name]
    with (root / profile['trace_path']).open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: (int(row['Start_Timestamp']), int(row['End_Timestamp'])))
    step = False
    counts, durations = Counter(), Counter()
    for row in rows:
        if '::EmbedKernel(' in row['Kernel_Name']:
            step = int(row['Grid_Size_X']) == 256
        if step:
            counts[row['Kernel_Name']] += 1
            durations[row['Kernel_Name']] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
    assert dict(counts) == profile['counts']
    assert dict(durations) == profile['durations_ns']
    arm = 'candidate' if profile['candidate'] else 'control'
    families = [row for row in attribution['families'] if row['arm'] == arm]
    assert sum(row['kernel_ns'] for row in families) == sum(durations.values())
out = dict(passed=True, GPU_used=False, new_model_requests=0,
    strong_sha256=verification['strong_sha256'], source_sha256=sha(H / 'closed-decode-source.json'),
    attribution_sha256=sha(H / 'closed-decode-attribution.json'),
    both_original_reviews_and_traces_match_final_strong_inventory=True,
    both_complete_decode_maps_reproduced_from_final_local_CSV=True,
    all_family_integer_sums_exact=True, model_throughput_measured=False,
    source_sha256_of_reconciler=sha(Path(__file__)))
(H / 'closed-decode-final-reconciliation.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
