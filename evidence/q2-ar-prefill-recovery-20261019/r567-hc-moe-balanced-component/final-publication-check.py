# SPDX-License-Identifier: MIT
"""Audit saved qualification and publication without another device run."""
import hashlib
import json
import tarfile
from pathlib import Path

R = Path.cwd()
H = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
record_path = R / 'docs/development/validation/qwen-hc-moe-balanced-component-2026-10-29.json'
record = read(record_path)
run = H / record['label']
verification = read(H / 'verification.json')
replay = read(H / 'remote-full-array-replay.json')
review = read(run / 'independent-review.json')
assert record['passed'] and verification['passed'] and replay['passed']
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert read(H / 'remote-full-array-replay-exit.json')['actual_exit_code'] == 0
assert sha(H / 'window-plan.json') == sha(run / 'plan.json') == record['plan_sha256']
assert sha(run / 'strong-closure.json') == record['strong_sha256']
assert sha(run / 'release.json') == record['release_sha256']
inventory = replay['artifact_hashes_verified']
assert len(inventory) == record['artifact_hashes_verified'] == 31
for name, expected in inventory.items():
    if name != 'arrays.bin.gz':
        assert sha(run / name) == expected, name
with tarfile.open(H / 'metadata.tar.gz') as archive:
    members = [m for m in archive.getmembers() if m.isfile()]
    # The archive contains 30 inventoried artifacts plus closure and release.
    assert len(members) == 32
    for member in members:
        assert not member.name.startswith('/') and '..' not in Path(member.name).parts
        relative = str(Path(member.name).relative_to(record['label']))
        expected = (inventory[relative] if relative in inventory else
                    {'strong-closure.json': record['strong_sha256'],
                     'release.json': record['release_sha256']}[relative])
        assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == expected
assert review['passed'] and review['plan_sha256'] == record['plan_sha256']
assert review['exact_parent_array_pairs'] == record['numerics']['exact_parent_array_pairs'] == 96
assert sum(w['witness_values'] for w in review['fp64_witnesses']) == 737856
assert record['timing']['favorable_pairs'] == record['timing']['pairs'] == 6
assert record['timing']['candidate_range_below_parent_range']
assert record['timing']['latency_change_percent'] < 0
for path, expected in record['source_sha256'].items():
    assert sha(R / path) == expected, path
assert not record['normal_default_changed'] and not record['model_performance_measured']
assert verification['external_passed'] and record['external_two_scans_pass']
assert record['CPU_peak_c'] < record['CPU_limit_c'] == 100
assert read(H / 'publication-thermal/result.json')['exit_code'] == 0
assert record['leases'] == [] and record['lease_policy'] == 'owner-waived-five-fds'
assert not record['ports_verified'] and not record['future_grant']
out = dict(passed=True, GPU_used=False, new_remote_work=False,
           original_metadata_artifacts_verified=30, frozen_inventory_count=31,
           remote_raw_array_replay_preserved=True, publication_sha256=sha(record_path),
           positive_component_pending_model_delivery=True)
(H / 'final-publication-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
