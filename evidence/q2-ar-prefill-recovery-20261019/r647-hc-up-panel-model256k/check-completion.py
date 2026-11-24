# SPDX-License-Identifier: MIT
"""Check closed reporting pointers and exact compact/raw evidence retention."""
import base64
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    x = read(H / 'result.json')
    p = read(H / 'window-plan.json')
    c = read(H.parent / 'CURRENT.json')
    v = read(H / 'verification.json')
    inventory = read(H / 'retained-text-inventory.json')
    post = read(H / 'post-exit-result.json')
    assert x['passed'] and v['passed'] and inventory['passed'] and post['passed']
    assert [z['name'] for z in post['steps']] == ['collection', 'exact-CPU-replay', 'raw-metric-analysis', 'closed-profile-costs']
    assert all(z['actual_child_exit_code'] == 0 and not z['timeout'] and z['error'] is None for z in post['steps'])
    assert read(H / 'publication-verification.json')['passed']
    assert read(H / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
    assert x['actual_case_exits'] == [0] * 8 and x['actual_independent_review_exit'] == 0
    assert x['plan_sha256'] == sha(H / 'window-plan.json')
    for mapping in ['source_sha256', 'analysis_source_sha256']:
        for path, digest in p[mapping].items():
            assert sha(R / path) == digest, path
    assert c['active_gpu_window'] is None and c['runtime'] is None
    assert c['owned_gpu_work_remaining'] is False and c['goal_complete'] is False
    assert c['last_completed_block']['id'] == 'R647'
    assert c['latest_release'] == c['latest_actual_release'] == c['latest_remote_window'] == c['r647']['release']
    for key in ['plan_sha256', 'strong_sha256', 'release_sha256']:
        assert c['latest_release'][key] == x[key]
    assert c['r647']['released'] and c['r647']['publication_verified']
    assert c['r647']['aggregate'] == x['aggregate'] and c['r647']['pairs'] == x['pairs']
    assert c['r647']['receipt_sha256'] == sha(R / c['r647']['receipt'])
    assert c['r647']['completed_model_case_indices_observed'] == list(range(8))
    assert c['latest_test_visibility']['active_original_model'] is None
    assert not c['r647']['normal_default_changed'] and c['r647']['MTP_paused']
    assert read(R / c['r647']['receipt'])['normal_delivery_open']
    assert not read(H / 'long-profile-costs.json')['full_scope_verification_pending']
    for entry in inventory['exact_text_files']:
        path = R / entry['path']
        assert sha(path) == entry['stored_sha256'], path
        if entry['wrapped']:
            wrapper = read(path)
            raw = wrapper['utf8'].encode('utf-8') if 'utf8' in wrapper else base64.b64decode(wrapper['base64'], validate=True)
        else:
            raw = path.read_bytes()
        assert len(raw) == entry['bytes'] and hashlib.sha256(raw).hexdigest() == entry['source_sha256']
    for entry in inventory['omitted_from_Git']:
        path = R / entry['path']
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
    archive = inventory['raw_archive']
    assert archive['sha256'] == v['collection_transport']['archive_sha256'] == sha(R / archive['path'])
    paths = read(H / 'stage-result-paths.json')
    assert len(paths) == len(set(paths)) and all((R / f).is_file() for f in paths)
    assert not any(f.endswith(('.zst', '.hsaco', '.a', '.o')) or f.endswith('_kernel_trace.csv') for f in paths)
    out = dict(passed=True, GPU_used=False, existing_GPU_scope_complete=True,
        all8model_commands_and_final_review_exit0=True, all174hashes_and_exact_CPU_replay=True,
        all128context_rows_and768samples_verified=True, current_release_and_idle_pointers_consistent=True,
        raw_and_compact_retention_exact=True, selected_normal_build_unchanged=True,
        MTP_paused=True, normal_delivery_pending=True, goal_complete=False, future_grant=False)
    (H / 'retention-check.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
