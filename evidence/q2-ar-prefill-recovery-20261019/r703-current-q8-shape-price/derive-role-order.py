# SPDX-License-Identifier: MIT
"""Derive a source-order interpretation; never label it argument capture."""
import collections
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
Q = H.parent / 'r701-ssm-group8-model8k'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def derive(events, generic, gated, anchors, router):
    pending = None
    projected = routed = 0
    queues, found = set(), []
    for row in events:
        name = row['Kernel_Name']
        if name not in anchors | {router, generic, gated}:
            continue
        queues.add(row['Queue_Id'])
        if name in anchors:
            assert pending is None
            pending = 6144
        elif name == router:
            assert pending is None and projected == routed + 1
            routed += 1
        elif name == gated:
            assert pending is None
            pending = 640
        else:
            assert int(row['Grid_Size_X']) % int(row['Workgroup_Size_X']) == 0
            m = int(row['Grid_Size_X']) // int(row['Workgroup_Size_X'])
            if m == 10240:
                assert pending is None
                pending = 2560
            elif m == 2560:
                assert pending is not None
                elapsed = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
                assert elapsed > 0
                found.append(dict(K=pending, elapsed_ns=elapsed,
                    dispatch_id=row['Dispatch_Id'], queue_id=row['Queue_Id']))
                projected += pending == 6144
                pending = None
    assert pending is None and projected == routed == 48 and len(queues) == 1
    assert collections.Counter(x['K'] for x in found) == {640: 48, 2560: 1, 6144: 48}
    return found


base = read(H / 'intake.json')
assert base['passed'] and base['original_R701_review_replay_retirement_verified']
assert all(sha(R / path) == want for path, want in base['sources_sha256'].items())
intake = read(Q / 'intake.json')
p = read(Q / 'window-plan.json')
root = Q / p['label']
strong = read(root / 'strong-closure.json')
evidence, all_rows = [], []
for arm in ['OFF', 'ON']:
    phase = next(x for x in intake['phases'] if x['arm'] == arm and x['phase'] == 'decode')
    path = R / phase['source_trace']
    assert sha(path) == phase['source_sha256'] == strong['artifact_hashes'][str(path.relative_to(root))]
    kernels = [x for x in intake['kernels'] if x['arm'] == arm and x['phase'] == 'decode']
    generic = next(x['name'] for x in kernels if x['short_name'] == 'mul_mat_vec_q8' and '<1, false,' in x['name'])
    gated = next(x['name'] for x in kernels if x['short_name'] == 'mul_mat_vec_q8' and '<1, true,' in x['name'])
    anchors = {x['name'] for x in kernels if x['short_name'] in ['GdnEpilogueKernel', 'AttentionKernel']}
    router = next(x['name'] for x in kernels if x['short_name'] == 'RouterTopKKernel')
    source_rows = sorted(csv.DictReader(path.open()), key=lambda x: int(x['Start_Timestamp']))
    events, chunks, steps = [], 0, 0
    for row in source_rows:
        if '::EmbedKernel(' in row['Kernel_Name']:
            n = int(row['Grid_Size_X']) // 256
            if n == 2048:
                assert not steps
                chunks += 1
            else:
                assert n == 1
                steps += 1
        if steps:
            events.append(row)
    assert chunks == 4 and steps == 1
    found = derive(events, generic, gated, anchors, router)
    mutations = {}
    for label, predicate in [
        ('missing-projection-anchor', lambda x: x['Kernel_Name'] in anchors),
        ('missing-router', lambda x: x['Kernel_Name'] == router),
        ('missing-PLE-key', lambda x: x['Kernel_Name'] == generic and int(x['Grid_Size_X']) == 10240 * 32)]:
        index = next(i for i, x in enumerate(events) if predicate(x))
        changed = [dict(x) for x in events]
        del changed[index]
        mutations[label] = changed
    changed = [dict(x) for x in events]
    index = next(i for i, x in enumerate(changed) if x['Kernel_Name'] == generic)
    changed[index]['Queue_Id'] = 'deliberately-other-queue'
    mutations['mixed-queue'] = changed
    rejected = []
    for label, changed in mutations.items():
        try:
            derive(changed, generic, gated, anchors, router)
        except AssertionError:
            rejected.append(label)
        else:
            raise AssertionError(('Broken source-order interpretation accepted', arm, label))
    assert sum(x['elapsed_ns'] for x in found) == next(x['elapsed_ns'] for x in base['trace_geometry_groups'] if x['arm'] == arm and x['route'] == 'generic' and x['M'] == 2560)
    roles = []
    for k in [640, 2560, 6144]:
        expected = sum(x['calls'] for x in base['shapes'] if x['arm'] == arm and x['route'] == 'generic' and x['M'] == 2560 and x['K'] == k)
        selected = [x for x in found if x['K'] == k]
        assert len(selected) == expected
        roles.append(dict(K=k, calls=len(selected), elapsed_ns=sum(x['elapsed_ns'] for x in selected)))
    evidence.append(dict(arm=arm, roles=roles, negative_controls_rejected=rejected))
    all_rows.extend(dict(arm=arm, **x) for x in found)
cpp = R / 'build/ssm-group8-model-r698/source/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
text = cpp.read_text()
for fragment in ['return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);',
                 'Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg)',
                 'GatedDense(l.shexp_up, l.shexp_gate',
                 'Dense(l.shexp_down, s_.shexp_up',
                 'Dense(l.ple_key, emb', 'Dense(l.ple_value, emb']:
    assert fragment in text, fragment
out = dict(passed=True, CPU_only=True, GPU_used=False, new_model_requests=0,
    source_run=p['label'], original_source_intake_sha256=sha(H/'intake.json'),
    retained_provider_source=str(cpp.relative_to(R)), retained_provider_source_sha256=sha(cpp),
    interpretation='Source-order inference joined to reached C17 roles and a single trace queue',
    direct_kernel_argument_capture=False, compiled_CPP_object_identity_verified=False,
    new_performance_run=False, hardware_cause_proven=False, new_candidate_implemented=False,
    arms=evidence, all97_M2560_events_per_arm_preserved=True,
    no_change_to_original_geometry_only_ambiguity=True, future_grant=False)
(H/'source-order-inference.json').write_text(json.dumps(out, indent=2)+'\n')
with (H/'source-order-inference.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(all_rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(all_rows)
print(json.dumps(dict(passed=True, CPU_only=True, source_order_interpretation=evidence,
    direct_argument_capture=False, new_GPU_work=False)))
