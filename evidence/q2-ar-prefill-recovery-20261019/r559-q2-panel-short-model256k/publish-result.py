# SPDX-License-Identifier: MIT
"""Publish the complete short-policy comparison only after replay/retirement."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def aggregate(runs, low=2048, high=262144):
    points = [x for run in runs for x in run['points'] if low <= x['context'] <= high]
    assert points
    return dict(PP=len(points)*2048e9/sum(x['prefill_ns'] for x in points),
                AR=len(points)*128e9/sum(x['decode_ns'] for x in points),
                frontiers=len(points), prefill_ns=sum(x['prefill_ns'] for x in points),
                decode_ns=sum(x['decode_ns'] for x in points), total_ns=sum(x['total_ns'] for x in points))


def comparison(runs, low, high):
    arms = {name: aggregate([x for x in runs if x['candidate'] is candidate], low, high)
            for name, candidate in [('control', False), ('candidate', True)]}
    pairs = []
    for suffix in ['a', 'b']:
        values = [aggregate([next(x for x in runs if x['case'] == name+'-'+suffix)], low, high)
                  for name in ['control', 'candidate']]
        pairs.append(dict(pair=suffix, control=values[0], candidate=values[1],
                          **{key+'_delta_percent': (values[1][key]/values[0][key]-1)*100 for key in ['PP', 'AR']}))
    return dict(context=[low, high], arms=arms, pairs=pairs,
                delta_percent={key: (arms['candidate'][key]/arms['control'][key]-1)*100 for key in ['PP', 'AR']})


p = read(H/'window-plan.json')
r = H/p['label']
v, external, replay = [read(H/name) for name in ['verification.json', 'external-check.json', 'independent-exact-CPU-replay.json']]
review, strong, release = [read(r/name) for name in ['independent-review.json', 'strong-closure.json', 'release.json']]
assert v['passed'] and external['passed'] and replay['passed'] and review['passed'] and strong['passed'] and release['passed']
assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
assert sha(H/'window-plan.json') == sha(r/'plan.json') == strong['plan_sha256'] == release['plan_sha256']
assert sha(r/'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(r/'release.json') == v['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2 and all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in external['scans'])
assert strong['commands'] == [dict(case=name, index=i, actual_exit_code=0) for i, name in enumerate(p['cases'])]
assert strong['independent_review_exit_code'] == 0
for name, digest in strong['artifact_hashes'].items():
    source = R/p['local_inputs'][name] if name in ['qwen-control', 'qwen-candidate'] else r/name
    assert sha(source) == digest, name
for group in ['source_sha256', 'source_dependencies_sha256']:
    for name, digest in p[group].items():
        assert sha(R/name) == digest, name
assert all(read(H/name/'result.json')['exit_code'] == 0 for name in ['collection-thermal', 'replay-thermal'])
assert p['variant_environment_by_arm'] == {'OFF': '0', 'ON': None}
assert p['candidate_uses_automatic_default'] and p['panel_context_scope'] == [2048, 8192]
runs = [x for x in review['runs'] if x['performance_assessed']]
assert [x['case'] for x in runs] == ['control-a', 'candidate-a', 'candidate-b', 'control-b']
regions = {name: comparison(runs, low, high) for name, low, high in [
    ('whole2K..256K', 2048, 262144), ('eligible2K..8K', 2048, 8192), ('native-late10K..256K', 10240, 262144)]}
profiles = review['profiles']
assert [sum(x['panel_calls'] for x in q['chunks']) for q in profiles] == [0, 192]
assert [sum(x['native_calls'] for x in q['chunks']) for q in profiles] == [6144, 5952]
assert [q['one_time_pack_calls'] for q in profiles] == [0, 48]
ledger = review['profile_ledgers'][0]
assert sum(ledger['kernel_delta_ns'].values()) == ledger['interval_deltas_ns']['kernel_ns'] and ledger['closure_residual_ns'] == 0
memory, peaks = [], {}
for i, name in enumerate(p['cases']):
    observations = read(r/('case-'+str(i)+'-'+name+'.observations.json'))
    memory.append(dict(case=name, samples=len(observations), host_available_min_kib=min(x['memory_available_kib'] for x in observations)))
    for row in observations:
        for key, value in row['sensors'].items():
            if isinstance(value, int) and 'temp' in key:
                peaks[key] = max(peaks.get(key, value), value)

base = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report = base/'Q2-PANEL-SHORT-MODEL256K-R559.md'
curve, samples = report.with_suffix('.csv'), base/'Q2-PANEL-SHORT-MODEL256K-R559-SAMPLES.csv'
with curve.open('w') as stream:
    fields = ['context', 'panel_eligible', 'control_PP', 'candidate_PP', 'PP_delta_percent',
              'control_AR', 'candidate_AR', 'AR_delta_percent', 'PP_positive_pairs', 'AR_positive_pairs']
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for point in review['points']:
        writer.writerow(dict(context=point['context'], panel_eligible=point['context'] <= 8192,
            control_PP=point['control']['PP'], candidate_PP=point['candidate']['PP'],
            PP_delta_percent=point['PP_delta_percent'], control_AR=point['control']['AR'],
            candidate_AR=point['candidate']['AR'], AR_delta_percent=point['AR_delta_percent'],
            PP_positive_pairs=point['PP_positive_pairs'], AR_positive_pairs=point['AR_positive_pairs']))
with samples.open('w') as stream:
    timing = ['prefill_ns', 'decode_ns', 'total_ns', 'checkpoint_capture_ns', 'checkpoint_restore_ns', 'snapshot_payload_bytes']
    counters = ['reader_owned_bytes', 'read_calls', 'read_bytes', 'cache_hits']
    writer = csv.DictWriter(stream, fieldnames=['case', 'candidate', 'measured', 'warmup', 'context', 'panel_eligible',
        'PP', 'AR', *timing, *['preparation_'+key for key in counters]], lineterminator='\n')
    writer.writeheader()
    for run in review['runs']:
        for point in run['points']:
            writer.writerow(dict(case=run['case'], candidate=run['candidate'], measured=run['performance_assessed'],
                warmup=run['predeclared_process_warmup'], context=point['context'],
                panel_eligible=bool(run['candidate'] and point['context'] <= 8192), PP=point['pp_tps'], AR=point['tg_tps'],
                **{key: point[key] for key in timing},
                **{'preparation_'+key: point['public_preparation'][key] for key in counters}))
text = '''<!-- SPDX-License-Identifier: MIT -->
# Automatic short-prefill panel policy through256K — R559

All8commands,frozen review,hash verification,exact independent CPUreplay and
external retirement pass. This record reports the comparison;normal product
admission is a separate decision. Same exact R558captured executable/path,
original read-only Qwen Q2 and fixed physical corpus,C1 AR/noMTP,
PP2048/chunk2048/TG128,capacity262273/YaRN2,RAM0/liveOFF/SSD0. Control explicitly
disables panels;candidate uses its compiled automatic default with no selector
override. Two separate full256K/TG1profiles precede two complete process warmups
and four unprofiled full2K..256KABBAwalks. No warm or slow sample is excluded.
Both mirror preparation and complete requested-context memory reservations are
charged. Temporary canonical prefix snapshots remain outside suffixPP/TG but
inside totals;no benchmark measurement definition changes.

## Unprofiled region results

The early and native-late regions were fixed before the run. They do not fit
individual winning cells. AR dispatch stays native and its timing is an
end-to-end guard. Each region uses equal-token throughput,not a mean of rates.

| Region | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR guard change |
|---|---:|---:|---:|---:|---:|---:|
'''
for name, value in regions.items():
    a, b = value['arms']['control'], value['arms']['candidate']
    text += f"| {name} | {a['PP']:.6f} | {b['PP']:.6f} | {value['delta_percent']['PP']:+.6f}% | {a['AR']:.6f} | {b['AR']:.6f} | {value['delta_percent']['AR']:+.6f}% |\n"
text += '\n| Region/pair | PP change | AR guard change |\n|---|---:|---:|\n'
for name, value in regions.items():
    for pair in value['pairs']:
        text += f"| {name}/{pair['pair']} | {pair['PP_delta_percent']:+.6f}% | {pair['AR_delta_percent']:+.6f}% |\n"
text += '\n## Complete128-context curve\n\n| Context | Panel eligible | Control PP | Candidate PP | PP change | Control AR | Candidate AR | Positive PP pairs |\n|---:|---|---:|---:|---:|---:|---:|---:|\n'
for point in review['points']:
    text += f"| {point['context']} | {point['context']<=8192} | {point['control']['PP']:.6f} | {point['candidate']['PP']:.6f} | {point['PP_delta_percent']:+.6f}% | {point['control']['AR']:.6f} | {point['candidate']['AR']:.6f} | {point['PP_positive_pairs']}/2 |\n"
text += '\n## Warmups and all complete-walk samples\n\n| Run | Measured | PP | AR |\n|---|---|---:|---:|\n'
for run in review['runs']:
    value = aggregate([run])
    text += f"| {run['case']} | {run['performance_assessed']} | {value['PP']:.6f} | {value['AR']:.6f} |\n"
text += '\n## Separate actual-launch attribution\n\nControl executes6144native calls and zero packs. Candidate executes48one-time packs,192panel calls at2K..8K and5952native calls at10K..256K. Allother normalized counts/geometries match;ordinarydecode has no pack/panel work. Both selected whole images and all physical inputs/full128-ID walk vectors/profilefirsttokens pass. This is not a task-quality/full-logit/F32-fidelity gate.\n\n'
text += '| Profile region | Control down ms | Candidate down ms | Change |\n|---|---:|---:|---:|\n'
for name, low, high in [('eligible', 2048, 8192), ('native-late', 10240, 262144), ('whole', 2048, 262144)]:
    a, b = [sum(x['target_ns'] for x in q['chunks'] if low <= x['frontier'] <= high)/1e6 for q in profiles]
    text += f'| {name} | {a:.6f} | {b:.6f} | {(b/a-1)*100:+.6f}% |\n'
text += f"\nDiagnostic full kernel delta is{ledger['interval_deltas_ns']['kernel_ns']/1e6:+.6f}ms;target down{ledger['kernel_delta_ns']['Q2 down complete consumer']/1e6:+.6f}ms;other kernels{(ledger['interval_deltas_ns']['kernel_ns']-ledger['kernel_delta_ns']['Q2 down complete consumer'])/1e6:+.6f}ms. Signed union/overlap/gap/span closure residual0. Sequential profiles are attribution,not repeated throughput or a hardware-cause/clock/bandwidth-ceiling verdict.\n\n"
text += '## Charged model preparation and resources\n\nMirror15,854,469,120bytes is retained through the full executor/graph lifetime,including native-late forwards. No early free,repack or original-weight mutation. Complete session/deferred scratch/reserve charges stay enforced.\n\n| Run | Load-to-ready ms | Preparation ms | Mirror bytes |\n|---|---:|---:|---:|\n'
for run in [*profiles, *review['runs']]:
    q = run['policy']; panel = q['panel_preparation']
    text += f"| {run['case']} | {q['load_to_ready_ns']/1e6:.6f} | {panel.get('preparation_ns',0)/1e6:.6f} | {panel.get('mirror_bytes',0)} |\n"
text += '\nFull CSV includes all768warm/measured rows,original checkpoint costs and raw public preparation counters. Counter values are preserved as recorded;they are not silently treated as per-phase bytes or a bandwidth measurement. Memory/temperatures are sampled;exact device highwater and real-device fault/retry remain separate.\n\n'
text += f"## Provenance and closure\n\nPlan `{sha(H/'window-plan.json')}`;binary `{p['candidate_binary_sha256']}`. All37saved GPUimages remain exact,zero shader rebuild. All8case exits/frozenreview/launcher/collection/exactCPUreplay/external checks pass;{v['artifact_hashes_verified']}hashes verified. Strong `{v['strong_sha256']}`;release `{v['release_sha256']}` at `{release['released_at']}`. Two external scans verify owned process/group retirement,KFDempty,boot/modelstat/registry links. Leases=[]under owner-waived-five-fds,no waived-lock/port claim. No own GPUjob/waiter/reservation/futuregrant. R509/R520normal and MTPpause remain until the separate product decision.\n"
report.write_text(text)
result = dict(schema='synapse-lie.q2-panel-short-model256k-result.v1', passed=True,
    state='COMPARISON_COMPLETE_PRODUCT_DECISION_PENDING', regions=regions, points=review['points'],
    profile_ledger=ledger, plan_sha256=sha(H/'window-plan.json'), binary_sha256=p['candidate_binary_sha256'],
    actual_cases=8, measured_frontiers=512, warmup_frontiers=256, diagnostic_frontiers=2,
    actual_candidate_panel_calls=192, actual_candidate_native_calls=5952, actual_control_native_calls=6144,
    mirror_bytes=15854469120, original_physical_inputs_and_full128_ID_vectors_match=True,
    sampled_memory=memory, temperature_peaks_mC=peaks, normal_default_changed=False, quality_assessed=False,
    full_logits_assessed=False, new_precision_narrowing=False, MTP_optimization_paused=True,
    artifact_hashes_verified=v['artifact_hashes_verified'], strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'], release_at=release['released_at'], leases=[], lease_policy=p['lease_policy'],
    future_grant=False, outputs={str(f.relative_to(R)):sha(f) for f in [report, curve, samples]})
path = R/'docs/development/validation/qwen-q2-panel-short-model256k-result-2026-10-29.json'
path.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(dict(passed=True, record=str(path), report=str(report), regions=regions, GPU_used=False)))
