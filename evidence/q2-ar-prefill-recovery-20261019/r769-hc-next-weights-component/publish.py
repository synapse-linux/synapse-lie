# SPDX-License-Identifier: MIT
"""Publish only verified saved GPU evidence; never launch a workload."""
import csv, hashlib, json, statistics
from pathlib import Path

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p = read(H / 'window-plan.json'); root = H / p['label']
v, b, s, release = (read(q) for q in (H / 'verification.json', root / 'independent-review.json',
    root / 'strong-closure.json', root / 'release.json'))
replay, external = read(H / 'remote-full-array-replay.json'), read(H / 'external-check.json')
assert v['passed'] and v['full_array_CPU_replay'] and v['external_passed'] and external['passed']
assert replay['passed'] and replay['identical_to_frozen_review']
assert b['passed'] and b['exact_parent_array_pairs'] == 96 and b['changed_input_graph_replays'] == 3
assert b['timed_complete_array_checks'] == 32 and b['graph_argument_values_checked'] == 32
assert v['artifact_hashes_verified'] == len(s['artifact_hashes']) == 30
assert replay['artifact_hashes_verified'] == s['artifact_hashes']
assert sha(root / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == v['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2
assert all(not q['kfd'] and not q['owned_pids'] and not any(q['groups'].values()) for q in external['scans'])
for name, digest in s['artifact_hashes'].items():
    if name != 'arrays.bin.gz': assert sha(root / name) == digest, name
for name, path in p['local_inputs'].items(): assert sha(R / path) == p['staged_sha256'][name], name
records = [json.loads(line) for line in (root / 'fixture.jsonl').read_text().splitlines()]
timed = [r for r in records if 'timing_round' in r]
assert len(timed) == 16
rows = []
for n in range(8):
    pair = [r for r in timed if r['timing_round'] == n]
    assert [r['next_weights'] for r in pair] == [bool(n % 2), not bool(n % 2)]
    a = next(r['milliseconds'] / r['calls'] for r in pair if not r['next_weights'])
    c = next(r['milliseconds'] / r['calls'] for r in pair if r['next_weights'])
    rows.append(dict(round=n, warmup=n < 2, order='BA' if n % 2 else 'AB',
        native_ms=a, candidate_ms=c, latency_change_percent=(c / a - 1) * 100))
actual = rows[2:]
assert [r['native_ms'] for r in actual] == b['samples_ms']['native']
assert [r['candidate_ms'] for r in actual] == b['samples_ms']['candidate']
assert b['favorable_pairs'] == 0 and b['discarded_samples'] == 0
orders = {}
for order in ('AB', 'BA'):
    a = [r for r in actual if r['order'] == order]
    orders[order] = (sum(r['candidate_ms'] for r in a) / sum(r['native_ms'] for r in a) - 1) * 100
thermal = [q for f in root.glob('*.observations.json') for q in read(f)]
cpu = max(value for q in thermal for key, value in q['sensors'].items() if key.startswith('k10temp/') and key.endswith('_input'))
gpu = max(value for q in thermal for key, value in q['sensors'].items() if key.startswith('amdgpu/temp'))
out = dict(schema='lie.hc-next-weights-result.v1', passed=True, decision='RETAIN_NEGATIVE_PRIVATE_OFF',
    exact_parent_array_pairs=96, fp64_witness_values=sum(q['witness_values'] for q in b['fp64_witnesses']),
    fp64_complete_rows=36, changed_input_graph_replays=3, graph_argument_values_checked=32,
    timed_complete_array_checks=32, all_samples_retained=True, discarded_samples=0,
    timing=b['means_ms'], latency_change_percent=b['latency_change_percent'],
    favorable_pairs=b['favorable_pairs'], measured_pairs=6, order_changes_percent=orders,
    actual_loaded_images_exact=True, original_F32_coefficients_retained=True,
    CPU_peak_mC=cpu, GPU_peak_mC=gpu, verification=v, release=release,
    plan_sha256=sha(H / 'window-plan.json'), source_sha256=p['source_sha256'],
    raw_array_archive=replay['raw_arrays'], actual_model_performance_assessed=False,
    normal_selected='R757', native_control_retained='R718', model_candidate_connected=False,
    default_enabled=False, MTP_optimization_paused=True, future_grant=False,
    unchanged_model_rerun_needed=False)
(H / 'result.json').write_text(json.dumps(out, indent=2) + '\n')
receipt = R / 'docs/development/validation/qwen-hc-next-weights-component-r769-2026-11-06.json'
receipt.write_text(json.dumps(out, indent=2) + '\n')
with (D / 'HC-NEXT-WEIGHTS-COMPONENT-R769-TIMINGS.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
lines = ['<!-- SPDX-License-Identifier: MIT -->', '# R769: original-F32 HC coefficient addressing — actual GPU tests', '',
    'The complete operator passes the numerical gate but is slower in every measured pair.',
    '**Private OFF.** Normal R757 remains selected; R718 is retained. No unchanged model rerun.', '',
    '| Check | Actual result |', '|---|---|',
    '| R765 C17/C++20 host and ASan/UBSan/LSan | Four executed programs per mode; all pass |',
    '| R766 numerical build | One HIP translation unit, 10/10 CTests, exact native function/ABI; independent review passes |',
    '| R767 qualifier build | Failed include order; preserved, no GPU execution |',
    '| R768 corrected qualifier link | Same R766 numerical object/image, masked build-info and independent review pass |',
    '| R769 GPU | 96 complete exact output pairs; 737,856 FP64 witness values over 36 rows; all guards pass |',
    '| Graphs and timing outputs | Three changed-input replays, 32 argument values, 32 timed full-array comparisons pass |',
    '| Loaded code | Both actual HSA images match the audited pair image byte for byte |',
    '| Collection and replay | 30/30 hashes, unchanged full saved-array CPU replay and two external retirement scans pass |', '',
    '## All timings', '',
    'GPU events surround two complete operator continuations. Identical stream-ordered resets precede each arm; transfers, graphs, array checks, FP64 review and HSA capture are outside timing. Two predeclared warmup pairs are retained below; six measured pairs alternate AB/BA. No slow sample is removed.', '',
    '| Round | Warmup | Order | Native ms/call | Candidate ms/call | Latency change |',
    '|---|---|---|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['round']} | {row['warmup']} | {row['order']} | {row['native_ms']:.9f} | {row['candidate_ms']:.9f} | {row['latency_change_percent']:+.6f}% |")
lines += ['', f"Measured mean: **{b['means_ms']['native']:.9f} -> {b['means_ms']['candidate']:.9f} ms/call**, latency **{b['latency_change_percent']:+.6f}%**. Both orders are slower: AB {orders['AB']:+.6f}%, BA {orders['BA']:+.6f}%. Zero faster pairs out of six.", '',
    '## Identity, arithmetic and scope', '',
    'The canonical current `HcMoeHalfIssueFenceKernel` body supplies the control and private `HcMoeNextWeightsBufferKernel`. Only the next-injection coefficient load uses a typed raw b128 resource with a full 64-bit base and bounded 32-bit offset. Original F32 coefficients, source arithmetic, expert order, issue fences, four barriers and both existing output representations remain. No weight mirror or new narrowing is introduced.', '',
    'At hidden2560/streams4/output4 the original coefficient tensor is 163,840 bytes. The source requests 335,544,320 logical coefficient bytes per 2048-row call, over 46 calls/chunk. These are logical requests, not measured DRAM traffic. The current R758 selected-candidate trace attributes 72.819065 ms/chunk to this family; this instrumented attribution is not this synthetic latency or model PP/TG.', '',
    '| Static full-function property | Native | Candidate |', '|---|---:|---:|',
    '| Function bytes | 15468 | 14840 |', '| Instruction packets | 2947 | 2857 |',
    '| Used VGPR / SGPR | 91 / 36 | 93 / 32 |', '| LDS bytes / scratch bytes | 20992 / 0 | 20992 / 0 |',
    '| Low/high carry address-add pairs | 48 | 3 |', '| buffer_load_b128 | 0 | 48 |', '| Block barriers | 4 | 4 |', '',
    'Fewer static address instructions did not yield a latency improvement. These are complete function counts, not measured stalls, occupancy or physical bandwidth. No hardware cause is established.', '',
    'The actual model caller remains `kernels/hip/qwen_flash/hc_moe_model_entry.inc:HcMoeNextEnqueue`; the private candidate is not connected to it. The qualified latest original-model rates are still [R758 full2K..256K](Q8-CU-NORMAL-MODEL256K-R758.md). This synthetic test supplies no new model t/s or Terminal Bench result. MTP stays paused.', '',
    f"Observed CPU/GPU peaks during the bounded window: {cpu/1000:.3f}/{gpu/1000:.3f} C. CPU limit100C. Owner-waived leases/ports remain empty; no waived operation is claimed. Strong/release and external scans precede saved CPU replay; no later live scan is implied.", '',
    f"Plan `{out['plan_sha256']}`. Strong `{v['strong_sha256']}`. Release `{v['release_sha256']}` at `{release['released_at']}`. No owned GPU work remains or future grant.", '',
    '[All timing rows as CSV](HC-NEXT-WEIGHTS-COMPONENT-R769-TIMINGS.csv).',
    'Evidence: `evidence/q2-ar-prefill-recovery-20261019/r769-hc-next-weights-component/`.',
    'The initial unittest wildcard collected zero tests and exited5. Direct invocation of the four affected reader test programs then passed; the failed discovery remains retained. R767 include-order failure also remains failed. No checker or numerical tolerance was relaxed.', '']
(D / 'HC-NEXT-WEIGHTS-COMPONENT-R769.md').write_text('\n'.join(lines))
print(json.dumps(dict(passed=True, decision=out['decision'], latency_change_percent=out['latency_change_percent'], GPU_used=False)))
