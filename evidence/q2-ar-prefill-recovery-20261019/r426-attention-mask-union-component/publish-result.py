# SPDX-License-Identifier: MIT
"""Publish the actual integer-counter qualification; no model/timing inference."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p = load(H/'window-plan.json')
    want = (H/'window-plan.sha256').read_text().strip()
    assert sha(H/'window-plan.json') == want
    v, replay = load(H/'verification.json'), load(H/'independent-exact-CPU-replay.json')
    assert v['passed'] and v['external_passed'] and replay['saved_review_exactly_reproduced']
    assert not replay['frozen_reviewer_changed'] and replay['artifact_hashes_verified'] == 23
    assert load(H/'actual-window-driver-result.json')['actual_child_exit_code'] == 0
    assert load(H/(p['label']+'-launch.json'))['actual_exit_code'] == 0
    external = load(H/'external-check.json')
    assert external['passed'] and len(external['scans']) == 2
    assert all(not s['kfd'] and not s['owned_pids'] and not any(s['groups'].values()) for s in external['scans'])
    root = H/p['label']
    strong, release = load(root/'strong-closure.json'), load(root/'release.json')
    assert strong['passed'] and release['passed'] and strong['independent_review_exit_code'] == 0
    assert strong['commands'] == [dict(case='fixture',index=0,actual_exit_code=0)]
    assert sha(root/'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root/'release.json') == v['release_sha256']
    assert release['plan_sha256'] == strong['plan_sha256'] == want and not release['future_grant']
    assert release['lease_policy'] == 'owner-waived-five-fds'
    for name,digest in strong['artifact_hashes'].items():
        assert sha(root/name) == digest,name
    for pins in [p['analysis_source_sha256'],p['source_sha256']]:
        for name,digest in pins.items():
            assert sha(R/name) == digest,name
    review = load(root/'independent-review.json')
    assert review['passed'] and review['actual_GPU_launch_proven'] and review['cleanup_verified']
    assert review['complete_array_records'] == 35 and review['complete_counts_checked'] == 7798
    assert not review['model_overlap_assessed'] and not review['performance_assessed']
    assert review['loaded_image_sha256'] == p['loaded_images']['parent']['sha256']
    rows = []
    for spec,record in zip(p['numeric_cases'],review['records'],strict=True):
        assert spec['index'] == record['index']
        rows.append(dict(record,context=spec['start_pos']+spec['rows'],start_pos=spec['start_pos'],
                         mask_words=spec['mask_words'],pattern=spec['pattern'],seed=spec['seed'],
                         changed_input_graph_replay=spec['index']>=32))
    table = D/'ATTENTION-MASK-UNION-R426-CASES.csv'
    with table.open('x',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    observations=[row for file in root.glob('*.observations.json')for row in load(file)]
    cpu=[v/1000 for row in observations for k,v in row['sensors'].items()if k.startswith('k10temp/temp')and k.endswith('_input')]
    gpu=[v/1000 for row in observations for k,v in row['sensors'].items()if k.startswith('amdgpu/temp')and k.endswith('_input')]
    assert cpu and gpu and max(cpu)<=100
    report=D/'ATTENTION-MASK-UNION-R426.md'
    lines=['<!-- SPDX-License-Identifier: MIT -->','# Integer attention-mask counter: actual GPU qualification — R426','',
        'The saved R423 counter/R424 fixture passes its first actual gfx1151 GPU',
        'qualification. All35 complete archive records and7,798 counters agree',
        'with the independent whole-row-bitset oracle and separate bit-at-a-time',
        'fixture witness. Full before/after masks, output guards and all35 complete',
        'output arrays remain available; no prefix-only or aggregate-only check.', '',
        'The35 cases include rows1/2/3/4/5/7/8/9/17/33 at8K/32K/256K, full2048',
        'rows at8K/256K, and three changed-input9-row/32K graph replays. Empty,',
        'full, deterministic random and correlated masks exercise visible-prefix',
        'clipping, partial groups and causal tail union. These are synthetic masks,',
        'not measurements of an original model or a smaller attention kernel.', '',
        'The actual graph contains one pinned kernel node, no dependencies,',
        'grid3x1x1/block32x1x1/zero dynamic LDS and all three correct arguments.',
        'The by-value plan and disjoint loans verify. HSA-loaded counter image',
        'bytes match the complete44,088-byte compiled image exactly:',
        '`'+review['loaded_image_sha256']+'`.', '',
        'The masked identity, fixture, frozen independent reviewer, SSH/keeper',
        'and foreground driver all exit0. All23 artifact hashes and the unchanged',
        'complete local CPU replay pass. Two external scans find owned identities/',
        'groups absent and KFD empty; original boot/model metadata and exact',
        'release registry match. No ports or HTTP service were assigned or tested.', '',
        f"Plan `{want}`.",
        f"Strong `{v['strong_sha256']}`; release `{v['release_sha256']}`.",
        f"Raw complete archive: {(root/'arrays.bin').stat().st_size} bytes, SHA256 `{sha(root/'arrays.bin')}`.",
        f"CPU/GPU observed peaks {max(cpu):.3f}/{max(gpu):.3f} C.",
        'Leases=[]/owner-waived-five-fds; no waived-lock operation or future grant.', '',
        '## Next original-model evidence', '',
        'R420 remains the selected normal inference build. No model was loaded',
        'by this fixture and no PP/TG, task quality or real mask-overlap result is',
        'claimed. The next step is an explicit opt-in observer at the actual',
        'attention-mask boundary, with unchanged numerical modules, bounded',
        'snapshot lifetimes and whole-mask/count replay. Instrumented diagnostic',
        'timings must not become throughput samples. Smaller query groups remain',
        'an unimplemented hypothesis until that overlap and numerical work pass.', '',
        'No numerical-default change, added quantization, remote build/install,',
        'model hash/copy/mutation, tuning, foreign cleanup, deployment or MTP resumption.',
        'The broader2300PP/37AR targets remain open.', '',
        '[All35 case records](ATTENTION-MASK-UNION-R426-CASES.csv).',
        '[Source and closure receipt](../../../../../development/validation/qwen-attention-mask-union-qualification-2026-10-26.json).']
    with report.open('x')as stream:stream.write('\n'.join(lines)+'\n')
    out=dict(schema='synapse-lie.attention-mask-union-qualification-result.v1',passed=True,
        label=p['label'],plan_sha256=want,actual_GPU_launch_proven=True,complete_array_records=35,
        complete_counts_checked=7798,whole_masks_immutable=True,guards=True,
        changed_input_graph_replays=3,graph=review['graph'],loaded_image_sha256=review['loaded_image_sha256'],
        loaded_storage_bytes=review['loaded_storage_bytes'],frozen_CPU_review_exactly_replayed=True,
        artifact_hashes_verified=23,external_scans=2,external_passed=True,
        actual_fixture_and_review_exit_code=0,actual_driver_exit_code=0,
        strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],release_at=release['released_at'],
        admission=load(root/'admission.json'),source_sha256=p['source_sha256'],runtime_source_sha256=p['analysis_source_sha256'],
        raw_arrays=dict(bytes=(root/'arrays.bin').stat().st_size,sha256=sha(root/'arrays.bin')),
        observed_CPU_peak_C=max(cpu),observed_GPU_peak_C=max(gpu),
        model_inference=False,model_hook_implemented=False,model_overlap_assessed=False,
        performance_assessed=False,quality_assessed=False,normal_default_changed=False,
        selected_reference='build/q2-indexer-query-reuse4-model-r420',MTP_optimization_paused=True,
        leases=[],lease_policy='owner-waived-five-fds',future_grant=False,broader_targets_open=True,
        evidence=str(H.relative_to(R)),report=str(report.relative_to(R)),
        published_sha256={str(f.relative_to(R)):sha(f)for f in [report,table]},
        verification_sha256=sha(H/'verification.json'),replay_sha256=sha(H/'independent-exact-CPU-replay.json'),
        publication_source_sha256=sha(Path(__file__)))
    target=R/'docs/development/validation/qwen-attention-mask-union-qualification-2026-10-26.json'
    with target.open('x')as stream:stream.write(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    main()
