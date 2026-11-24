# SPDX-License-Identifier: MIT
"""Retain all Q2 samples and distribution-specific decisions; never infer PP/TG."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

H=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    verified=read(H/'verification.json');replay=read(H/'local-full-array-replay.json')
    assert verified['passed']and verified['actual_GPU_qualification']and verified['external_passed']
    assert replay['passed']and replay['identical_to_frozen_review']
    plan=read(H/'window-plan.json');root=H/plan['label'];review=read(root/'independent-review.json')
    assert sha(root/'independent-review.json')==replay['independent_review_sha256']
    assert sha(root/'numerical/arrays.bin.gz')==replay['archive_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']
    assert sha(root/'release.json')==verified['release_sha256']
    result=review['case_results']['numerical']
    cells,rounds=[],[]
    for pattern,key in [(7,'balanced_512_experts_20480_rows'),(8,'skewed_512_experts_15476_rows')]:
        cell=result['timing'][str(pattern)];samples=cell['samples'];measured=samples[2:]
        assert len(samples)==8 and len(measured)==6
        a,b=[r['native_ms']for r in measured],[r['candidate_ms']for r in measured]
        assert math.isclose(statistics.mean(a),cell['native_ms'],rel_tol=1e-14)
        assert math.isclose(statistics.mean(b),cell['candidate_ms'],rel_tol=1e-14)
        strata={order:100*(s['candidate_ms']/s['native_ms']-1)for order,s in cell['order_strata'].items()}
        positive=cell['latency_delta_percent']<0 and all(v<0 for v in strata.values())
        negative=all(v>0 for v in strata.values())
        decision=('retain_positive_for_supported_distribution_and_model_qualification'if positive else
                  'retain_native_for_this_measured_distribution'if negative else
                  'mixed_order_observation_no_promotion')
        cells.append(dict(pattern=pattern,distribution=key,native_ms=cell['native_ms'],candidate_ms=cell['candidate_ms'],
            latency_delta_percent=cell['latency_delta_percent'],measured_pairs=6,favorable_pairs=cell['favorable_pairs'],
            median_paired_delta_percent=statistics.median((y/x-1)*100 for x,y in zip(a,b,strict=True)),
            native_min_ms=min(a),native_max_ms=max(a),candidate_min_ms=min(b),candidate_max_ms=max(b),
            native_CV_percent=statistics.pstdev(a)/statistics.mean(a)*100,
            AB_delta_percent=strata['AB'],BA_delta_percent=strata['BA'],both_order_strata_faster=positive,decision=decision))
        rounds+=samples
    peaks={}
    for n in ['case-0-numerical.observations.json','independent-review.observations.json']:
        for obs in read(root/n):
            for k,v in obs['sensors'].items():
                if k.startswith(('amdgpu/','k10temp/'))and 'temp'in k and type(v)is int:peaks[k]=max(peaks.get(k,v),v)
    for name,rows in [('timing-cells.csv',cells),('timing-rounds.csv',rounds)]:
        with (H/name).open('x',newline='')as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    analysis=dict(schema='lie.q2-feature64-operator-result.v1',passed=True,plan_sha256=sha(H/'window-plan.json'),
        full_array_pairs=33,compared_bytes_per_arm=result['compared_bytes_per_arm'],fp64_witnesses=1056,
        graph_replays=3,graph_dependency_edges=1,borrowed_arguments_per_arm=12,
        exact_native_and_candidate_loaded_images=result['images'],local_full_array_replay_identical=True,
        artifact_hashes_verified=verified['artifact_hashes_verified'],all_timing_rows_retained=16,cells=cells,
        selective_positive_followup=[c for c in cells if c['both_order_strata_faster']],
        no_minimum_gain_threshold_applied=True,timing_route='eager_stream_sync_wall_conditioned2',
        timing_scope='One complete Q2 routed consumer over fixed original-format synthetic weights/activation distributions; no model PP/TG or physical bandwidth',
        geometry_and_source_changed=True,original_numeric_expressions_preserved=True,
        arithmetic_changed=False,new_precision_narrowing=False,native_control_exact=True,
        actual_GPU_qualification=True,operator_performance_assessed=True,model_performance_assessed=False,
        normal_artifact_promoted=False,production_dispatch_changed=False,quality_assessed=False,
        thermal_peaks_mc=peaks,strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
        external_retirement_passed=True,future_grant=False,
        input_sha256={n:sha(H/n)for n in ['window-plan.json','verification.json','local-full-array-replay.json']})
    with (H/'analysis.json').open('x')as stream:json.dump(analysis,stream,indent=2);stream.write('\n')
    lines=['<!-- SPDX-License-Identifier: MIT -->','# Q2 feature64 GPU operator R810','',
        'All33full output pairs,1056encodedFP64witnesses,changed-input graphs,exact loaded images and saved CPU replay pass.',
        'Negative latency delta means faster. These are complete synthetic consumer timings,not model PP/TG.','',
        '| Distribution | Native ms | BM64 ms | Latency delta % | Faster pairs / 6 | AB delta % | BA delta % |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in cells:lines.append(f"| {c['distribution']} | {c['native_ms']:.6f} | {c['candidate_ms']:.6f} | {c['latency_delta_percent']:+.6f} | {c['favorable_pairs']} | {c['AB_delta_percent']:+.6f} | {c['BA_delta_percent']:+.6f} |")
    lines+=['','All16samples remain in timing-rounds.csv,including the two warmups per distribution.',
            'Decisions in analysis.json retain supported positives,however small,without a global default change.',
            'A model gate and an actual shared C17 phase/shape/distribution selector remain required before promotion.']
    with (H/'result-summary.md').open('x')as stream:stream.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True,cells=cells,positive_followups=len(analysis['selective_positive_followup']),model_PP_TG_measured=False)))


if __name__=='__main__':main()
