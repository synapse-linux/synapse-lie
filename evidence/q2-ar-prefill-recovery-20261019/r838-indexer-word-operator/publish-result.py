# SPDX-License-Identifier: MIT
"""Publish only the completely collected and independently retired GPU result."""
import csv
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert not(H/'analysis.json').exists(),'No implicit result overwrite'
    plan=read(H/'window-plan.json');root=H/plan['label']
    verified=read(H/'verification.json');external=read(H/'external-check.json')
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    review=read(root/'independent-review.json');driver=read(H/'actual-window-driver-result.json')
    assert verified['passed']and verified['external_passed']and external['passed']
    assert strong['passed']and release['passed']and review['passed']
    assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
    assert read(H/'external-check-exit.json')['actual_exit_code']==0
    assert sha(root/'plan.json')==sha(H/'window-plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']
    for name,pin in strong['artifact_hashes'].items():assert sha(root/name)==pin,name
    assert len(external['scans'])==2 and all(not v['owned_pids']and not v['kfd']and
        not any(v['groups'].values())for v in external['scans'])
    assert external['boot_matches']and external['receipts_match']and external['model_metadata_unchanged']
    q=review['case_results']['numerical']
    assert q['passed']and q['exact_score_mask_bits']and q['encoded_operand_records']==39
    assert q['full_array_comparisons']==78 and q['timed_full_array_comparisons']==672
    assert q['timed_lossless_reference_records']==168 and len(q['references'])==12
    assert len(q['loaded_codeobjects'])==3 and len(q['timing'])==4
    rows=[];positive=[]
    for item in q['timing']:
        assert item['measured_pairs']==12 and item['warmup_pairs']==2 and len(item['all_pairs'])==14
        assert len(item['by_order'])==2
        orders={v['first']:v for v in item['by_order']}
        both=item['latency_delta_percent']<0 and all(v['latency_delta_percent']<0 for v in orders.values())
        if both:positive.append(item['context'])
        rows.append(dict(context=item['context'],control_ms_per_operator=item['control_ms_per_operator'],
            candidate_ms_per_operator=item['candidate_ms_per_operator'],latency_delta_percent=item['latency_delta_percent'],
            favorable_pairs=item['favorable_pairs'],measured_pairs=12,
            AB_latency_delta_percent=orders[0]['latency_delta_percent'],
            BA_latency_delta_percent=orders[1]['latency_delta_percent'],positive_both_orders=both))
    assert [v['context']for v in rows]==[8192,32768,131072,262144]
    with(H/'timing-contexts.csv').open('x',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    samples=[]
    for item in q['timing']:
        for pair in item['all_pairs']:
            samples.append(dict(pair,control_ms_per_operator=pair['control_ms']/12,
                candidate_ms_per_operator=pair['candidate_ms']/12))
    assert len(samples)==56 and sum(not v['warmup']for v in samples)==48
    with(H/'timing-all-samples.csv').open('x',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');writer.writeheader();writer.writerows(samples)
    peaks={}
    for name in ['case-0-numerical.observations.json','independent-review.observations.json']:
        for observation in read(root/name):
            for key,value in observation['sensors'].items():
                if key.startswith(('k10temp/','amdgpu/'))and'temp'in key and key.endswith('_input'):
                    peaks[key]=max(peaks.get(key,-float('inf')),value/1000)
    result=dict(passed=True,label=plan['label'],state='CLOSED_GPU_NUMERICS_GRAPH_IMAGES_COMPLETE_OPERATOR_MEASURED',
        plan_sha256=sha(H/'window-plan.json'),strong_sha256=verified['strong_sha256'],
        release_sha256=verified['release_sha256'],released_at=release['released_at'],
        artifact_hashes_verified=verified['artifact_hashes_verified'],numerical_GPU_qualified=True,
        encoded_operand_records=39,full_array_comparisons=78,timed_full_array_comparisons=672,
        mask_rows_checked=q['mask_rows_checked'],ranked_live_scores=q['ranked_live_scores'],
        F32_FP64_witnesses=q['F32_FP64_witnesses'],FP64_max_abs=q['FP64_max_abs'],
        actual_loaded_codeobjects=q['loaded_codeobjects'],changed_input_graph_replays=3,
        timing=rows,timing_pairs=56,measured_pairs=48,warmup_pairs=8,
        positive_both_orders_contexts=positive,minimum_gain_threshold=None,
        numerical_objects_rebuilt=False,operator_performance_assessed=True,
        GPU_used=True,model_inference=False,model_performance_assessed=False,quality_assessed=False,
        normal_default_changed=False,normal_artifact_promoted=False,normal_selected='R757',MTP_optimization_paused=True,
        observed_peak_c=peaks,external_retirement_passed=True,keeper=None,server=None,
        active_commands=[],owned_GPU_work_remaining=False,future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    table=['| Context | Control ms/operator | Word mark ms/operator | Latency delta | Faster pairs | AB delta | BA delta |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v in rows:table.append(f"| {v['context']} | {v['control_ms_per_operator']:.6f} | {v['candidate_ms_per_operator']:.6f} | {v['latency_delta_percent']:+.4f}% | {v['favorable_pairs']}/12 | {v['AB_latency_delta_percent']:+.4f}% | {v['BA_latency_delta_percent']:+.4f}% |")
    verdict=('Contexts with lower complete-operator latency in both order strata: '+', '.join(map(str,positive))+'. A separately qualified model integration/comparison remains required;no interpolation or default promotion follows from these four points.'
        if positive else 'No tested context has lower complete-operator latency in both order strata. The private candidate is not promoted;retain the full negative/mixed measurements and do not repeat an unchanged model benchmark.')
    report='''<!-- SPDX-License-Identifier: MIT -->
# Actual complete indexer word operator: R838

One saved original-score/two-mark GPU fixture,independent full-array review,
owned strong closure and two external retirement scans pass. Numerical objects
are reused without rebuild. Native R757 remains selected and MTP optimization
is paused. No new original-model PP/AR figure is measured here.

## Complete score-plus-mark timing

Every number includes the same selected four-query F32 scorer plus the native
or word-publication mark. Each GPU event contains12complete operators across
three rotating input banks and graph replay. Each context retains two declared
warmup pairs and12measured alternating AB/BA pairs. All slow samples remain.
The quantities below are operator latency,not model tok/s or isolated mark time.

'''+ '\n'.join(table)+'\n\n'+verdict+'''

## Correctness and execution evidence

The command and frozen independent review exit0. All39complete operand records,
78full score/mask comparisons,672timed complete-array comparisons and three
changed-input graph replays pass. The shared C17 launch owner proves the same
scorer,distinct marks,exact args/geometry and original two-kernel sequence;
actual graph inspection checks all operands and dependencies. All three actual
loaded complete images match the exact linked numerical objects. The stable
full-row top-k/tie/causal/tail oracle and F32-tree/FP64 witnesses are unchanged.

'''+f"Checked mask rows:{q['mask_rows_checked']};ranked live scores:{q['ranked_live_scores']};F32/FP64 witnesses:{q['F32_FP64_witnesses']}. Collected artifacts:{verified['artifact_hashes_verified']};compressed original array bytes:{(root/'numerical/arrays.bin.gz').stat().st_size};derived uncompressed array bytes:{plan['array_archive_uncompressed_bytes']}. Sampled peaksC:{json.dumps(peaks,sort_keys=True)}. CPU limit100C.\n\n"+'''
## Remaining delivery gates

- [x] Candidate static controls and unchanged native numerical imports.
- [x] Actual linked complete client and focused CTests.
- [x] GPU full arrays,stable ranking,causal/tail/tie cases and changed-input graphs.
- [x] Actual loaded images,shared scorer/distinct marks and all four timing frontiers.
- [ ] Supported positive phase/context original-model integration and measurement,if warranted.

'''+f"Plan`{result['plan_sha256']}`;strong`{result['strong_sha256']}`;release`{result['release_sha256']}`at`{result['released_at']}`. No owned job/FD/lease/waiter/reservation or future grant remains. Owner-waived leases=[]/ports=[]remain;no waived check is claimed.\n\nEvidence:`evidence/q2-ar-prefill-recovery-20261019/r838-indexer-word-operator/analysis.json`,`timing-contexts.csv`,`timing-all-samples.csv`and the original collected arrays/receipts. Raw arrays remain local;Git retains compact actual records and all timing samples.\n"
    with(D/'INDEXER-WORD-OPERATOR-R838.md').open('x')as f:f.write(report)
    current_path=H.parent/'CURRENT.json';current=read(current_path)
    current['previous_latest_release_before_R838']=current['latest_release']
    current['indexer_word_operator_r838']=result
    for key in ['latest_release','active_runtime','active_gpu_window','active_window']:
        current[key]=result.copy()
    current['pending_indexer_word_GPU'].update(state='CLOSED_COMPLETE_GPU_OPERATOR_QUALIFICATION',
        numerical_GPU_qualified=True,performance_assessed=True,normal_artifact_promoted=False,
        positive_both_orders_contexts=positive,evidence=str((H/'analysis.json').relative_to(R)))
    current['next_action']=(
        'Retain exact-bit word-publication component positives at '+','.join(map(str,positive))+
        ';integrate a clean shared C17 mark selection only in the supported ordinary-prefill envelope,then qualify the matched original-model curve before default delivery. Preserve mixed/negative depths;no fitted context interpolation,no decode/MTP change,no unchanged R822 retry.'
        if positive else
        'R838 complete arrays/graphs/images pass but no context is lower-latency in both order strata. Keep word-publication private OFF and retain all measurements. Return to selected R757 measured stage attribution for the next concrete specialization;no unchanged model or component retry,MTP optimization paused.')
    current_path.write_text(json.dumps(current,indent=2)+'\n')
    title='## 2026-11-07 — R838 complete indexer GPU operator qualified and measured'
    for name in ['docs/PROGRESS.md','docs/COORDINATION.md']:
        f=R/name;assert title not in f.read_text()
        with f.open('a')as stream:stream.write('\n'+title+'\n\n'+verdict+' Complete GPU39operand/78full/672timed array checks,three changed-input graph replays and three loaded images pass. All'+str(verified['artifact_hashes_verified'])+'hashes and two external retirement scans verify. Strong`'+result['strong_sha256']+'`;release`'+result['release_sha256']+'`at`'+result['released_at']+'`. No normal model change,new model PP/AR,owned job or future grant;owner-waived leases/ports,R757 selected,MTP paused. Report:`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-WORD-OPERATOR-R838.md`.\n')
    print(json.dumps(dict(passed=True,timing=rows,positive_both_orders_contexts=positive,
        normal_selected='R757',model_performance_assessed=False)))


if __name__=='__main__':main()
