# SPDX-License-Identifier: MIT
"""Publish every unprofiled sample only after collection and independent closure."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    assert not(H/'analysis.json').exists(),'No implicit result overwrite'
    p=read(H/'window-plan.json');root=H/p['label'];want=sha(H/'window-plan.json')
    verified=read(H/'verification.json');external=read(H/'external-check.json')
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    review=read(root/'independent-review.json');driver=read(H/'actual-window-driver-result.json')
    assert verified['passed']and verified['external_passed']and external['passed']
    assert strong['passed']and release['passed']and review['passed']
    assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
    assert read(H/'external-check-exit.json')['actual_exit_code']==0
    assert sha(root/'plan.json')==want==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']
    for name,pin in strong['artifact_hashes'].items():assert sha(root/name)==pin,name
    assert len(external['scans'])==2 and all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in external['scans'])
    assert external['boot_matches']and external['receipts_match']and external['model_metadata_unchanged']
    assert review['ABBA']and review['all_samples_retained']and review['excluded_samples']==0
    assert review['actual_original_model_frontiers']==768 and review['measured_frontiers']==512 and review['warmup_frontiers']==256
    walk=module('retained_canonical_walk',root/'walk-review.py');gate=module('current_curve_review',root/'review.py')
    samples=[]
    for i,spec in enumerate(p['case_specs']):
        stem=str(i)+'-'+spec['name'];points=walk.walk(root,stem,p,None)
        assert points==review['runs'][i]['points'],'Local saved-walk replay differs'
        for point in points:
            samples.append(dict(case=spec['name'],warmup=spec['warmup'],measured=spec['measured'],candidate=spec['candidate'],
                context=point['context'],PP_tps=point['pp_tps'],AR_tps=point['tg_tps'],
                prefill_ns=point['prefill_ns'],decode_ns=point['decode_ns'],total_ns=point['total_ns'],
                checkpoint_capture_ns=point['checkpoint_capture_ns'],checkpoint_restore_ns=point['checkpoint_restore_ns'],
                snapshot_payload_bytes=point['snapshot_payload_bytes']))
    assert len(samples)==768 and sum(x['measured']for x in samples)==512
    points=gate.rates(review['runs'],p);assert points==review['points']and len(points)==128
    flat=[]
    for point in points:
        flat.append(dict(context=point['context'],control_PP_tps=point['control']['PP'],candidate_PP_tps=point['candidate']['PP'],
            PP_delta_percent=point['PP_delta_percent'],PP_positive_pairs=point['PP_positive_pairs'],
            control_AR_tps=point['control']['AR'],candidate_AR_tps=point['candidate']['AR'],
            AR_delta_percent=point['AR_delta_percent'],AR_positive_pairs=point['AR_positive_pairs'],
            PP_pair_a_delta_percent=point['pairs']['PP'][0]['throughput_delta_percent'],
            PP_pair_b_delta_percent=point['pairs']['PP'][1]['throughput_delta_percent'],
            all_output_IDs_equal=point['all_output_IDs_equal']))
    for name,rows in [('all-samples.csv',samples),('all-contexts.csv',flat)]:
        with(H/name).open('x',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    peaks={}
    for path in root.glob('*.observations.json'):
        for observation in read(path):
            for key,value in observation['sensors'].items():
                if key.startswith(('k10temp/','amdgpu/'))and'temp'in key and key.endswith('_input'):
                    peaks[key]=max(peaks.get(key,-float('inf')),value/1000)
    assert peaks and max(v for k,v in peaks.items()if k.startswith('k10temp/'))<=100
    eligible=points[-1];both=eligible['PP_positive_pairs']==2 and eligible['PP_delta_percent']>0
    result=dict(passed=True,label=p['label'],state='CLOSED_CANONICAL_128_FRONTIER_UNPROFILED_ABBA',
        plan_sha256=want,strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],released_at=release['released_at'],
        artifact_hashes_verified=verified['artifact_hashes_verified'],CPU_walk_replay_identical=True,
        actual_model_processes=6,actual_frontiers=768,warmup_frontiers=256,measured_frontiers=512,
        samples_retained=768,excluded_samples=0,ABBA=True,profiler_used=False,same_binary=True,
        points=flat,qualified_word_selection_contexts=[262144],eligible_256k_PP_positive_both_pairs=both,
        other_context_deltas_are_unchanged_path_guards=True,AR_dispatch_unchanged=True,
        all_measured_output_IDs_equal=review['all_measured_output_IDs_equal'],output_ID_gate=False,
        observed_peak_c=peaks,performance_assessed=True,quality_assessed=False,
        normal_default_changed=False,normal_selected='R757',MTP_optimization_paused=True,
        external_retirement_passed=True,active_commands=[],owned_GPU_work_remaining=False,future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    table=['| Context | Control PP | Word PP | PP delta | PP faster pairs | Control AR | Word AR | AR delta |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for x in flat:
        if x['context']in [2048,4096,6144,8192,32768,65536,131072,262144]:
            table.append(f"| {x['context']} | {x['control_PP_tps']:.3f} | {x['candidate_PP_tps']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['PP_positive_pairs']}/2 | {x['control_AR_tps']:.5f} | {x['candidate_AR_tps']:.5f} | {x['AR_delta_percent']:+.4f}% |")
    verdict=('The eligible256K prefill point improves in both paired comparisons.'if both else'The eligible256K prefill point does not improve in both paired comparisons.')
    report='\n'.join(['<!-- SPDX-License-Identifier: MIT -->','# Indexer word model: canonical unprofiled curve R843','',
        'Six original-Qwen Q2 C1 walks complete: two predeclared process warmups,',
        'then control/candidate/candidate/control. All128 frontiers use exactly',
        '2048 new physical tokens and chunk2048,with128 generated tokens. The',
        'same R840 executable is used in both arms;only the private indexer-word',
        'selector differs. Cache RAM0,live cache off,temporary snapshot/restore',
        'auto,ctxalloc262273,Yarn2,noMTP and the complete fixed environment match.',
        'No profiler is active. Core new-suffix PP and AR times are unchanged;',
        'checkpoint capture/restore stay separately recorded outside those rates.','',
        *table,'',verdict,'',
        'The kernel is qualified and selected only for the final512 queries ending',
        'at256K. Other context cells and AR have unchanged dispatch and are guards,',
        'not evidence for interpolating a gain or claiming an isolated AR effect.',
        'All pair samples and counterexamples are retained. No minimum gain',
        'threshold is imposed;mean changes alone do not replace the pair spread.','',
        'All768 original samples,including256 warmup frontiers,are retained in',
        '[all-samples.csv]('+os.path.relpath(H/'all-samples.csv',D)+').',
        'Every one of the128 context comparisons and both paired PP deltas are in',
        '[all-contexts.csv]('+os.path.relpath(H/'all-contexts.csv',D)+').','',
        'Local saved-vector/job/point replay reproduces the independent remote',
        'verdict. All12 loaded target-image snapshots and original storage checks',
        'pass. Original model bytes and tensor formats are unchanged. This is not',
        'a Terminal Bench quality claim. Full measured output-ID equality:',
        '`'+str(result['all_measured_output_IDs_equal'])+'`(diagnostic,not a quality gate).','',
        'All '+str(result['artifact_hashes_verified'])+' collected hashes and two external retirement scans pass.',
        'Owned PID/start/groups and KFD are empty;model-stat,boot and registry match.',
        'Observed temperature peaks(C):`'+json.dumps(peaks,sort_keys=True)+'`.',
        'Strong SHA256:`'+result['strong_sha256']+'`.',
        'Release SHA256:`'+result['release_sha256']+'` at`'+result['released_at']+'`.',
        'Normal R757 remains selected pending the context-specific admission decision;',
        'MTP optimization remains paused. No build,tuning,install,conversion or',
        'benchmark/harness modification was performed.',''])
    (D/'INDEXER-WORD-MODEL256K-R843.md').write_text(report)
    note='\n## R843 — canonical unprofiled indexer curve completed\n\nSix full walks complete: 256 warmup frontiers and 512 measured ABBA frontiers.\nAll 128 contexts, all 768 samples and both paired PP deltas are retained.\n'+verdict+' AR and other context cells are unchanged-path guards.\nLocal saved-walk replay, all '+str(result['artifact_hashes_verified'])+' collected hashes and two external\nretirement scans pass. Normal R757 remains selected pending the context-specific\nadmission decision; MTP optimization remains paused. Report: '+str((D/'INDEXER-WORD-MODEL256K-R843.md').relative_to(R))+'.\n'
    for path in [D/'LATEST-EXPERIMENT-TESTS.md',R/'docs/PROGRESS.md']:
        with path.open('a')as f:f.write(note)
    with(R/'docs/COORDINATION.md').open('a')as f:
        f.write('\n## R843 FINE — canonical model curve independently retired\n\nAll six model walks, two masked preflights and independent review exit0.\nStrong `'+result['strong_sha256']+'`; release `'+result['release_sha256']+'`\nat `'+result['released_at']+'`. Two external scans find owned PID/start/groups\nabsent and KFD empty; model-stat, boot and registry match. Owner-waived leases\nand ports remain empty; no owned job, waiter, reservation or future grant.\n')

    (H/'final-checks.json').write_text(json.dumps(dict(passed=True,source_sha256=sha(Path(__file__)),
        analysis_sha256=sha(H/'analysis.json'),actual_walk_replay_identical=True,
        complete_review_and_retirement_verified=True,report_sha256=sha(D/'INDEXER-WORD-MODEL256K-R843.md'),future_grant=False),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='points'}))


if __name__=='__main__':main()
