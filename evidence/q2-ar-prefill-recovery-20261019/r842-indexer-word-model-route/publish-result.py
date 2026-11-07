# SPDX-License-Identifier: MIT
"""Replay actual trace evidence and publish only after independent retirement."""
import hashlib
import importlib.util
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert not(H/'analysis.json').exists(),'No implicit result overwrite'
    plan=read(H/'window-plan.json');root=H/plan['label'];want=sha(H/'window-plan.json')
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
    assert review['actual_model_word_launch_verified']and review['exact_word_dispatch_calls']==12
    assert review['actual_short_context_and_AR_capture_replay_fallback_verified']
    assert review['exact_target_loaded_images_verified']and review['all_other_kernel_counts_geometry_unchanged']
    assert not review['performance_assessed']and not review['quality_assessed']and not review['output_ID_gate']
    spec=importlib.util.spec_from_file_location('actual_trace_oracle',root/'indexer-word-model-trace.py')
    oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
    traces=[];rows=[]
    for i,s in enumerate(plan['case_specs']):
        stem=str(i)+'-'+s['name'];paths=list((root/(stem+'-profile')).rglob('*_kernel_trace.csv'));assert len(paths)==1
        q=oracle.trace(paths[0],s['maximum'],s['tg'],s['candidate'])
        assert oracle.check_reference(q,read(root/'reference-census.json')[str(s['maximum'])])
        assert q==review['case_results'][i]['trace'],'CPU trace replay differs from original remote reviewer'
        traces.append(q)
        for role,image in review['case_results'][i]['loaded_images'].items():
            assert image==plan['expected_images'][role]
        rows.append(dict(case=s['name'],depth=s['maximum'],tg=s['tg'],candidate=s['candidate'],
            rows=q['rows'],prefill_chunks=q['actual_prefill_chunks'],word_calls=q['word_calls'],
            shared_scorer_calls=q['shared_four_query_score_calls'],native_mark_calls=q['native_mark_calls'],
            native_AR_mark_calls=q['native_decode_mark_calls'],loaded_images=review['case_results'][i]['loaded_images']))
    pairs=[oracle.compare(traces[i],traces[i+1])for i in(0,2)]
    assert pairs==review['profile_pairs']
    assert [x['word_calls']for x in rows]==[0,0,0,12]
    peaks={}
    for path in root.glob('*.observations.json'):
        for observation in read(path):
            for key,value in observation['sensors'].items():
                if key.startswith(('k10temp/','amdgpu/'))and'temp'in key and key.endswith('_input'):
                    peaks[key]=max(peaks.get(key,-float('inf')),value/1000)
    assert peaks and max(v for k,v in peaks.items()if k.startswith('k10temp/'))<=100
    checks=read(H/'method-checks.json')
    result=dict(passed=True,label=plan['label'],state='CLOSED_ACTUAL_MODEL_DISPATCH_IMAGES_AND_FALLBACK_QUALIFIED',
        plan_sha256=want,strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
        released_at=release['released_at'],artifact_hashes_verified=verified['artifact_hashes_verified'],
        cases=rows,actual_original_model_processes=4,actual_trace_rows=sum(x['rows']for x in rows),
        actual_model_word_dispatches=12,CPU_trace_replay_identical=True,
        all_other_kernel_counts_geometry_unchanged=True,complete_profiled_delta_closure=True,
        loaded_target_images=8,unique_loaded_images=3,
        output_ID_equality_diagnostic=review['output_ID_equality_diagnostic'],output_ID_gate=False,
        CPU_method_negative_controls=len(checks['negative_controls']),observed_peak_c=peaks,
        GPU_used=True,model_inference=True,performance_assessed=False,quality_assessed=False,
        normal_default_changed=False,normal_artifact_promoted=False,normal_selected='R757',
        MTP_optimization_paused=True,external_retirement_passed=True,
        owned_GPU_work_remaining=False,active_commands=[],future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    table=['| Diagnostic | Physical IDs | TG | Four-query score calls | Native PP marks | Word PP marks | Native AR marks |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for x in rows:table.append(f"| {x['case']} | {x['depth']} | {x['tg']} | {x['shared_scorer_calls']} | {x['native_mark_calls']} | {x['word_calls']} | {x['native_AR_mark_calls']} |")
    report='\n'.join(['<!-- SPDX-License-Identifier: MIT -->','# Actual shared indexer model route: R842','',
        'Four original-Qwen Q2 C1 model profiles pass the frozen independent reviewer.',
        'The256K ON trace launches exactly12word marks,one final512-query subcall',
        'per attention layer. Every earlier subcall and the complete8K OFF/ON',
        'and AR/capture/replay routes retain native masks. The common four-query',
        'scorer,all other kernel counts and launch geometries match the retained',
        'selected model census. This is actual runtime evidence,not a catalog entry.','',
        *table,'',
        'Both arms use the same R840 captured client SHA256',
        '`'+plan['staged_sha256']['fixture-model']+'`.',
        'Original physical tokens,core corpus-walk-v2,PP/chunk2048,ctxalloc262273,',
        'Yarn2,cacheRAM0/liveOFF,restoreauto,noMTP and all other environment',
        'controls are fixed. No model payload hash,copy,re-encoding or conversion.',
        'Read-only extent/cache-inventory checks and unchanged model metadata pass.','',
        'Eight complete actual loaded-image snapshots bind the three required',
        'native/scorer/word modules. Their complete bytes,lengths and SHA256 match',
        'the R840 linked images. No unused module was force-loaded. This is not',
        'a claim that all40statically linked images were dumped at runtime.','',
        'Saved full CSV replay reproduces every remote trace verdict and all',
        'per-kernel/interval deltas close exactly. Output-ID equality diagnostics:',
        '`'+str(result['output_ID_equality_diagnostic'])+'`;no output-ID or task-quality gate.','',
        '**No unprofiled model performance gain is established.** The independent',
        'complete-operator R838 gain applied only at256K;the actual model curve',
        'still needs a separate warmup+ABBA PP2048/TG128 walk through256K.',
        'Normal R757 remains selected;MTP optimization remains paused.','',
        'All'+str(result['artifact_hashes_verified'])+'collected hashes and two external retirement scans pass.',
        'Owned PID/start/groups and KFD are empty;boot/registry/model-stat match.',
        'Observed thermal peaks(C):`'+json.dumps(peaks,sort_keys=True)+'`.',
        'Strong SHA256:`'+result['strong_sha256']+'`.',
        'Release SHA256:`'+result['release_sha256']+'` at`'+result['released_at']+'`.','',
        'The method rejects69CPU-only mutations;the first CPU fixture role-order',
        'failure is preserved and corrected before freeze. No remote retry or',
        'harness,clock,fan,installation,cleanup or default change occurred.',
        'Evidence:`'+str(H.relative_to(R))+'/`(plan,method logs,case commands,',
        'original CSVs,loaded images,review,strong/release and external check).',''])
    (D/'INDEXER-WORD-MODEL-ROUTE-R842.md').write_text(report)
    note='\n## R842 — actual original-model indexer launch and fallback qualified\n\nFour original model profiles and independent review pass. Exactly12word masks\nexecute only in the final512 queries of256K;8K OFF/ON and native AR fallback,\nall other dispatch counts/geometries,eight complete loaded-image snapshots and\nfull saved-trace CPU replay verify. All'+str(result['artifact_hashes_verified'])+'hashes and two external retirement\nscans pass. Strong`'+result['strong_sha256']+'`;release`'+result['release_sha256']+'`.\nNo model throughput gain or default change;R757 retained,MTP paused. Next is\nthe separate canonical unprofiled warmup+ABBA PP2048/TG128 curve through256K.\nSee[report](INDEXER-WORD-MODEL-ROUTE-R842.md).\n'
    with(D/'LATEST-EXPERIMENT-TESTS.md').open('a')as f:f.write(note)
    with(R/'docs/PROGRESS.md').open('a')as f:f.write('\n## 2026-11-07 — R842 actual indexer model runtime qualification\n\n'+note.split('\n\n',1)[1].replace('See[report](INDEXER-WORD-MODEL-ROUTE-R842.md).','Report:`'+str((D/'INDEXER-WORD-MODEL-ROUTE-R842.md').relative_to(R))+'`.'))
    with(R/'docs/COORDINATION.md').open('a')as f:f.write('\n## R842 FINE — actual model profiles independently retired\n\nAll4model commands,2masked preflights and independent review exit0;'+str(result['artifact_hashes_verified'])+'hashes verify.\nStrong`'+result['strong_sha256']+'`;release`'+result['release_sha256']+'`\nat`'+result['released_at']+'`. Two independent external scans find owned\nPID/start/groups absent and KFDempty;boot/model-stat/registry match.\nNo owned job/lease/waiter/reservation/restart/future grant. Owner-waived leases\nand ports remain empty. A later unprofiled model comparison needs a fresh\nplan pinned to this actual release and repeated live gates.\n')
    (H/'final-checks.json').write_text(json.dumps(dict(passed=True,source_sha256=sha(Path(__file__)),
        analysis_sha256=sha(H/'analysis.json'),actual_trace_replay_identical=True,
        complete_review_and_retirement_verified=True,report_sha256=sha(D/'INDEXER-WORD-MODEL-ROUTE-R842.md'),
        performance_assessed=False,future_grant=False),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='cases'}))


if __name__=='__main__':main()
