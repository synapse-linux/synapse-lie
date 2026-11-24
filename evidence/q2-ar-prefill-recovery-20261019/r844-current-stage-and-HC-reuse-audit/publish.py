# SPDX-License-Identifier: MIT
"""Independently check tables,price exact tile coverage and reconcile live pointers."""
from collections import Counter
import csv
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parents[2];E=H.parent
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert not(H/'publication-verification.json').exists(),'No implicit overwrite'
    data=read(H/'analysis.json');assert data['passed']and data['CPU_only']and not data['GPU_started']
    assert read(H/'analysis-final-thermal/result.json')['exit_code']==0
    assert sha(H/'analyze.py')==data['source_sha256']
    for name,pin in data['input_sha256'].items():assert sha(ROOT/name)==pin,name
    families=list(csv.DictReader((H/'families.csv').open()));kernels=list(csv.DictReader((H/'kernels.csv').open()))
    interval_rows=list(csv.DictReader((H/'intervals.csv').open()));assert len(interval_rows)==128
    fsum=Counter();ksum=Counter();counts=Counter()
    for row in families:
        assert row['family']!='Other';fsum[int(row['context'])]+=int(row['kernel_ns'])
    for row in kernels:
        ksum[int(row['context'])]+=int(row['kernel_ns']);counts[int(row['context'])]+=int(row['calls'])
    for point,row in zip(data['points'],interval_rows,strict=True):
        n=point['context'];assert n==int(row['context'])
        assert fsum[n]==ksum[n]==sum(point['kernel_ns'].values())==int(row['kernel_ns'])
        assert int(row['kernel_ns'])-int(row['overlap_ns'])+int(row['gap_ns'])==int(row['span_ns'])
    assert set(fsum)==set(ksum)==set(range(2048,262145,2048))
    assert sum(counts.values())==data['actual_prefill_calls']==213756
    # Independently enumerate paired-panel ownership and byte requests.
    native={(f,t)for f in range(5)for t in range(64)};paired=[]
    weights=inputs=0
    for group in range(3):
        for token_tile in range(64):
            inputs+=32*10240*2
            for panel in range(2):
                row_tile=2*group+panel
                if row_tile>=5:continue
                paired.append((row_tile,token_tile));weights+=64*10240*2
    assert len(paired)==len(set(paired))==320 and set(paired)==native
    price=data['logical_HC_down_price'];assert weights==price['paired_weight_request_bytes']==419430400
    assert inputs==price['paired_input_request_bytes']==125829120
    assert 5*64*32*10240*2-inputs==price['logical_read_bytes_saved']==83886080
    assert price['unique_weight_bytes']+price['unique_input_bytes']+price['unique_output_bytes']==52428800
    assert len(data['negative_controls'])==13
    assert [v['resources']['.vgpr_count']for v in data['static_reached_operators']]==[138,211,256]
    assert all(v['full_function']['full_function_byte_coverage']and not v['physical_occupancy_or_bandwidth_measured']for v in data['static_reached_operators'])
    table=['| Context | Routed/preparation ms | Dense Q8/F16 ms | HC ms | Attention/indexer ms | All kernels ms |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for n in [2048,8192,32768,65536,131072,262144]:
        q=data['points'][n//2048-1];v=q['family_ns']
        table.append(f"| {n} | {v['routed experts and preparation']/1e6:.3f} | {v['dense Q8/F16 matrix projection']/1e6:.3f} | {v['HC projection and mixing']/1e6:.3f} | {v['attention and indexer']/1e6:.3f} | {q['intervals']['kernel_ns']/1e6:.3f} |")
    resources=['| Reached operator | Used VGPR | LDS bytes | Scratch bytes | Kernarg bytes | Threads | Static instruction packets |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v in data['static_reached_operators']:
        x=v['resources'];resources.append(f"| {v['role']} | {x['.vgpr_count']} | {x['.group_segment_fixed_size']} | {x['.private_segment_fixed_size']} | {x['.kernarg_segment_size']} | {x['.max_flat_workgroup_size']} | {v['full_function']['instruction_packets']} |")
    report='\n'.join(['<!-- SPDX-License-Identifier: MIT -->','# Current fixed-stage costs and HC input reuse: R844','',
        'This is CPU-only analysis of the closed R842 control profiles. It does not',
        'alter,interrupt or interpret the still-running R843 unprofiled comparison.',
        'All128 actual prefill chunks,213756 calls and57 reached names reconcile;',
        'no names or duration remain unclassified. Kernel/union/gap/overlap/span',
        'checks close exactly. These are profiled kernel milliseconds per2048',
        'physical tokens,not model PP rates or production bandwidth limits.','',*table,'',
        'The fixed base cost remains large at2K. Context-dependent attention and',
        'indexer growth is a different problem. All13 families,all kernels and',
        'all128 context cells are retained in the local CSVs;the smaller explicit',
        'GDN/PLE,small dense,normalization,cast,router and runtime rows are not',
        'hidden in Other. The separate8K/TG4 profile also prices every AR family',
        'per four actual forwards;it is not an unprofiled decode t/s result.','',*resources,'',
        'Each row binds the exact module SHA256,selected metadata block,actual',
        'trace name and complete ELF function bytes. Disassembly includes all',
        'return blocks and excludes trailing padding. Thirteen negative controls',
        'reject wrong targets,symbols,resources,instruction bytes and unknown',
        'families. This is a focused three-operator static audit,not a complete',
        'model specialization-depth,physical occupancy or DRAM measurement.',
        'The HC-up/mix function already uses256VGPR;more prefetch is not assumed',
        'free. Register counts alone do not establish latency or occupancy.','',
        'SSM-input uses original Q8_0 codes/scales,existing F16 operand rounding',
        'and F32 accumulation/convolution. Its72 original matrices contain',
        '1,604,321,280 logical stored bytes. The3,019,898,880-byte expanded-F16',
        'idea is already the R57 negative;it is not a new proposal or a reason',
        'to narrow original F32 values. HC-down weights/inputs are originally',
        'F16,with the existing ordered F32 chains,scale0.25,SiLU and both outputs.','',
        '## Distinct proposal: retain the B tile across two feature panels','',
        'Native HC-down is M320/K10240/T2048,BM64/BN32/BK256,grid5x64,256threads.',
        'There are96 such calls per prefill chunk. Original unique W,X and both',
        'output spans are6,553,600 +41,943,040 +3,932,160 =52,428,800bytes per',
        'call. The older52,428,800-byte budget already included outputs;this',
        'audit does not mislabel that difference as a model or kernel bug.','',
        'A paired-feature-panel hypothesis keeps BM64/BN32/BK256 and uses',
        'three groups with2/2/1 valid panels. Each group retains the same B',
        'tile while processing two original64-feature panels. Exact enumeration',
        'covers every original5x64 output tile once,with no phantom sixth panel.',
        'Logical A requests stay419,430,400bytes;logical B requests would fall',
        'from209,715,200 to125,829,120bytes. This saves83,886,080 source-request',
        'bytes,13.3333% of logical reads,with no new weight mirror. These are',
        'source requests,not observed DRAM traffic or a predicted speedup.','',
        'This differs from the failed R497160x64/BK128 geometry. It retains the',
        'native stage and per-panel shape,and changes B residency across panels.',
        'Extra accumulators,barriers,longer CTAs and reduced grid parallelism',
        'are unresolved costs. No HIP candidate has been compiled,selected,',
        'launched or admitted by this record. The next implementation must prove',
        'resource/ABI bounds,original arithmetic,full encoded arrays/FP64 witnesses,',
        'tail/guard/changed-graph behavior and complete-operator timing before',
        'a model comparison. R57/R106/R616/R497/R769 unchanged retries remain',
        'excluded,without treating their mechanisms as permanent vetoes.','',
        'R843 continues under its original keeper. Normal R757 remains selected;',
        'MTP optimization is paused. No new GPU scope,build,model payload hash,',
        'format change,hardware tuning,quality claim or future grant. The initial',
        'CPU path-variable publication failure is retained separately;the corrected',
        'analysis and independent table/tile checks pass.','',
        'Evidence:`'+str(H.relative_to(ROOT))+'/` contains bound inputs,tables,',
        'static counts,private raw disassembly,all13negatives and exact byte price.',''])
    (D/'CURRENT-FIXED-STAGES-AND-HC-REUSE-R844.md').write_text(report)
    # Reconcile only live/current aliases,with complete prior values retained.
    scope=E/'r843-indexer-word-model256k';plan=read(scope/'window-plan.json')
    statuses=sorted(scope.glob('status-*.json'));assert statuses
    status=read(statuses[-1]);live=json.loads(status['stdout'])
    assert status['actual_exit_code']==0 and live['keeper_live']and not live['released']
    assert status['plan_sha256']==sha(scope/'window-plan.json')
    for name,pin in plan['staged_sha256'].items():assert sha(ROOT/plan['local_inputs'][name])==pin
    checks=read(scope/'completion-checks.json')
    for name,pin in checks['source_sha256'].items():assert sha(scope/name)==pin
    path=E/'CURRENT.json';before=read(path);before_sha=sha(path)
    fields=['latest_release','latest_actual_release','active_runtime','runtime','active_window','active_gpu_window','latest_remote_window','latest_window',
        'owned_gpu_work_remaining','owned_GPU_work_remaining','active_CPU_completion_worker','latest_completed_block','current_work','next_action',
        'latest_actual_model_result','latest_completed_model_comparison','latest_model_qualification','latest_current_phase_attribution','latest_local_qualifier_preparation','current_state_semantics','current_goal_turn_classification','updated_at']
    snapshot={k:before.get(k)for k in fields};(H/'before-authoritative-fields.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    closed=read(E/'r842-indexer-word-model-route/analysis.json')
    closed={k:closed[k]for k in ['passed','label','state','plan_sha256','strong_sha256','release_sha256','released_at','artifact_hashes_verified','external_retirement_passed','normal_default_changed','performance_assessed','future_grant']}
    active=dict(label=plan['label'],state='ADMITTED_CANONICAL_UNPROFILED_ABBA_RUNNING',plan_sha256=sha(scope/'window-plan.json'),
        observed_at=live['at'],observation_sha256=sha(statuses[-1]),admission=live['admission'],
        keeper_live=True,KFD=live['KFD'],case_exits=live['case_exits'],released=False,
        owned_GPU_work_remaining=True,performance_assessed=False,normal_default_changed=False,future_grant=False)
    current=dict(before)
    for key in ['latest_release','latest_actual_release']:current[key]=closed
    for key in ['active_runtime','runtime','active_window','active_gpu_window','latest_remote_window','latest_window']:current[key]=active
    current['owned_gpu_work_remaining']=current['owned_GPU_work_remaining']=True
    current['active_CPU_completion_worker']=dict(exec_session_id=22000,local_launcher_pid=3513561,local_launcher_start_ticks=23805808,
        source='r843-indexer-word-model256k/complete-window.py',controller_contract_sha256=sha(scope/'controller-contract.json'),
        state='Supervising same admitted R843;collection/replay follow successful workload;no retry')
    pointer=dict(record=str((H/'analysis.json').relative_to(ROOT)),sha256=sha(H/'analysis.json'),passed=True,CPU_only=True,
        current_profile='R842 control',actual_chunks=128,unknown_names=0,static_reached_operators=3,physical_bandwidth_measured=False)
    current['latest_completed_block']=current['latest_current_phase_attribution']=pointer
    last=E/'r822-q8-compatible-model256k/result.json'
    assert read(last)['passed']and read(last)['decision']=='NEGATIVE_AR_BOTH_ORDERS_RETAIN_COMPONENT_POSITIVES'
    comparison=dict(record=str(last.relative_to(ROOT)),sha256=sha(last),experiment='R822',state='Completed unprofiled full256K comparison;negative AR both orders,not promoted',performance_assessed=True,normal_default_changed=False)
    current['latest_actual_model_result']=current['latest_completed_model_comparison']=comparison
    current['latest_model_qualification']=dict(record='evidence/q2-ar-prefill-recovery-20261019/r842-indexer-word-model-route/analysis.json',
        actual_model_word_dispatches=12,loaded_images_and_fallback_verified=True,model_performance_assessed=False)
    current['latest_local_qualifier_preparation']=dict(record='evidence/q2-ar-prefill-recovery-20261019/r843-indexer-word-model256k/method-checks.json',
        CPU_negative_controls=85,actual_model_benchmark_admitted=True,actual_model_benchmark_complete=False)
    current['current_work']='Original R843 same-binary canonical128-frontier warmups/ABBA;not an already completed benchmark'
    current['next_action']='Observe same R843 until actual termination and automatic collection;then classify eligible256K outcome. R844 distinct paired-feature HC-down remains unimplemented/unadmitted.'
    semantics=dict(current.get('current_state_semantics')or{})
    semantics.update(active_operation='R843 running under exact live keeper;this is an observation-stamped state,not admission authority',
        canonical_rates='R757 selected;R822 negative retained. R842 profiles qualify actual route,not throughput. R843 comparison pending.',
        latest_original_Mini='R792 completed19/19 on2026-11-06:11PASS,5reward0,3exceptions;strong/release and external retirement verified in retained final-reconciliation.json',
        pending='R843 final rates/independent review/retirement;distinct R844 HC paired-panel implementation and numerical/operator gates remain open')
    current['current_state_semantics']=semantics
    current['current_goal_turn_classification']='progress: R843 actual benchmark remains live;R844 fresh closed-profile attribution,exact reached ISA and byte/tile price completed on CPU'
    current['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    preserve=['selected','selected_build','selected_normal_build','selected_artifacts','latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope']
    assert all(current.get(k)==before.get(k)for k in preserve)
    current['metadata_reconciliation_R844']=dict(previous_CURRENT_sha256=before_sha,
        previous_values=str((H/'before-authoritative-fields.json').relative_to(ROOT)),previous_values_sha256=sha(H/'before-authoritative-fields.json'),
        changed_aliases=fields,previous_absent_fields=[k for k in fields if k not in before],selected_and_canonical_rate_values_preserved=True,existing_raw_performance_evidence_unchanged=True,current_observation=active['observed_at'],GPU_work_started=False)
    path.write_text(json.dumps(current,indent=2)+'\n')
    note='\n## R844 — current fixed-stage CPU attribution and distinct HC reuse hypothesis\n\nClosed R842 actual-control traces reconcile all128prefill chunks/213756calls/57names;no unknown duration. Three reached full-function ISA/metadata audits and13negative controls pass. UsedVGPR138/211/256 forHC-down/SSM/HC-up-mix are static facts,not occupancy or a bandwidth ceiling. A distinct sameBK256/BN32 paired-feature HC-down proposal saves83,886,080logical source-request bytes per call on paper;it is unimplemented and unmeasured. Current aliases are reconciled to the verified live R843 and actual R842 release,with all former values and selected/performance evidence preserved. R843 benchmark inputs remain byte-identical. Report:`'+str((D/'CURRENT-FIXED-STAGES-AND-HC-REUSE-R844.md').relative_to(ROOT))+'`.\n'
    for path in [ROOT/'docs/PROGRESS.md',D/'LATEST-EXPERIMENT-TESTS.md']:
        with path.open('a')as f:f.write(note)
    out=dict(passed=True,CPU_only=True,GPU_started=False,analysis_sha256=sha(H/'analysis.json'),source_sha256=sha(Path(__file__)),
        exact_tile_coverage=320,source_byte_price_independently_enumerated=True,all128_tables_reconciled=True,
        report_sha256=sha(D/'CURRENT-FIXED-STAGES-AND-HC-REUSE-R844.md'),previous_CURRENT_sha256=before_sha,
        updated_CURRENT_sha256=sha(E/'CURRENT.json'),selected_and_canonical_rate_values_preserved=True,existing_raw_performance_evidence_unchanged=True,
        R843_snapshot_observed_at=live['at'],R843_frozen_inputs_unchanged=True,future_grant=False)
    (H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
