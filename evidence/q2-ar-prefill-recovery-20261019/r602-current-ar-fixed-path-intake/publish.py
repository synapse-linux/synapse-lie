# SPDX-License-Identifier: MIT
"""Publish the CPU-only attribution; retain the separate live GPU owner unchanged."""
import base64
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=read(H/'analysis.json');s=read(H/'static-audit.json')
assert a['passed'] and s['passed'] and not a['new_GPU_work']
for name,code in [('thermal',1),('binding-diagnosis-thermal',0),('corrected-thermal',0),('static-thermal',1),('static-corrected-thermal',0)]:
    assert read(H/name/'result.json')['exit_code']==code
assert sha(R/s['source_binary']['path'])==a['source_binary_sha256']
for name,want in s['source_sha256'].items():assert sha(R/name)==want
for proof in s['audited_top_symbols']:assert sha(R/proof['disassembly'])==proof['disassembly_sha256']
# Preserve the full emitted disassembly byte-for-byte, including EOF whitespace.
for path in sorted(H.glob('isa-*.txt')):
    raw=path.read_bytes()
    path.with_suffix(path.suffix+'.raw.json').write_text(json.dumps(dict(original=path.name,sha256=sha(path),bytes=len(raw),
        encoding='base64',base64=base64.b64encode(raw).decode(),reason='Exact emitted LLVM disassembly, including original whitespace.'),indent=2)+'\n')
old=[]
for short,name in [
    ('R366','qwen-q8-input-planar-component-2026-10-25.json'),
    ('R377','qwen-q8-k-row-pairs-component-2026-10-25.json'),
    ('R386','qwen-q8-k-parallel-pairs-component-2026-10-25.json'),
    ('R438','qwen-q8-compact-scales-component-2026-10-27.json'),
    ('R440','qwen-q8-scale-publication-component-2026-10-27.json'),
    ('R485','qwen-q8-local-owner-component-2026-10-27.json'),
]:
    path=R/'docs/development/validation'/name
    source=read(path)
    proof=source.get('analysis',source)
    assert proof.get('passed',proof.get('component_numerics_passed',False))
    assert proof.get('normal_default_changed',False) is False and proof.get('selected',False) is False
    old.append(dict(experiment=short,receipt=str(path.relative_to(R)),sha256=sha(path),
        decision=proof['decision'],replayed_now=False,unchanged_retry_admitted=False))
(H/'prior-q8-decisions.json').write_text(json.dumps(old,indent=2)+'\n')
ph=a['phase_ledgers']
control=ph[0]['phase']['kernel_ns']
families=[]
for row in ph[0]['families']:
    peer=next(x for x in ph[1]['families']if x['family']==row['family'])
    families.append(dict(family=row['family'],control_ms=row['kernel_ns']/1e6,second_ms=peer['kernel_ns']/1e6,
        control_share_percent=100*row['kernel_ns']/control))
receipt=dict(schema='lie.qwen.current-ar-fixed-path-intake.v1',passed=True,CPU_only=True,new_GPU_work=False,
    source_plan_sha256=a['source_plan_sha256'],source_binary_sha256=a['source_binary_sha256'],
    source_strong_sha256=a['source_strong_sha256'],traces=a['traces'],phase_ledgers=ph,families=families,
    observed_symbols=36,static_owned_symbols_bound=35,external_runtime_symbols=1,
    complete_executable_images_verified=36,full_top_ELF_functions_audited=8,
    priced_operators=len(a['priced_operators']),priced_original_Q8_descriptors=327,
    logical_priced_weight_bytes=5953126400,logical_bytes_scope='Source-request inventory only; excludes remaining work/KV and does not measure DRAM traffic',
    bandwidth_bound_verdict=None,actual_hardware_ceiling=None,
    existing_IQ2_arithmetic_signs_selected=True,existing_Q8_planar_vocabulary_selected=True,
    source_F32_prepared_F16_precision_debt_open=True,new_precision_narrowing=False,
    Q8_negative_instances_retained=old,next_priority=a['next_priority'],secondary_hypothesis=a['secondary_hypothesis'],
    initial_reader_failure_retained=True,static_source_path_failure_retained=True,
    corrected_analysis_exit=0,corrected_static_audit_exit=0,CPU_limit_C=98,
    CPU_peak_C=max(v for n in ['thermal','binding-diagnosis-thermal','corrected-thermal','static-thermal','static-corrected-thermal']
        for k,v in read(H/n/'result.json')['peak_c'].items()if 'hwmon6/' in k),
    normal_default_changed=False,selected='R584',MTP_optimization_paused=True,
    R601_GPU_window_changed=False,goal_complete=False,future_grant=False,
    evidence_root=str(H.relative_to(R)),
    detailed_analysis_sha256=sha(H/'analysis.json'),static_audit_sha256=sha(H/'static-audit.json'),
    source_files_sha256={p.name:sha(p)for p in H.glob('*.py')})
assert receipt['logical_priced_weight_bytes']==sum(x['logical_unique_stored_weight_bytes']for x in a['priced_operators'])
assert receipt['CPU_peak_C']<98
(H/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
public=R/'docs/development/validation/qwen-current-ar-fixed-path-intake-2026-10-30.json'
public.write_text(json.dumps(receipt,indent=2)+'\n')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
rows=['<!-- SPDX-License-Identifier: MIT -->','# Current ordinary-AR cost and selected-code intake — R602','',
'CPU analysis of the two saved R600 8K/TG1 traces closes. No new GPU request, model payload read, numerical build, throughput measurement or default change occurs. R584 remains selected and MTP optimization paused. The independent R601 full256K comparison continues unchanged.','',
'## Measured diagnostic scope','',
'Each trace contains one observed decode step: one n1 Embed, 48 router calls for 48 catalogue layers and 36 GDN calls for 36 recurrent layers. Both have 1473 dispatches/36 names. Control kernel sum is 34.256882 ms within a 43.001724 ms span; 8.744842 ms is inter-kernel gap. The second trace has 34.078602 ms kernel sum and 9.120728 ms gap. Interval union, overlap, counts and signed closure exactly reproduce the frozen review. These cold diagnostic steps are not sustained TG128 throughput.','',
'| Family | Control ms | Second trace ms | Control kernel share |','|---|---:|---:|---:|']
rows += [f"| {x['family']} | {x['control_ms']:.6f} | {x['second_ms']:.6f} | {x['control_share_percent']:.3f}% |"for x in families]
rows += ['', '## Tensor, operator and machine-code identity','',
'Fourteen disjoint priced operators cover 87.192/87.249% of kernel time. All 327 original Q8 descriptors in these fixed groups are priced by stored shapes, actual calls and launch geometry. Their combined logical inventory, including prepared F16 and active routed weights, is 5,953,126,400 bytes per step. This excludes other operations and KV work; repeated requests, cache misses and physical DRAM traffic are not measured. No hardware ceiling, bandwidth-bound verdict or occupancy claim follows.','',
'| Priced operator | Source / runtime weights | Calls | Control ms | Second trace ms |','|---|---|---:|---:|---:|']
for x in a['priced_operators']:
    rows.append(f"| {x['operator']} | {x['source_format']} / {x['runtime_weight_format']} | {x['costs'][0]['calls']} | {x['costs'][0]['kernel_ns']/1e6:.6f} | {x['costs'][1]['kernel_ns']/1e6:.6f} |")
rows += ['',
'All 36 static code objects match the actual captured executable byte-for-byte. Thirty-five LIE symbols each match a unique embedded function/complete ABI metadata. The remaining symbol is the external ROCm `__amd_rocclr_copyBuffer`: its 0.007640/0.002920 ms remains in the runtime family, with no owned-image identity claim. This corrects the initial failed reader instead of dropping its work. Static binding is not a runtime loaded-module census.','',
'Full ELF byte extents for the eight highest-time symbols are audited, including every return block and excluding alignment padding. Selected Q8 K-cooperation remains 175 static packets, 36 VGPR, 11 SGPR, 2560 bytes LDS, zero scratch and one barrier. Q2 down is 473 packets, 78 VGPR, 22 SGPR, zero LDS/scratch and no CTA barrier. These are static facts, not measured occupancy or dynamic instruction cost.','',
'## Decisions before another kernel','',
'1. Prioritize the reached Q8 fixed path: its K-cooperative input alone costs 8.791658 ms/25.664% of control kernel time. Dense/small projection plus HC families account for about 75.8%.','2. Preserve the six separately qualified Q8 decisions (R366/R377/R386/R438/R440/R485). Most regress both reached shapes; the small shape-specific R366 signal remains recorded. No unchanged retry is admitted. These historical receipts were inspected and hashed, not replayed or remeasured in R602.','3. Examine one distinct original-byte address-delivery hypothesis for the actual Q8 K2560 consumer. Native ISA already performs 64-bit code loads; changing names or adding the already-selected IQ2 arithmetic signs cannot be counted as a new optimization. Any candidate needs the exact original per-wave products, FMA order, scale bits and caller, followed by full operator numerics and matched performance. No candidate is admitted by this intake.','4. Keep the Q2 expert-cohort idea secondary: at C1 AR ten slots currently occupy two groups of eight waves, with six inactive waves. Two groups of five preserve the ten active owners in source arithmetic. This removes no useful weight bytes and proves no speedup. Batched/MTP paths must remain untouched; this is not yet an implementation.','',
'Original F32 router/shared-gate and alpha/beta weights already feed a prepared F16 stack. R187/R188 record changed values, including rounded-to-zero values. Parent parity does not prove original-F32 equivalence; this precision debt stays explicit and no new narrowing is introduced.','',
'## Validation and remaining gates','',
'Corrected attribution and static audits exit 0 under GPU-masked local CPU execution. Initial missing-runtime-symbol and source-path failures remain with exact source/log/exit records. Peak local CPU is 86.375 C under the 98 C bound. No original-model, graph replay, task-quality, new timing, model selection or family completion is claimed.','',
'[Receipt](../../../../../development/validation/qwen-current-ar-fixed-path-intake-2026-10-30.json).','']
(D/'CURRENT-AR-FIXED-PATH-R602.md').write_text('\n'.join(rows))
# Update secondary evidence only. The active GPU owner and latest release remain exact.
p=R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
c=read(p)
old_owner={k:c.get(k)for k in ['active_gpu_window','active_runtime','latest_release','selected','selected_build']}
c['r602']=dict(receipt=str(public.relative_to(R)),sha256=sha(public),CPU_only=True,
    classified_names=36,owned_symbols_bound=35,external_runtime_symbols=1,priced_operators=14,
    dominant_AR_priority='Q8 fixed input/output and HC; preserve six prior Q8 decisions',
    secondary_Q2_cohort_not_admitted=True,new_GPU_work=False)
c['parallel_CPU_completed_block']='R602 current AR fixed-path attribution/static identity/byte ledger; no new GPU/default change'
assert old_owner=={k:c.get(k)for k in old_owner}
p.write_text(json.dumps(c,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(dict(passed=True,owned_symbols=35,external_runtime=1,priced_operators=14,static_functions=8,
    next='Distinct qualified Q8 fixed-path axis after current R601 closure',R601_owner_unchanged=True)))
