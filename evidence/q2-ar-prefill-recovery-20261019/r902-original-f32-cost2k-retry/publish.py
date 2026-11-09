# SPDX-License-Identifier: MIT
"""Publish only verified scalar/hash metadata; never export physical/output IDs."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=read(H/'window-plan.json');v=read(H/'verification.json');root=H/p['label'];review=read(root/'independent-review.json')
 assert v['passed']and v['external_passed']and review['passed']
 assert review['plan_sha256']==sha(H/'window-plan.json')
 assert read(H/'actual-numerical-driver-result.json')['actual_child_exit_code']==0
 assert read(H/'external-check-exit.json')['actual_exit_code']==0
 assert review['original_model_processes']==12 and review['measured_processes']==8 and review['warmup_processes']==4
 assert all(not x['quality_assessed']for x in review['runs'])
 observations=read(root/'fixture.observations.json')
 temperatures=[value for row in observations for key,value in row['sensors'].items()if key.startswith('k10temp/temp')and key.endswith('_input')]
 assert temperatures and max(temperatures)<=100000
 rows=[]
 for mode in ('ar','mtp'):
  for x in review['groups'][mode]['raw_samples']:
   rows.append(dict(mode=mode.upper(),sample=x['name'],arm=x['arm'],process_warmup=x['warmup'],
    context=x['context'],PP=x['PP'],TG=x['TG'],prefill_ns=x['prefill_ns'],decode_ns=x['decode_ns'],
    mtp_drafted_tokens=x['mtp_drafted_tokens'],mtp_accepted_tokens=x['mtp_accepted_tokens'],
    physical_input_sha256=x['physical_input_sha256'],output_ID_sha256=x['output_ID_sha256']))
 with(D/'ORIGINAL-F32-COST-R902.csv').open('x',newline='')as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
 lines=['<!-- SPDX-License-Identifier: MIT -->','# Original-F32 PP2048/TG128 comparison — R902','',
 '2026-11-09, Strix Halo `.157`. Twelve unprofiled original-model shared-core',
 'processes:four predeclared process warmups excluded,eight measured in ABBA',
 'order,separately AR and embedded Qwen MTP. No benchmark/harness patch or',
 'numerical kernel change. Same39images/frontends;only host-loader F32 stack',
 'preparation differs. All measured samples,including slow ones,are retained.','',
 'Exactly2048 physical prompt IDs/chunk2048/TG128,C1,cache/live-cache0,Yarn2,',
 'capacity262273,ignore-EOS. Native corpus-walk core-sync phase durations define',
 'PP=2048e9/prefill_ns and TG=128e9/decode_ns. Each arm aggregates two measured',
 'durations;whole-process wall and prepared-phase timing are not substituted.','',
 '| Mode | Parent PP | Original-F32 PP | Change | Parent TG | Original-F32 TG | Change |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for mode in ('ar','mtp'):
  group=review['groups'][mode];pp,tg=group['PP'],group['TG']
  lines.append(f"| {mode.upper()} | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.3f}% | {tg['control_tps']:.3f} | {tg['candidate_tps']:.3f} | {tg['delta_percent']:+.3f}% |")
 lines+=['','Rates are tok/s. This is an end-to-end representation/dispatch comparison.',
 'Different generated tokens can change expert routing and MTP acceptance;the',
 'table does not isolate a leaf-kernel or memory-bandwidth cause. Original-F32',
 'task quality,long-context cost and complete BLAS/runtime byte custody remain',
 'open. No precision/default promotion follows from these timings.','',
 '## Complete warmup and measured samples','',
 '| Mode | Sample | Role | PP | TG | MTP drafted/accepted |',
 '|---|---|---|---:|---:|---:|']
 for x in rows:
  role='excluded process warmup'if x['process_warmup']else'measured'
  lines.append(f"| {x['mode']} | {x['sample']} | {role} | {x['PP']:.3f} | {x['TG']:.3f} | {x['mtp_drafted_tokens']}/{x['mtp_accepted_tokens']} |")
 lines+=['','## Order pairs and spread','',
 '| Mode/phase | AB pair change | BA pair change | Parent sample range | Original-F32 range |',
 '|---|---:|---:|---:|---:|']
 for mode in ('ar','mtp'):
  group=review['groups'][mode]
  measured=[x for x in group['raw_samples']if not x['warmup']]
  for phase in ('PP','TG'):
   pair=group['pair_deltas'][phase]
   control=[x[phase]for x in measured if x['arm']=='parent'];candidate=[x[phase]for x in measured if x['arm']=='original-f32']
   lines.append(f"| {mode.upper()} {phase} | {pair['a']:+.3f}% | {pair['b']:+.3f}% | {min(control):.3f}–{max(control):.3f} | {min(candidate):.3f}–{max(candidate):.3f} |")
 lines+=['','[Exact samples and sequence hashes](ORIGINAL-F32-COST-R902.csv). Physical/generated',
 'token arrays remain private. Sequence hashes are diagnostics,not a task-quality gate.','',
 '## Verification and preserved failure','',
 f"Workload/review/driver/collection/external checks exit0;{v['artifact_hashes_verified']}collected hashes verify.",
 f"Remote CPU peak{max(temperatures)/1000:.3f}C<100C. Full343904-byte SmallGemm HSA",
 'images match in every case;both role names refer to one distinct numerical',
 'image. Original storage/cache metadata is unchanged. Two external scans find',
 'owned PID/start/groups absent,KFD empty,and exact boot/model/registry receipts.',
 'FDs/ports are owner-waived;no acquired locks or future grant are claimed.','',
 'R901 remains failed:its first excluded warmup model command succeeded,but',
 'the reader incorrectly hashed JSON rather than the native uint32 little-endian',
 'token stream. Its raw evidence/exit1/closure remain intact. R902 corrects only',
 'that reader and the fresh run/predecessor bindings;its native-frame replay and',
 'four corrupted-input refusals passed before admission. No R901 sample is reused',
 'as a measured R902 point.','',
 f"Plan SHA256: `{sha(H/'window-plan.json')}`.",
 f"Strong closure: `{v['strong_sha256']}`.",
 f"Release: `{v['release_sha256']}`.",
 'Evidence: `E/r902-original-f32-cost2k-retry/delivery.json`.',
 '']
 (D/'ORIGINAL-F32-COST-R902.md').write_text('\n'.join(lines))
 delivery=dict(passed=True,plan_sha256=sha(H/'window-plan.json'),groups=review['groups'],
  artifact_hashes_verified=v['artifact_hashes_verified'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
  review_sha256=sha(root/'independent-review.json'),external_retirement_passed=True,remote_CPU_peak_C=max(temperatures)/1000,
  original_model_processes=12,measured_processes=8,warmup_processes=4,
  numerical_GPU_images_unchanged=True,benchmark_harness_changed=False,task_quality_assessed=False,
  normal_default_changed=False,causal_per_kernel_cost_claim=False,
  public_report_sha256=sha(D/'ORIGINAL-F32-COST-R902.md'),public_csv_sha256=sha(D/'ORIGINAL-F32-COST-R902.csv'),future_grant=False)
 with(H/'delivery.json').open('x')as f:json.dump(delivery,f,indent=2);f.write('\n')
 print(json.dumps(dict(passed=True,groups={mode:{k:v for k,v in review['groups'][mode].items()if k in ('PP','TG','pair_deltas')}for mode in ('ar','mtp')},remote_CPU_peak_C=delivery['remote_CPU_peak_C'],hashes=v['artifact_hashes_verified'])))
if __name__=='__main__':main()
