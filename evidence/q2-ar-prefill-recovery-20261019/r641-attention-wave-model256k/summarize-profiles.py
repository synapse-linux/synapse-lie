# SPDX-License-Identifier: MIT
"""Retain every signed diagnostic delta without inventing a causal verdict."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert read(H/'profile-comparison-exit.json')['actual_exit_code']==0
d=read(H/'profile-comparison.stdout.json');p=read(H/'window-plan.json')
assert d['passed']and d['read_only']and not d['GPU_used']and d['new_model_requests']==0
assert d['plan_sha256']==sha(H/'window-plan.json')
assert d['frozen_reader_sha256']==p['staged_sha256']['profile-review.py']
assert d['actual_late_attention_calls']==[1152,1152]and d['actual_prefill_chunks']==[128,128]
ledger=d['ledger'];a,b=d['target_ns'];delta=b-a;kernel=ledger['interval_deltas_ns']['kernel_ns']
assert ledger['closure_residual_ns']==0 and sum(ledger['kernel_delta_ns'].values())==kernel
assert ledger['kernel_delta_ns']['Attention complete late-V sparse']==delta
for phase in d['prefill_totals']:
 assert phase['kernel_ns']-phase['overlap_ns']+phase['gap_ns']-phase['span_ns']==0
other=kernel-delta
result=dict(passed=True,diagnostic_only=True,model_throughput_assessed=False,
 input_sha256=d['input_sha256'],plan_sha256=d['plan_sha256'],
 native_target_ns=a,candidate_target_ns=b,target_delta_ns=delta,
 target_latency_delta_percent=(b/a-1)*100,other_kernel_delta_ns=other,
 total_kernel_delta_ns=kernel,closure_residual_ns=0,
 target_share_of_signed_kernel_delta_percent=delta/kernel*100 if kernel else None,
 other_share_of_signed_kernel_delta_percent=other/kernel*100 if kernel else None,
 prefill_totals=d['prefill_totals'],all_signed_kernel_deltas_ns=ledger['kernel_delta_ns'],
 cause_identified=False,thermal_or_bandwidth_cause_claimed=False,
 final_inventory_crosscheck_pending=True,new_GPU_work=False)
(H/'profile-comparison-summary.json').write_text(json.dumps(result,indent=2)+'\n')
csv_path=D/'ATTENTION-WAVE-MODEL256K-R641-DIAGNOSTIC-KERNELS.csv'
with csv_path.open('w')as f:
 w=csv.DictWriter(f,fieldnames=['kernel_or_group','delta_ns','delta_ms','changed_family'],lineterminator='\n');w.writeheader()
 for name,ns in sorted(ledger['kernel_delta_ns'].items(),key=lambda x:abs(x[1]),reverse=True):
  w.writerow(dict(kernel_or_group=name,delta_ns=ns,delta_ms=ns/1e6,changed_family=name=='Attention complete late-V sparse'))
with csv_path.open()as f:assert sum(int(x['delta_ns'])for x in csv.DictReader(f))==kernel
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R641: completed diagnostic profiles, throughput comparison still active

Both original-model 256K/TG1 profiles and their frozen case reviews exited 0.
ON launches the exact private late-V kernel 1,152 times; OFF launches native.
Both keep the 12 dense and 372 early calls, all unrelated launch geometry and
AR counts. Both complete attention images are resident in both arms.

These are **profiled sums**, not unprofiled PP/TG rates. The two full-process
warmups and four full 2K–256K ABBA walks follow the diagnostic profiles. Their
comparison, complete outputs, final review and closure remain pending.

| Profiled scope | Native s | Candidate s | Signed change s |
|---|---:|---:|---:|
| Late-V attention, 1,152 calls | {a/1e9:.9f} | {b/1e9:.9f} | {delta/1e9:+.9f} |
| All prefill kernels | {d['prefill_totals'][0]['kernel_ns']/1e9:.9f} | {d['prefill_totals'][1]['kernel_ns']/1e9:.9f} | {kernel/1e9:+.9f} |

Late-attention latency increases {result['target_latency_delta_percent']:.6f}%.
It accounts for {result['target_share_of_signed_kernel_delta_percent']:.6f}% of
the signed kernel-time difference. The other, source-unchanged kernel families
account for {other/1e9:+.9f}s. Every signed name/group difference is retained in
the [complete ledger CSV]({csv_path.name}); no negative entry is dropped.

The complete kernel/overlap/gap/span ledger closes with zero residual. That
closure prices the observed difference; it does not identify its cause. There
is no measured clock/bandwidth/occupancy explanation and no correction applied
to make the candidate appear faster. No model-throughput or promotion claim.
Profile inputs are hash-bound; the final collected strong inventory must still
confirm the same bytes after the active scope ends.

[Frozen scope and progress](ATTENTION-WAVE-MODEL256K-R641-PLAN.md).
'''
(D/'ATTENTION-WAVE-MODEL256K-R641-DIAGNOSTIC.md').write_text(text)
print(json.dumps({k:result[k]for k in ['passed','target_latency_delta_percent','other_kernel_delta_ns','total_kernel_delta_ns','closure_residual_ns','cause_identified']}))
