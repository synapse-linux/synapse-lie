# SPDX-License-Identifier: MIT
"""Post-closure report and scientific plot, from retained raw core-bench records."""
from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import math
import struct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path.cwd()
run="glm53-matrix-iq2-157-20261010-r1"
local=root/"evidence"/run
remote=local/"remote"
evidence=remote/"evidence"
plan_path=root/"config"/(run+"-plan.json")
plan=json.loads(plan_path.read_text())
review=json.loads((evidence/"independent-review.json").read_text())
closure=json.loads((local/"external-closure.json").read_text())
assert review["passed"] and closure["passed"]
assert json.loads((local/"ssh-result.json").read_text())["exit_code"]==0
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
measurements=review["measurements"]
previous={
 "01-parent-16k":"glm53-reopened-control16k-155-20261010-r1",
 "02-candidate-16k":"glm53-matrix-iq2-wave-core16k-155-20261010-r1",
 "03-parent-128k":"glm53-index-dpp-cap256-core128k-155-20261010-r1",
 "04-candidate-128k":"glm53-matrix-iq2-wave-core128k-155-20261010-r1"}
for row in measurements:
 tag=row["tag"];job=row["job"]
 result=json.loads((evidence/(tag+".result.json")).read_text())
 assert result["exit_code"]==0 and result["guard_error"] is None
 row["started_at"]=result["started_at"];row["finished_at"]=result["finished_at"]
 row["cpu_peak_celsius"]=max(max(x["cpu_c"]) for x in result["observations"])
 row["min_mem_available_bytes"]=min(x["mem_available"] for x in result["observations"])
 row["benchmark_file"]=str((evidence/(tag+".bench.jsonl")).relative_to(root))
 row["command_exit_code"]=result["exit_code"]
 row["non_prefill_decode_ns"]=job["total_ns"]-job["prefill_ns"]-job["decode_ns"]
 prior=root/"evidence"/previous[tag]/"bench.jsonl"
 old=next(x["output_ids"] for x in map(json.loads,prior.read_text().splitlines()) if x["event"]=="job")
 row["same_binary_cross_host_ids"]={"saved_155_bench":str(prior.relative_to(root)),"sha256":sha(prior),
     "all_output_ids_equal":old==job["output_ids"],"first_difference_zero_based":next((i for i,(a,b) in enumerate(zip(old,job["output_ids"])) if a!=b),None),
     "not_a_quality_or_cross_host_speedup_claim":True}
comparisons=[]
for inp in ("16k","128k"):
 a=next(x for x in measurements if x["input"]==inp and x["arm"]=="parent")
 b=next(x for x in measurements if x["input"]==inp and x["arm"]=="candidate")
 ids_a=a["job"]["output_ids"];ids_b=b["job"]["output_ids"]
 comparisons.append({"input":inp,"parent":a["tag"],"candidate":b["tag"],
  "pp_change_percent":100*(b["pp_tps"]/a["pp_tps"]-1),"tg_change_percent":100*(b["tg_tps"]/a["tg_tps"]-1),
  "pp_time_saved_seconds":(a["job"]["prefill_ns"]-b["job"]["prefill_ns"])/1e9,
  "output_ids_equal":ids_a==ids_b,"first_output_difference_zero_based":next((i for i,(u,v) in enumerate(zip(ids_a,ids_b)) if u!=v),None)})
report={"SPDX-License-Identifier":"MIT","schema":"synapse-lie.glm53-matrix-iq2-157-results.v1",
 "run_id":run,"host":plan["host"],"boot":plan["boot"],"created_at":dt.datetime.now(dt.timezone.utc).isoformat(),
 "plan":str(plan_path.relative_to(root)),"plan_sha256":sha(plan_path),"source_commit":plan["source_commit"],
 "original_model":plan["model"],"fixed_parameters":plan["fixed_parameters"],"inputs":plan["inputs"],
 "binaries":plan["binaries"],"measurements":measurements,"comparisons":comparisons,
 "runner_exit_code":0,"independent_review_exit_code":closure["independent_review_exit_code"],
 "collection_sha256":closure["collection_sha256"],"strong_closure_sha256":closure["strong_closure_sha256"],
 "release_sha256":closure["release_sha256"],"external_closure_sha256":sha(local/"external-closure.json"),
 "task_quality_assessed":False,"statistical_qualification":False,"sequence_equality_required":False,
 "decode_dispatch_changed":False,"weights_converted":False,"cache_policy":"off",
 "limitations":["One ordered sample per arm and context, no confidence interval.",
  "Parent16K has a large first-request residual outside executor PP/TG; keep all timers and do not attribute total-wall reduction to kernels.",
  "Changed greedy continuation is recorded but is neither a scored-task quality failure nor a pass.",
  "No attributed decode, reactive, MTP or cross-host speedup.","Two canonical context points, not a full context curve."]}
out=root/"config"/(run+"-results.json");out.write_text(json.dumps(report,indent=2)+"\n")
figdir=root/"docs/figures";figdir.mkdir(exist_ok=True)
base=figdir/"glm53-matrix-iq2-reopened-157"
with base.with_suffix('.csv').open('w',newline='') as f:
 fields=['context_tokens','arm','pp_tps','tg_tps','prefill_seconds','decode_seconds','ttft_seconds','total_seconds','non_prefill_decode_seconds','binary_sha256']
 writer=csv.DictWriter(f,fields,lineterminator='\n');writer.writeheader()
 for r in measurements:
  j=r['job'];writer.writerow({'context_tokens':j['prompt_tokens'],'arm':r['arm'],'pp_tps':r['pp_tps'],'tg_tps':r['tg_tps'],
   'prefill_seconds':j['prefill_ns']/1e9,'decode_seconds':j['decode_ns']/1e9,'ttft_seconds':j['first_token_ns']/1e9,
   'total_seconds':j['total_ns']/1e9,'non_prefill_decode_seconds':r['non_prefill_decode_ns']/1e9,'binary_sha256':r['binary_sha256']})
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':run})
fig,axes=plt.subplots(1,2,figsize=(12,5.3))
colors=['#66778b','#197f9c'];width=.33
for ax,metric,title in zip(axes,['pp_tps','tg_tps'],['Prefill','Decode']):
 vals=[]
 for index,arm in enumerate(['parent','candidate']):
  values=[next(r[metric] for r in measurements if r['arm']==arm and r['input']==inp) for inp in ('16k','128k')]
  vals+=values;xs=[x+(index-.5)*width for x in range(2)]
  bars=ax.bar(xs,values,width,color=colors[index],label='Saved parent' if index==0 else 'BF16 + router + IQ2')
  ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4,fontsize=11)
 ax.set_xticks([0,1],['16K','128K']);ax.set_xlabel('Physical prompt tokens');ax.set_ylabel('Tokens / second');ax.set_title(title,weight='bold',pad=14)
 ax.set_ylim(0,max(vals)*1.25);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
 for i,c in enumerate(comparisons):
  delta=c['pp_change_percent' if metric=='pp_tps' else 'tg_change_percent'];ax.text(i,max(vals)*1.12,f'{delta:+.2f}%',ha='center',weight='bold',color='#176556' if delta>=0 else '#9d4239')
 axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.21),ncol=2,frameon=False)
fig.suptitle('GLM-5.3-Flash original Q2 on .157',fontsize=16,weight='bold',y=.99)
fig.text(.5,.92,'C1 · 2048-token chunks · TG128 · cache off · one sample per arm',ha='center',fontsize=10)
fig.text(.5,.015,'Canonical executor timers; task quality and repeatability remain unassessed. Decode dispatch is unchanged.',ha='center',fontsize=9,color='#48515b')
fig.subplots_adjust(top=.82,bottom=.25,left=.08,right=.98,wspace=.28)
fig.savefig(base.with_suffix('.png'),dpi=160)
fig.savefig(base.with_suffix('.svg'),metadata={'Date':None})
plt.close(fig)
p=base.with_suffix('.svg');p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')
print(json.dumps({'result':str(out.relative_to(root)),'comparisons':comparisons,'graph':str(base.with_suffix('.png').relative_to(root))},indent=2))
