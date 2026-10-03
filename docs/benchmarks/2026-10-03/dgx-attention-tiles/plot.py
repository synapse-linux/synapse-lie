# SPDX-License-Identifier: MIT
from pathlib import Path
import csv,os
cache=Path("evidence/dgx-attention-model-r1/matplotlib-cache");cache.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(cache.resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('docs/benchmarks/2026-10-03/dgx-attention-tiles')
rows=list(csv.DictReader((out/'measurements.csv').open()))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10.4,4.3),layout='constrained')
for variant,color,label in [('baseline','#667085','Previous'),('tiled','#007f8b','256-row attention tiles')]:
 data=[r for r in rows if r['variant']==variant]
 for ax,key,title in [(axes[0],'prefill_tokens_s','Prefill to first sample'),(axes[1],'decode_tokens_s','Decode: 31 inter-output intervals')]:
  ys=[float(r[key]) for r in data];ax.plot([0,1],ys,'o-',lw=2,color=color,label=label)
  for x,y in enumerate(ys):ax.annotate(f'{y:,.1f}',(x,y),xytext=(0,9 if y==max(float(r[key]) for r in rows if r['prompt_tokens']==data[x]['prompt_tokens']) else -16),textcoords='offset points',ha='center',fontsize=9,color=color)
  ax.set_xticks([0,1],['8K','128K']);ax.set_xlabel('Physical input tokens');ax.set_ylabel('token/s');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_xlim(-.25,1.25)
axes[0].set_ylim(850,1130);axes[1].set_ylim(16.5,20.2);axes[0].legend(loc='lower left',frameon=False)
fig.suptitle('Original Qwen3.8 Flash Next · LIE CUDA · GB10',fontsize=14,fontweight='bold')
fig.supxlabel('C1 · capacity 256K · chunk 2048 · int8 KV · greedy AR · one observation per point\n673.7 MiB less allocated per session; no established prefill speedup',fontsize=9)
fig.savefig(out/'benchmark.png',dpi=170);fig.savefig(out/'benchmark.svg');plt.close(fig)
