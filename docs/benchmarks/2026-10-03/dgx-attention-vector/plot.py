# SPDX-License-Identifier: MIT
from pathlib import Path
import csv,json,os
cache=Path('evidence/dgx-attention-vector-model-r1/matplotlib-cache');cache.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(cache.resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('docs/benchmarks/2026-10-03/dgx-attention-vector')
rows={r['variant']:r for r in csv.DictReader((out/'measurements.csv').open()) if int(r['prompt_tokens'])==8192}
profiles={v:json.loads((out/(v+'-profile.json')).read_text()) for v in ['baseline','candidate']}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained');colors=['#667085','#007f8b']
for ax,key,title in [(axes[0,0],'prefill_tokens_s','Prefill to first sample · no profiler'),(axes[0,1],'decode_tokens_s','Decode · no profiler')]:
 ys=[float(rows[v][key]) for v in ['baseline','candidate']];bars=ax.bar(['Previous','Vector cache reads'],ys,color=colors,width=.55)
 ax.bar_label(bars,fmt='%.2f',padding=4);ax.set_ylim(0,max(ys)*1.18);ax.set_ylabel('token/s');ax.set_title(title);ax.grid(axis='y',alpha=.15)
for ax,phase,title in [(axes[1,0],'prefill','Attention kernel · prefill · separate traces'),(axes[1,1],'decode','Attention kernel · decode · separate traces')]:
 ys=[sum(k['total_ns'] for k in profiles[v]['phases'][phase]['kernels'] if 'chunks<' in k['name'])/1e9 for v in ['baseline','candidate']]
 bars=ax.bar(['Previous','Vector cache reads'],ys,color=colors,width=.55);ax.bar_label(bars,fmt='%.3f',padding=4);ax.set_ylim(0,max(ys)*1.18);ax.set_ylabel('seconds');ax.set_title(title);ax.grid(axis='y',alpha=.15)
fig.suptitle('Original Qwen3.8 Flash Next · LIE CUDA · GB10',fontsize=14,fontweight='bold')
fig.supxlabel('8K physical prompt · C1 · capacity 256K · chunk 2048 · int8 KV · greedy AR\n32 outputs / 31 decode intervals · one observation per arm · loading excluded\n128K candidate: incomplete thermal stop; no rate',fontsize=9)
fig.savefig(out/'benchmark.png',dpi=170);fig.savefig(out/'benchmark.svg');plt.close(fig)

svg=out/'benchmark.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
