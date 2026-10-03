# SPDX-License-Identifier: MIT
from pathlib import Path
import csv,json,os
out=Path(__file__).resolve().parent
cache=Path('evidence/dgx-ple-pool-model-r1/matplotlib-cache');cache.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(cache.resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
with (out/'measurements.csv').open() as f:rows={r['variant']:r for r in csv.DictReader(f)}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
for ax,key,title in [(axes[0],'prefill_tokens_s','Prefill to first sample'),(axes[1],'decode_tokens_s','Decode · 31 intervals')]:
 values=[float(rows[k][key]) for k in ['io1','io16','io64']]
 bars=ax.bar(['1 worker','16 workers','64 workers'],values,color=['#667085','#007f8b','#316ca6'],width=.6)
 ax.bar_label(bars,fmt='%.2f',padding=4);ax.set_ylim(0,max(values)*1.18);ax.set_ylabel('token/s');ax.set_title(title);ax.grid(axis='y',alpha=.15)
values=[]
for name in ['baseline-decode-gaps.json','decode-gaps.json']:
 data=json.loads((out/name).read_text());values.append(next(x['ns'] for x in data['largest_gap_pairs'] if 'embed(lie_cuda_ple_args)' in x['after'])/1e6)
bars=axes[2].bar(['Earlier serial\ntrace','16-worker\ntrace'],values,color=['#667085','#007f8b'],width=.6)
axes[2].bar_label(bars,fmt='%.2f',padding=4);axes[2].set_ylim(0,max(values)*1.18);axes[2].set_ylabel('milliseconds');axes[2].set_title('PLE decode gap · separate profiles');axes[2].grid(axis='y',alpha=.15)
fig.suptitle('Original Qwen3.8 Flash Next · LIE CUDA · GB10 · fixed I/O pool',fontweight='bold',fontsize=14)
fig.supxlabel('8K physical prompt · C1 · capacity 256K · chunk 2048 · int8 KV · 32 greedy outputs\nRates: same executable, one unprofiled observation per arm; loading excluded. Gap: prior vs new trace.',fontsize=9)
fig.savefig(out/'benchmark.png',dpi=170);fig.savefig(out/'benchmark.svg');plt.close(fig)
p=out/'benchmark.svg';p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
