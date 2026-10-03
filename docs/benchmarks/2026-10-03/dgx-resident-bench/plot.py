#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline original-weight observations; no inference or model operation."""
from pathlib import Path
import json,os
root=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(root/'matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=json.loads((root/'measurements.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
colors=['#1665ad','#d75a19','#27834d']
for workers,color in zip([1,16,64],colors):
 trials=[r for r in rows['trials'] if r['io_workers']==workers]
 for ax,metric in zip(axes[0],['prefill_tps','decode_tps']):
  measured=[r for r in trials if not r['warmup']]
  ax.plot([r['trial'] for r in measured],[r[metric] for r in measured],'o-',color=color,label=f'{workers} I/O workers')
  warm=trials[0];ax.scatter([0],[warm[metric]],marker='^',facecolors='none',edgecolors=color,s=70)
 summary=next(r for r in rows['distributions'] if r['io_workers']==workers)
 for ax,metric in zip(axes[1],['prefill_tps','decode_tps']):
  d=summary[metric];x=[1,16,64].index(workers)
  ax.errorbar([x],[d['median']],yerr=[[d['median']-d['min']],[d['max']-d['median']]],fmt='o',capsize=6,color=color)
  ax.annotate(f"{d['median']:.2f}",(x,d['median']),xytext=(16,12),textcoords='offset points',ha='left',color=color)
for ax,title in zip(axes[0],['Prefill to first sample','Decode over 31 inter-output intervals']):
 ax.set_title(title);ax.set_xlabel('Trial (0 = excluded warmup)');ax.set_ylabel('Tokens/s');ax.set_xticks(range(6));ax.grid(alpha=.25);ax.legend(fontsize=8)
for ax,title in zip(axes[1],['Measured prefill median and observed min–max','Measured decode median and observed min–max']):
 ax.set_title(title);ax.set_xlabel('Fixed I/O workers');ax.set_ylabel('Tokens/s');ax.set_xticks(range(3),['1','16','64']);ax.grid(alpha=.25);ax.margins(x=.35)
 axes_range=ax.get_ylim();ax.set_ylim(axes_range[0],axes_range[1]+(axes_range[1]-axes_range[0])*.3)
fig.suptitle('LIE original 48-layer model · .158 GB10 · 8K physical input / C1 / 32 greedy outputs\nFresh KV/GDN/ngram state; one weight load per arm; no MTP/vision\nFive measured trials each; filesystem cache uncontrolled; intervals are not confidence bounds',fontsize=11)
fig.savefig(root/'benchmark.svg');fig.savefig(root/'benchmark.png',dpi=160);plt.close(fig)

# Keep generated SVG whitespace canonical without changing plot geometry.
svg=root/'benchmark.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
