# SPDX-License-Identifier: MIT
import csv,json,os
from pathlib import Path
r=Path.cwd();os.environ['MPLCONFIGDIR']=str(r/'run/glm53-decode-index-r1/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader((r/'docs/figures/glm53-decode-index-155-r1.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'width_ratios':[1.1,1]})
panels=[('decode_seconds','128 completed decode steps\nElapsed-time ratio: 2.48x'),('selector_seconds','DSA selection: 1,408 kernel calls\nOriginal score arithmetic and exact selected IDs')]
for ax,(column,title) in zip(axes,panels):
 values=[float(v[column]) for v in rows];ax.barh(['Original selector','Parallel selector'],values,color=['#8b98aa','#126c93'],height=.5)
 ax.invert_yaxis();ax.set_title(title,fontsize=11,pad=12);ax.set_xlabel('Seconds (lower is better)')
 ax.set_xlim(0,max(values)*1.24);ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
 for i,x in enumerate(values):ax.text(x+max(values)*.025,i,format(x,'.3f')+' s',va='center',fontsize=10)
fig.suptitle('GLM5.3-Flash Q2: connect the existing parallel selector to decode',fontsize=13,fontweight='bold')
fig.text(.5,.045,'.155 diagnostic with ROCm tracing | PP2048 / chunk2048 / TG128 | 128 output IDs unchanged\nSingle retained control + one new candidate; .157 performance qualification remains open',ha='center',fontsize=9,color='#334155')
fig.tight_layout(rect=[0,.14,1,.9]);stem=r/'docs/figures/glm53-decode-index-155-r1'
fig.savefig(str(stem)+'.png',dpi=160);fig.savefig(str(stem)+'.svg',metadata={'Date':None});plt.close(fig)
svg=Path(str(stem)+'.svg');svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines())+'\n')
print('Updated plot labels without overlap; derived evidence only.')

