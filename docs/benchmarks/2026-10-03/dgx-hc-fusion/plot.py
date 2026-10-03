# SPDX-License-Identifier: MIT
"""Plot complete warm-trial samples and observed ranges from measurements.json."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['svg.hashsalt'] = 'synapse-lie-hc-fusion-2026-10-03'
p = Path(__file__).resolve().parent
data = json.loads((p / 'measurements.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
colors = ['#2463a3', '#d27616']
for ax, metric, title in zip(axes, ['prefill_tps', 'decode_tps'], ['Prefill to first sample', 'Decode inter-output intervals']):
    values = []
    for i, arm in enumerate(data['distributions']):
        stats = arm[metric]
        values.extend(stats['all'])
        ax.scatter([i + offset for offset in [-.12, -.06, 0, .06, .12]], stats['all'],
                   s=36, color=colors[i], zorder=3)
        ax.errorbar(i, stats['median'], yerr=[[stats['median'] - stats['min']], [stats['max'] - stats['median']]],
                    fmt='D', color='#222222', capsize=8, markersize=5, zorder=4)
        ax.annotate(f"{stats['median']:.2f}", (i, stats['max']), xytext=(0, 12), textcoords='offset points', ha='center')
    span = max(values) - min(values)
    ax.set_ylim(min(values) - span * .4, max(values) + span * .8)
    ax.set_xticks([0, 1], ['Separate HC', 'Fused decode HC'])
    ax.set_xlim(-.4, 1.4)
    ax.set_ylabel('token/s (measured-range axis)')
    ax.set_title(title)
    ax.grid(axis='y', alpha=.25)
fig.suptitle('Original Qwen3.8-Flash-Next · GB10 · 8K input · C1 · no MTP', fontsize=13)
fig.text(.5, .04, '5 fresh-session trials after 1 warmup per arm · dots: all samples · diamond/range: median/min–max\n'
                     '16 I/O workers + 1 inference owner · serial arms · uncontrolled filesystem cache · profile excluded',
         ha='center', fontsize=9)
fig.tight_layout(rect=[0, .13, 1, .91])
fig.savefig(p / 'benchmark.svg', metadata={'Date': None})
fig.savefig(p / 'benchmark.png', dpi=170)
svg = p / 'benchmark.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
