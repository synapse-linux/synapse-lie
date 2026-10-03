# SPDX-License-Identifier: MIT
"""Plot all native measurements; the 128K point is a single observation."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[4] / 'evidence/matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
data = json.loads((p / 'measurements.json').read_text())
plt.rcParams['svg.hashsalt'] = 'synapse-lie-native-sampling-2026-10-03'
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for col, (workload, title) in enumerate([('prose', '64 input · prose T1 · 256 output'),
                                       ('8k', '8192 input · counting T0 · 32 output'),
                                       ('128k', '131072 input · counting T0 · 256 output')]):
    for row, metric in enumerate(['prefill_tps', 'decode_tps']):
        ax = axes[row, col]
        for i, backend in enumerate(['host', 'device']):
            stats = next(s[metric] for s in data['distributions']
                         if s['workload'] == workload and s['sampling_backend'] == backend)
            values = stats['all']
            offset = [(j - (len(values) - 1) / 2) * .06 for j in range(len(values))]
            ax.scatter([i + x for x in offset], values, color=['#2463a3', '#d27616'][i], zorder=3)
            ax.errorbar(i, stats['median'],
                        yerr=[[stats['median'] - stats['min']], [stats['max'] - stats['median']]],
                        fmt='D', color='#222222', capsize=6, zorder=4)
            ax.annotate(f"{stats['median']:.2f}", (i, stats['max']),
                        xytext=(0, 8), textcoords='offset points', ha='center')
        ax.set_xticks([0, 1], ['Host sampling', 'GPU sampling'])
        ax.set_xlim(-.45, 1.45)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_ylabel(('Prefill' if row == 0 else 'Inter-output decode') + ' token/s')
        ax.grid(axis='y', alpha=.25)
        if row == 0:
            ax.set_title(title, fontsize=10)
fig.suptitle('Owned 48-layer Qwen3.8-Flash-Next · DGX Spark GB10 · C1 · AR', fontsize=14)
fig.text(.5, .02, 'Short/8K: 5 fresh-state trials after 1 warmup · 128K: 1 observation per arm\n'
                     'Dots: every measured trial · diamond/range: median/min–max · 1 inference owner + 16 I/O workers\n'
                     'Native host/device IDs agree; sampled prose differs from upstream. Performance target remains open.',
         ha='center', fontsize=9)
fig.tight_layout(rect=[0, .105, 1, .94])
fig.savefig(p / 'benchmark.svg', metadata={'Date': None})
fig.savefig(p / 'benchmark.png', dpi=170)
svg = p / 'benchmark.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
