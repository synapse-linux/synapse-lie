#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = json.loads((here / 'measurements.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
entries = [('python-direct', 'Direct Python'), ('c17-embedded', 'C17 entry')]
colors = ['#1c70b3', '#cf6021']
for axis, workload in zip(axes, ['prose', '128k']):
    for index, (entry, label) in enumerate(entries):
        arm = data['arms'][workload + '-' + entry]
        metric = arm['metrics']['inter_output_tps']
        center = metric['median']
        axis.errorbar(index, center, yerr=[[center - metric['min']], [metric['max'] - center]],
                      fmt='o', capsize=7, color=colors[index])
        axis.scatter([index + .025 * (j - (len(metric['samples']) - 1) / 2) for j in range(len(metric['samples']))],
                     metric['samples'], color=colors[index], marker='.', alpha=.7)
        axis.annotate(f'{center:.2f}', (index, metric['max']), xytext=(0, 12), textcoords='offset points', ha='center')
    axis.set_xticks([0, 1], [x[1] for x in entries])
    axis.set_xlim(-.5, 1.5)
    axis.set_ylim(0, max(data['arms'][workload + '-' + entry]['metrics']['inter_output_tps']['max'] for entry, _ in entries) * 1.2)
    axis.set_ylabel('Inter-output token/s')
    axis.set_title(('Short prose: five samples after warmup' if workload == 'prose' else '128K counting input: one observation each'))
    axis.grid(axis='y', alpha=.25)
fig.suptitle('Complete imported TensorFold speculative path, GB10, C1, 256-output cap\nMTP6/confidence0.6 plus prompt lookup; different workloads, no causal context comparison')
for extension in ['svg', 'png']:
    fig.savefig(here / ('decode.' + extension), dpi=150)
plt.close(fig)
print('Saved decode.svg and decode.png')
