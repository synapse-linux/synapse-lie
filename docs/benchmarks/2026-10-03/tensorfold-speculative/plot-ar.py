#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = json.loads((here / 'ar-controls.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for axis, workload in zip(axes, ['prose', '128k']):
    for index, mode in enumerate(['ar', 'speculative']):
        metric = data['summaries'][workload]['modes'][mode]['inter_output_tps']
        center, values = metric['median'], metric['samples']
        axis.errorbar(index, center, yerr=[[center - min(values)], [max(values) - center]],
                      fmt='o', capsize=7, color=['#1c70b3', '#cf6021'][index])
        axis.scatter([index + .025 * (j - (len(values) - 1) / 2) for j in range(len(values))], values,
                     color=['#1c70b3', '#cf6021'][index], marker='.', alpha=.7)
        axis.annotate(f'{center:.2f}', (index, max(values)), xytext=(0, 12), textcoords='offset points', ha='center')
    axis.set_xticks([0, 1], ['AR', 'MTP + prompt lookup'])
    axis.set_xlim(-.5, 1.5)
    axis.set_ylim(0, data['summaries'][workload]['modes']['speculative']['inter_output_tps']['median'] * 1.2)
    axis.set_ylabel('Inter-output token/s')
    axis.set_title('64-token prose: median of five' if workload == 'prose' else '128K counting: one observation per mode')
    axis.grid(axis='y', alpha=.25)
fig.suptitle('Same imported engine, C17 entry, C1, 256 outputs, full IDs equal\nModes in separate serial windows; different workloads, no causal context comparison')
for extension in ['svg', 'png']:
    fig.savefig(here / ('ar-vs-speculative.' + extension), dpi=150)
plt.close(fig)
print('Saved ar-vs-speculative.svg and ar-vs-speculative.png')
