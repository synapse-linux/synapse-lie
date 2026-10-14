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
labels = [('python-direct', 'Direct Python'), ('c17-embedded', 'C17 entry')]
for axis, key, title in zip(axes, ['prefill_to_sample_tps', 'inter_output_tps'], ['Prefill to first output', 'Decode: 31 inter-output intervals']):
    for index, (arm, label) in enumerate(labels):
        metric = data['arms'][arm]['metrics'][key]
        center = metric['median']
        axis.errorbar(index, center, yerr=[[center - metric['min']], [metric['max'] - center]],
                      fmt='o', capsize=7, color=['#1c70b3', '#cf6021'][index], label='Median and observed range' if index == 0 else None)
        axis.scatter([index + (j - 2) * .035 for j in range(5)], metric['samples'],
                     color=['#1c70b3', '#cf6021'][index], alpha=.7, marker='.', s=50)
        axis.annotate(f'{center:.2f}', (index, metric['max']), xytext=(0, 10), textcoords='offset points', ha='center')
    axis.set_xticks([0, 1], [x[1] for x in labels])
    axis.set_xlim(-.5, 1.5)
    axis.margins(y=.2)
    axis.set_ylabel('token/s')
    axis.set_title(title)
    axis.grid(axis='y', alpha=.25)
fig.suptitle('Complete TensorFold path on GB10: 8K input, C1, greedy AR\nSame upstream engine; one warmup excluded, five measured trials each')
for extension in ['svg', 'png']:
    fig.savefig(here / ('benchmark.' + extension), dpi=150)
plt.close(fig)
print('Saved benchmark.svg and benchmark.png')
