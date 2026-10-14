#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot retained 128K measurements and whole-process thermal observations."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = json.loads((here / 'measurements.json').read_text())
labels = [('python-direct', 'Direct Python'), ('c17-embedded', 'C17 entry')]
colors = ['#1c70b3', '#cf6021']
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for axis, key, title in zip(axes, ['prefill_to_sample_tps', 'inter_output_tps'],
                            ['Prefill to first output', 'Decode: 31 inter-output intervals']):
    values = [data['arms'][arm]['measurement'][key] for arm, _ in labels]
    axis.bar([0, 1], values, color=colors, width=.5)
    for index, value in enumerate(values):
        axis.annotate(f'{value:.2f}', (index, value), xytext=(0, 8), textcoords='offset points', ha='center')
    axis.set_xticks([0, 1], [label for _, label in labels])
    axis.set_ylim(0, max(values) * 1.18)
    axis.set_ylabel('token/s')
    axis.set_title(title)
    axis.grid(axis='y', alpha=.25)
fig.suptitle('Complete TensorFold path on GB10: 128K input, C1, greedy AR\nOne observation per entry; unchanged upstream engine')
for extension in ['svg', 'png']:
    fig.savefig(here / ('benchmark.' + extension), dpi=150)
plt.close(fig)

with (here / 'telemetry.csv').open(newline='') as source:
    telemetry = list(csv.DictReader(source))
fig, axes = plt.subplots(2, 2, figsize=(11, 6), constrained_layout=True, sharex='col')
for column, (arm, label) in enumerate(labels):
    rows = [x for x in telemetry if x['arm'] == arm]
    times = [float(x['elapsed_s']) for x in rows]
    for key, name in [('gpu_c', 'GPU'), ('acpi_max_c', 'Hottest ACPI zone')]:
        axes[0, column].plot(times, [float(x[key]) for x in rows], label=name)
    axes[0, column].axhline(94.8, color='#b33b3b', linestyle='--', label='ACPI experimental guard')
    axes[0, column].set_title(label)
    axes[0, column].set_ylabel('Degrees C')
    axes[0, column].legend(fontsize=8)
    axes[1, column].step(times, [int(x['fan_level']) for x in rows], where='post', color=colors[column])
    axes[1, column].set_ylim(0, 13)
    axes[1, column].set_yticks([0, 3, 6, 9, 12])
    axes[1, column].set_ylabel('Fan power /12')
    axes[1, column].set_xlabel('Seconds from supervisor admission')
for axis in axes.flat:
    axis.grid(alpha=.25)
fig.suptitle('Read-only telemetry: startup, 128K generation and process retirement\n12/12 continues inference with a 0.5-second polling target')
for extension in ['svg', 'png']:
    fig.savefig(here / ('thermal.' + extension), dpi=150)
plt.close(fig)
print('Saved benchmark and thermal charts (SVG/PNG)')
