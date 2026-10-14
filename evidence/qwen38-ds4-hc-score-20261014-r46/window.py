#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded original-model shared-core cohort qualification on dedicated .158."""
import importlib.util
from pathlib import Path
root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
source = root / 'capsules/qwen38-ds4-hc-score-20261014-r46'
build = root / 'builds/qwen38-ds4-integration-20261014-r17'
output = root / 'evidence/qwen38-ds4-hc-score-20261014-r46/window'
model = Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')
assert (model.stat().st_dev, model.stat().st_ino, model.stat().st_size) == (66306, 34742053, 147207127040)
spec = importlib.util.spec_from_file_location('spark_container', source / 'tools/spark-container.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.IMAGE = 'sha256:01359afa954045ab56e4f9d296d2ba70bcbba26d7193ee921e62985917358d5f'
raise SystemExit(runner.run(root, source, output, ['bash', '/evidence/check.sh'],
    mounts=[(str(source), '/src', False), (str(build), '/build', True),
            (str(model), '/model.gguf', False), (str(output), '/evidence', True)],
    env={}, gpu=True, budget_mib=110000, timeout=1800,
    thermal_profile='fan-controller-firmware-margin-v1'))
