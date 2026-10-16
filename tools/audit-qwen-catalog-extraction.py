#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the selected cold-loader catalogue extraction and untouched kernels."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
reference = root / '.deps/gufo-state-access-refactor-e-provider-r51-20261016'
manifest = json.loads((root / 'adapters/gufo-state/qwen-catalog-owned-edits.json').read_text())
changed = {edit['path'] for edit in manifest['edits']}
for edit in manifest['edits']:
    assert (reference / edit['path']).read_text() == edit['old'], edit['path']
    assert (args.source / edit['path']).read_text() == edit['new'], edit['path']
    if edit['path'].endswith('engine.cpp'):
        assert edit['old'].replace(
            'm->weights_->config.context_length = std::max(c.context_length, options.max_context);',
            'm->weights_->LieGrowContext(options.max_context);') == edit['new']
    if edit['path'].endswith('gguf_reader.hpp'):
        assert edit['new'].replace(
            '  const lie_gguf_reader* LieNative() const noexcept {return lie_reader_;}\n',
            '') == edit['old']
unchanged = {}
for prior in sorted((reference / 'src').rglob('*')):
    if not prior.is_file():
        continue
    name = str(prior.relative_to(reference))
    if name in changed:
        continue
    current = args.source / name
    assert current.read_bytes() == prior.read_bytes(), name
    unchanged[name] = hashlib.sha256(current.read_bytes()).hexdigest()
numerical = {}
for folder in ['kernels/hip', 'src/models/glm53']:
    for path in sorted((root / folder).rglob('*')):
        if not path.is_file():
            continue
        name = str(path.relative_to(root))
        prior = subprocess.check_output(['git', 'show', '360ae461:' + name], cwd=root)
        assert path.read_bytes() == prior, name
        numerical[name] = hashlib.sha256(prior).hexdigest()
report = {
    'passed': True, 'baseline': '360ae461',
    'changed_selected_paths': sorted(changed),
    'engine_change_is_only_cold_loader_context_growth': True,
    'unchanged_provider_sources': unchanged,
    'unchanged_HIP_and_GLM_sources': numerical,
    'outer_model_session_owned': False,
    'CPP_layer_projection_cost_measured': False,
    'GPU_execution': False, 'performance_assessed': False,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'passed': True, 'unchanged_provider_sources': len(unchanged),
                  'unchanged_HIP_and_GLM_sources': len(numerical)}))
