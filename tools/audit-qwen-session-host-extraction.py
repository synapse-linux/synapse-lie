#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit session host ownership without changing model/snapshot control."""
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
reference = root / '.deps/gufo-state-access-refactor-e-provider-r52-20261017'
manifest = json.loads((root / 'adapters/gufo-state/qwen-session-host-owned-edits.json').read_text())
fields = {'draft_token_': 'lie_host_.draft_token', 'hidden_base_': 'lie_host_.hidden_base',
          'stats_': 'lie_host_.statistics', 'valid_': 'lie_host_.valid'}
for edit in manifest['edits']:
    assert (reference / edit['path']).read_text() == edit['old'], edit['path']
    assert (args.source / edit['path']).read_text() == edit['new'], edit['path']
    restored = edit['new']
    for old, new in fields.items():
        restored = restored.replace(new, old)
    if edit['path'].endswith('engine.cpp'):
        for typ, var, count in [('std::int32_t', 'tokens', 'header.token_count'),
                                ('float', 'logits', 'header.vocab_size')]:
            restored = restored.replace(f'lie::session_storage::Buffer<{typ}> {var}({count});',
                                        f'std::vector<{typ}> {var}({count});')
    else:
        restored = restored.replace('#include "lie/session_storage.hpp"\n', '')
        restored = restored.replace('  using SpeculativeStats = lie_qwen_session_stats;',
            '  struct SpeculativeStats {\n    std::uint64_t cycles{0};\n    std::uint64_t drafted{0};\n    std::uint64_t accepted{0};\n  };')
        restored = restored.replace('  lie::session_storage::QwenHost lie_host_;\n  lie::session_storage::View<std::int32_t> tokens_{&lie_host_.tokens};',
                                    '  std::vector<std::int32_t> tokens_;')
        restored = restored.replace('  lie::session_storage::View<float> logits_{&lie_host_.logits};',
                                    '  std::vector<float> logits_;\n  std::int32_t draft_token_{0};')
        restored = restored.replace('  lie::session_storage::View<float> verify_logits_{&lie_host_.verify_logits};',
                                    '  std::vector<float> verify_logits_;\n  std::uint32_t hidden_base_{0};  ///< first position whose hidden row is kept')
        restored = restored.replace('  MtpLengthController draft_length_;',
                                    '  MtpLengthController draft_length_;\n  SpeculativeStats stats_;')
        restored = restored.replace('  [[nodiscard]] bool MtpEnabled() const noexcept;',
                                    '  bool valid_{true};\n  [[nodiscard]] bool MtpEnabled() const noexcept;')
    assert restored == edit['old'], ('Unaccounted session algorithm/control change', edit['path'])
name = 'adapters/gufo-state/access.hpp'
old = subprocess.check_output(['git', 'show', 'f0624ddc:' + name], cwd=root, text=True)
new = (root / name).read_text()
for before, after in fields.items():
    new = new.replace(after, before)
assert new == old, 'State codec/control or frontier publication changed'
unchanged = {}
changed = {edit['path'] for edit in manifest['edits']}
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
        prior = subprocess.check_output(['git', 'show', 'f0624ddc:' + name], cwd=root)
        assert path.read_bytes() == prior, name
        numerical[name] = hashlib.sha256(prior).hexdigest()
report = {'passed': True, 'baseline': 'f0624ddc',
          'only_session_host_storage_and_frontier_stat_field_location_changed': True,
          'snapshot_bytes_version_control_and_restore_publication_order_preserved': True,
          'numerical_sampling_MTP_and_batch_algorithms_preserved': True,
          'state_access_changed_only_field_location': True,
          'unchanged_provider_sources': unchanged, 'unchanged_HIP_and_GLM_sources': numerical,
          'outer_Model_Session_forward_owned': False,
          'GPU_execution': False, 'performance_assessed': False}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'passed': True, 'unchanged_provider_sources': len(unchanged),
                  'unchanged_HIP_and_GLM_sources': len(numerical)}))
