#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit Reset/Sync/Evaluate control extraction and untouched numerical source."""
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
reference = root / '.deps/gufo-state-access-refactor-e-provider-r54-20261017'
manifest = json.loads((root / 'adapters/gufo-state/qwen-session-control-owned-edits.json').read_text())
def function(source, signature):
    start = source.index(signature)
    at = source.index('{', start) + 1
    depth = 1
    while depth:
        depth += (source[at] == '{') - (source[at] == '}')
        at += 1
    return source[start:at]
for edit in manifest['edits']:
    assert (reference / edit['path']).read_text() == edit['old'], edit['path']
    assert (args.source / edit['path']).read_text() == edit['new'], edit['path']
    old, new = edit['old'], edit['new']
    if edit['path'].endswith('engine.hpp'):
        restored = new.replace('  struct LieControl;',
            '  bool Feed(std::span<const std::int32_t> tokens, std::string* error_msg,\n            bool prefill = false);')
    else:
        bridge = function(new, 'struct Session::LieControl') + ';\n\n'
        restored = new.replace(bridge, '', 1)
        restored = restored.replace('#include "lie/qwen_session_control.h"\n#include <exception>\n', '', 1)
        for signature in ['void Session::Reset()', 'bool Session::Sync(', 'bool Session::Evaluate(']:
            restored = restored.replace(function(restored, signature), function(old, signature), 1)
        position = old.index('bool Session::Feed(')
        assert restored[:position] == old[:position]
        restored = restored[:position] + function(old, 'bool Session::Feed(') + restored[position:]
        assert 'c.owner->DraftCatchUp(token,false,c.detail)' in bridge
        assert 'std::span<const std::int32_t>(tokens,count),1,logits' in bridge
        assert 'prefill?rocm::Executor::ForwardMode::kPrefill:rocm::Executor::ForwardMode::kDecode' in bridge
        assert 'std::current_exception()' in bridge and 'std::rethrow_exception(exception)' in bridge
    assert restored == old, ('Unaccounted engine control/numerical change', edit['path'])
unchanged = {}
changed = {edit['path'] for edit in manifest['edits']}
for prior in sorted((reference / 'src').rglob('*')):
    if not prior.is_file():
        continue
    name = str(prior.relative_to(reference))
    if name in changed:
        continue
    path = args.source / name
    assert path.read_bytes() == prior.read_bytes(), name
    unchanged[name] = hashlib.sha256(path.read_bytes()).hexdigest()
numerical = {}
for folder in ['kernels/hip', 'src/models/glm53']:
    for path in sorted((root / folder).rglob('*')):
        if not path.is_file():
            continue
        name = str(path.relative_to(root))
        prior = subprocess.check_output(['git', 'show', 'a7ccd9fa:' + name], cwd=root)
        assert path.read_bytes() == prior, name
        numerical[name] = hashlib.sha256(prior).hexdigest()
executor_header = (reference / 'src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_text()
for getter in ['return mtp_enabled_;', 'return max_context_;',
               'return options_.max_batch;', 'return options_.max_speculative;']:
    assert getter in executor_header, getter
native_session = (reference / 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp').read_text()
assert 'mtp_enabled_' not in function(native_session, 'void Session::Reset()')
state = root / 'adapters/gufo-state/access.hpp'
assert state.read_bytes() == subprocess.check_output(['git', 'show', 'a7ccd9fa:adapters/gufo-state/access.hpp'], cwd=root)
report = {'passed': True, 'baseline': 'a7ccd9fa',
          'only_Reset_Sync_Evaluate_Feed_replaced_and_private_binding_added': True,
          'batch_decode_sampling_snapshot_model_lifecycle_bodies_preserved': True,
          'selected_forward_rows_phase_and_MTP_catchup_arguments_preserved': True,
          'stable_metadata_getters_preserved_and_reset_keeps_MTP_mode': True,
          'state_access_unchanged': True, 'leaf_exceptions_captured_and_rethrown_outside_C': True,
          'unchanged_provider_sources': unchanged, 'unchanged_HIP_and_GLM_sources': numerical,
          'outer_Model_decode_batch_and_complete_session_owned': False,
          'GPU_execution': False, 'performance_assessed': False}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'passed': True, 'unchanged_provider_sources': len(unchanged),
                  'unchanged_HIP_and_GLM_sources': len(numerical)}))
