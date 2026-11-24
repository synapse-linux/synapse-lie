# SPDX-License-Identifier: MIT
"""Bind the retained complete SSM qualifier to two separately built images.

Only entry/symbol/schema coordinates change. Numerical arrays, FP64 witnesses,
conditioning, event scope and dependency/argument checks remain shared source.
Generated files belong to a private build/stage, never the normal executor.
"""
import ast
import hashlib
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
SCHEMA = 'synapse-lie.ssm-cu-mode-component.v1'
OLD_SCHEMA = 'synapse-lie.ssm-grid4-fixed-component.v1'


def rewrite(raw, edits):
    text = raw.decode()
    for old, new, count in edits:
        if text.count(old) != count or new in text:
            raise ValueError('SSM qualification anchor changed: ' + old)
        text = text.replace(old, new)
    reverse = text
    for old, new, count in reversed(edits):
        if reverse.count(new) != count:
            raise ValueError('SSM reverse coordinate is ambiguous: ' + new)
        reverse = reverse.replace(new, old)
    if reverse.encode() != raw:
        raise ValueError('SSM qualification reverse projection differs')
    return text.encode()


def fixture(raw):
    return rewrite(raw, [
        ('#if defined(LIE_SSM_GRID8_COMPARISON)',
         '#if defined(LIE_SSM_CU_MODE_COMPARISON)\n'
         '#include "ssm-cu-mode-probe.h"\n'
         '#define LIE_SSM_FIXED_ROWS_ENTRY lie_qualify_ssm_cu_mode\n'
         '#define LIE_SSM_FIXED_ROWS_FIELD "cu_mode"\n'
         '#define LIE_SSM_FIXED_ROWS_OPERATOR "ssm-cu-mode"\n'
         '#elif defined(LIE_SSM_GRID8_COMPARISON)', 1),
        ('{LIE_SCM_CANDIDATE_SYMBOL,LIE_SCM_BOUNDARY_SYMBOL}};',
         '{LIE_SCM_CANDIDATE_SYMBOL,LIE_SCM_CANDIDATE_BOUNDARY_SYMBOL}};', 1),
        ('\\\"boundary\\\":\\\"%s\\\",\\\"%s\\\":[',
         '\\\"boundary\\\":\\\"%s\\\",\\\"candidate_boundary\\\":\\\"%s\\\",\\\"%s\\\":[', 1),
        ('names[0][0],names[1][0],names[0][1],timed?',
         'names[0][0],names[1][0],names[0][1],names[1][1],timed?', 1),
    ])


def array_reader(raw):
    return rewrite(raw, [
        (OLD_SCHEMA, SCHEMA, 3),
        ('grid4_fixed', 'cu_mode', 2),
        ("{key,'native','candidate','boundary',field,'rows'}",
         "{key,'native','candidate','boundary','candidate_boundary',field,'rows'}", 1),
        ("record['boundary']==symbols['boundary']",
         "record['boundary']==symbols['boundary'] and record['candidate_boundary']==symbols['candidate_boundary']", 1),
        ("symbols['boundary'if stage else'candidate'if arm else'parent']",
         "symbols[('candidate_boundary'if arm else'boundary')if stage else'candidate'if arm else'parent']", 1),
        ("{'parent','candidate','boundary'}",
         "{'parent','candidate','boundary','candidate_boundary'}", 1),
        ('len(set(symbols.values()))==3', 'len(set(symbols.values()))==4', 1),
    ])


def image_reader(raw):
    return rewrite(raw, [
        (OLD_SCHEMA, SCHEMA, 1),
        ("result['parent']['expected_sha256']==result['candidate']['expected_sha256']",
         "result['parent']['expected_sha256']!=result['candidate']['expected_sha256']", 1),
    ])


def review(raw):
    return rewrite(raw, [
        (OLD_SCHEMA, SCHEMA, 1),
        ("{'parent', 'candidate', 'boundary'}",
         "{'parent', 'candidate', 'boundary', 'candidate_boundary'}", 1),
        ('DenseF16SsmGrid4FixedKernelILi256', 'DenseF16SsmCuModeKernelILi256', 1),
        ('DenseF16SsmLdsColourKernelILi256', 'DenseF16SsmGrid4FixedKernelILi256', 1),
        ("assert 'SsmConvBoundaryKernel' in symbols['boundary']",
         "assert 'SsmConvBoundaryKernel' in symbols['boundary']\n"
         "    assert 'SsmCuModeBoundaryKernel' in symbols['candidate_boundary']\n"
         "    assert len(set(symbols.values())) == 4", 1),
    ])


def compose(inputs):
    transforms = {
        'ssm-wave16-gpu.cpp': fixture,
        'review-ssm-wave16.py': array_reader,
        'review-ssm-register-b.py': image_reader,
        'review-ssm-grid4-fixed.py': review,
    }
    if set(inputs) != set(transforms):
        raise ValueError('Incomplete SSM qualification source set')
    files = {name: fn(inputs[name]) for name, fn in transforms.items()}
    files['ssm-cu-mode-gpu.cpp'] = files.pop('ssm-wave16-gpu.cpp')
    files['review-ssm-cu-mode.py'] = files.pop('review-ssm-grid4-fixed.py')
    before = {n.name: ast.dump(n) for n in ast.parse(inputs['review-ssm-wave16.py']).body
              if isinstance(n, ast.FunctionDef)}
    after = {n.name: ast.dump(n) for n in ast.parse(files['review-ssm-wave16.py']).body
             if isinstance(n, ast.FunctionDef)}
    unchanged = ['header_check', 'required_store_check', 'chunk_check', 'pair_check',
                 'witness_check', 'timing_check', 'conditioning_check', 'compact_spans',
                 'compact_edges']
    for name in unchanged:
        if before[name] != after[name]:
            raise ValueError('SSM numerical/timing/ownership oracle changed: ' + name)
    digest = lambda b: hashlib.sha256(b).hexdigest()
    return files, dict(
        passed=True, source_sha256={name: digest(raw) for name, raw in inputs.items()},
        generated_sha256={name: digest(raw) for name, raw in files.items()},
        unchanged_oracle_AST=unchanged, reverse_projection_exact=True,
        native_entry='lie_hip_qwen_f16_ssm', candidate_entry='lie_qualify_ssm_cu_mode',
        distinct_projection_and_boundary_symbols_required=True,
        distinct_complete_loaded_images_required=True,
        numerical_values_or_event_scope_changed=False,
        HIP_compiled=False, GPU_tested=False, performance_measured=False)


def inputs():
    return {name: (Q / name).read_bytes() for name in [
        'ssm-wave16-gpu.cpp', 'review-ssm-wave16.py', 'review-ssm-register-b.py',
        'review-ssm-grid4-fixed.py']}


if __name__ == '__main__':
    import sys
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    files, proof = compose(inputs())
    for name, raw in files.items():
        (output / name).write_bytes(raw)
    (output / 'qualification-composition.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(dict(passed=True, generated_files=len(files), GPU_tested=False)))
