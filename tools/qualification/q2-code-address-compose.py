# SPDX-License-Identifier: MIT
"""Reuse the complete Q2 fixture, adding identity and existing edge checks only."""
import argparse
from pathlib import Path


def compose(source, role):
    assert role in ('global32', 'buffer128')
    symbol = 'RoutedQ2CodeGlobal32Kernel' if role == 'global32' else 'RoutedQ2CodeBuffer128Kernel'
    edits = [('LIE_Q2_CANDIDATE_CODE_REUSE', 'LIE_Q2_CANDIDATE_CODE_ADDRESS'),
        ('RoutedQ2CodeReuseKernel', symbol),
        ('lie_hip_qwen_routed_code_reuse', 'lie_hip_qwen_routed_q2_code_' + role),
        ('q2-code-reuse', 'q2-code-' + role)]
    for old, new in edits:
        assert old in source
        source = source.replace(old, new)
    edge = '#if defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE)'
    assert source.count(edge) == 3
    source = source.replace(edge, '#if defined(LIE_Q2_CANDIDATE_CODE_ADDRESS) || ' + edge[4:])
    if role == 'buffer128':
        assert source.count('lie_hip_qwen_routed(') == 2
        source = source.replace('lie_hip_qwen_routed(', 'lie_hip_qwen_routed_q2_code_global32(')
        source = source.replace('RoutedQ2HalfStorageKernel', 'RoutedQ2CodeGlobal32Kernel')
    return '#include "lie/hip_qwen_q2_code_address.h"\n' + source


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--role', choices=('global32','buffer128'), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(compose(a.source.read_text(), a.role))
