# SPDX-License-Identifier: MIT
"""Compose paired A panels over one retained B tile from the native HC body.

This is a private numerical source adapter, not a model/default selector. The
native implementation remains byte-identical. Each edit reverses exactly; both
WMMA chains and both publication rounding boundaries come from that source.
"""
import hashlib
import json
from pathlib import Path
import sys

NATIVE_SHA256 = '0d628dc646726fff98671cef1f8e2efe2cfdf01ac7e72e69a52ddfb2e2d3fd6d'


def compose(raw):
    if hashlib.sha256(raw).hexdigest() != NATIVE_SHA256:
        raise ValueError('The retained HC-down numerical body changed')
    source = raw.decode('utf-8')
    changed = source
    edits = []

    def replace(label, before, after):
        nonlocal changed
        if changed.count(before) != 1 or after in changed:
            raise ValueError('Ambiguous HC paired-panel edit: ' + label)
        changed = changed.replace(before, after, 1)
        edits.append((label, before, after))

    replace('pair-origin',
            '  const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;',
            '  const int m0 = blockIdx.x * (2 * BM), t0 = blockIdx.y * BN;\n'
            '  const bool paired = m0 + BM < M;')
    replace('second-panel-load-bank',
            '  HcDownVector4 ra[A_IT], rb[B_IT];',
            '  HcDownVector4 ra[A_IT], rb[B_IT], paired_ra[A_IT];')
    replace('independent-two-chain-states',
            '  v8f acc[TM][TN], high[TM][TN]{};',
            '  v8f acc[2][TM][TN], high[2][TM][TN]{};')
    replace('initialize-both-states',
            '        acc[i][j][e] = 0.f;',
            '        acc[0][i][j][e] = acc[1][i][j][e] = 0.f;')

    begin = source.index('#pragma unroll 2\n    for (int kk = 0; kk < BK; kk += 16) {')
    end = source.index('#if defined(LIE_HC_DOWN_RETIRE_FINAL)', begin)
    native_mma = source[begin:end]

    def panel_mma(panel):
        return native_mma.replace('acc[i][j]', f'acc[{panel}][i][j]').replace(
            'high[i][j]', f'high[{panel}][i][j]')

    replacement = (
        '    // The second panel loads only for groups 0 and 1. Group 2 has\n'
        '    // exactly one valid 64-feature panel; no row-320 address is read.\n'
        '    if (paired) {\n'
        '#pragma unroll\n'
        '      for (int i = 0; i < A_IT; ++i)\n'
        '        paired_ra[i] = *(const HcDownVector4*)(ap[i] + BM * ldw + ks * BK);\n'
        '    }\n' + panel_mma(0) +
        '    if (paired) {\n'
        '      // All waves retire panel-0 A reads before replacing As. Bs is\n'
        '      // retained unchanged until both panels have consumed this K tile.\n'
        '      __syncthreads();\n'
        '#pragma unroll\n'
        '      for (int i = 0; i < A_IT; ++i)\n'
        '        if (al[i] >= 0)\n'
        '          *(HcDownVector4*)(As[s] + al[i]) = paired_ra[i];\n'
        '      __syncthreads();\n' + panel_mma(1) + '    }\n')
    replace('retained-B-two-panel-WMMA', native_mma, replacement)
    begin = source.index('  // lane holds output column')
    native_output = source[begin:]
    def panel_output(panel):
        value = native_output.replace('acc[i][j]', f'acc[{panel}][i][j]').replace(
            'high[i][j]', f'high[{panel}][i][j]')
        if panel:
            value = value.replace('m0 + wm * WTM', 'm0 + BM + wm * WTM')
        return value
    replace('unchanged-per-panel-epilogues', native_output,
            '  {\n' + panel_output(0) + '  }\n  if (paired) {\n' + panel_output(1) + '  }\n')
    inverse = changed
    for label, before, after in reversed(edits):
        if inverse.count(after) != 1:
            raise ValueError('Ambiguous inverse HC paired-panel edit: ' + label)
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('HC paired-panel composition does not reverse exactly')
    proof = dict(schema='lie.hc-down-panel-pair-composition.v1',
                 native_sha256=NATIVE_SHA256,
                 candidate_sha256=hashlib.sha256(changed.encode()).hexdigest(),
                 edits=[label for label, _, _ in edits],
                 inverse_native_exact=True,
                 retained_K16_chains_per_panel=2,
                 native_BK=256, native_BN=32, panels_per_group=[2, 2, 1],
                 original_F32_and_F16_publications=True,
                 native_source_changed=False, GPU_compiled=False, GPU_used=False)
    return changed.encode('utf-8'), proof


if __name__ == '__main__':
    source, target = map(Path, sys.argv[1:])
    body, proof = compose(source.read_bytes())
    target.write_bytes(body)
    target.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
