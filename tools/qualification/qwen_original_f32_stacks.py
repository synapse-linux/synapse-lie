# SPDX-License-Identifier: MIT
"""Prepare a private original-F32 storage control from the retained R886 source.

The source fragments are from the MIT Gufo-derived device loader in R886.
This tool changes no installed source, default, model or device. The generated
translation unit must still pass real build, GPU and model qualification.
"""
import argparse
import hashlib
import json
from pathlib import Path


PARENT_SHA256 = '655f501ea7dd689ffdc914dce2a1771b3912956adc2e79d22b1b28bb39babade'
MAX_SOURCE_BYTES = 128 * 1024
STACK_START = '  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts) {'
STACK_END = '  DeviceMixer Mixer(const HcMixer& m) {'
Q8_START = '    if (type == core::GgmlType::kQ8_0) {\n'
HALF_START = '    const std::size_t count = size / sizeof(float);\n'
Q8_MAX = '      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);\n'
OLD_COMMENT = '''  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV.
'''
NEW_COMMENT = '''  /// Private original-value control: retain F32 and Q8_0 source bytes.
  /// Every input shares `cols`. C17 phase dispatch selects the existing
  /// F32 GPU path; no half buffer or weight-narrowing conversion is queued.
'''


def digest(source):
    return hashlib.sha256(source).hexdigest()


def stack(source):
    """Extract one complete method, including its original whitespace."""
    if source.count(STACK_START) != 1 or source.count(STACK_END) != 1:
        raise ValueError('Ambiguous original stack method')
    start, end = source.index(STACK_START), source.index(STACK_END)
    if end <= start:
        raise ValueError('Invalid original stack boundaries')
    return source[start:end]


def prepare(source):
    if type(source) is not bytes or len(source) > MAX_SOURCE_BYTES:
        raise ValueError('Expected bounded retained loader source bytes')
    if digest(source) != PARENT_SHA256:
        raise ValueError('Retained R886 loader source SHA256 mismatch')
    text = source.decode('utf-8')
    original = stack(text)
    if original.count(Q8_START) != 1 or original.count(HALF_START) != 1:
        raise ValueError('Original stack preparation changed')
    prefix, rest = original.split(Q8_START)
    block, half = rest.split(HALF_START)
    if not block.endswith('    }\n') or block.count(Q8_MAX) != 1:
        raise ValueError('Original Q8 stack branch changed')
    if 'conversions.push_back({ptr, half, count});' not in half:
        raise ValueError('Missing retained F32 narrowing boundary')
    # Use exactly the already admitted raw-copy/tail path for both accepted
    # source types. Only Q8 contributes to the quantized-input staging bound.
    raw = block[:-len('    }\n')].replace(
        Q8_MAX, '      if (type == core::GgmlType::kQ8_0)\n' + '  ' + Q8_MAX)
    candidate = prefix + raw + '  }\n\n'
    if 'conversions.push_back' in candidate or 'max_half_cols =' in candidate:
        raise ValueError('Original-value control must not prepare half weights')
    if candidate.count('d.data = ptr;') != 1 or candidate.count('d.type = type;') != 1:
        raise ValueError('Missing original-value pointer/type publication')
    if text.count(OLD_COMMENT) != 1:
        raise ValueError('Retained preparation comment changed')
    output = text.replace(original, candidate, 1).replace(OLD_COMMENT, NEW_COMMENT, 1)
    # All allocation ownership, unrelated layers, HC widening and final stream
    # draining outside this single stack method remain byte-exact.
    if output.replace(candidate, original, 1).replace(NEW_COMMENT, OLD_COMMENT, 1) != text:
        raise ValueError('Unrelated loader source changed')
    return output.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.source.is_file() or args.source.is_symlink() or args.source.stat().st_size > MAX_SOURCE_BYTES:
        parser.error('A bounded regular retained source file is required')
    parent = args.source.read_bytes()
    private = prepare(parent)
    with args.output.open('xb') as target:
        target.write(private)
    print(json.dumps(dict(parent_sha256=digest(parent), private_sha256=digest(private),
                          source_prepared=True, production_default_changed=False,
                          build_or_GPU_run=False, numerical_or_quality_gate_passed=False)))


if __name__ == '__main__':
    main()
