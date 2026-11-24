#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only lossless exponent-packing experiment; not a GPU storage format.

Blocks retain matrix order. Two header bytes hold the minimum biased exponent
and delta width. Per-value sign/fraction bytes precede little-endian packed
exponent deltas. Seven fraction bits are allowed only when the original F32
low 16 bits are all zero; otherwise this narrow representation must refuse.
All 23 fraction bits also have a reference codec. No floating arithmetic is
used for reconstruction, including zeros, subnormals and NaN payloads.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

BLOCK_SIZES = (32, 128, 256)
WIDTHS = np.array([i.bit_length() for i in range(256)], dtype=np.uint8)


def fields(words, fraction_bits):
    if fraction_bits not in (7, 23):
        raise ValueError('Only exact 7-bit or full 23-bit fraction storage is defined')
    words = np.asarray(words, dtype='<u4')
    shift = 23 - fraction_bits
    if np.any(words & ((1 << shift) - 1)):
        raise ValueError('Fraction truncation would change original F32 bits')
    exponents = (words >> 23) & 255
    sign_fraction = ((words >> 31) << fraction_bits) | ((words & 0x7fffff) >> shift)
    return exponents, sign_fraction


def encode_block(words, fraction_bits=23):
    """Small scalar reference, independent of the vectorized measurement."""
    words = [int(word) for word in words]
    if not 1 <= len(words) <= 256 or any(not 0 <= w <= 0xffffffff for w in words):
        raise ValueError('Expected 1..256 unsigned F32 words')
    if fraction_bits not in (7, 23):
        raise ValueError('Unsupported fraction width')
    shift = 23 - fraction_bits
    if any(w & ((1 << shift) - 1) for w in words):
        raise ValueError('Fraction truncation would change original F32 bits')
    exponents = [(word >> 23) & 255 for word in words]
    base = min(exponents)
    width = (max(exponents) - base).bit_length()
    lane_bytes = (1 + fraction_bits) // 8
    payload = bytearray([base, width])
    for word in words:
        sf = ((word >> 31) << fraction_bits) | ((word & 0x7fffff) >> shift)
        payload.extend(sf.to_bytes(lane_bytes, 'little'))
    deltas = sum((exp - base) << (i * width) for i, exp in enumerate(exponents))
    payload.extend(deltas.to_bytes((len(words) * width + 7) // 8, 'little'))
    return bytes(payload)


def decode_block(payload, count, fraction_bits=23):
    if fraction_bits not in (7, 23) or not 1 <= count <= 256 or len(payload) < 2:
        raise ValueError('Invalid block descriptor')
    base, width = payload[:2]
    lane_bytes = (1 + fraction_bits) // 8
    if width > 8 or len(payload) != 2 + count * lane_bytes + (count * width + 7) // 8:
        raise ValueError('Invalid exponent payload length or width')
    packed = int.from_bytes(payload[2 + count * lane_bytes:], 'little')
    if packed >> (count * width):
        raise ValueError('Nonzero exponent padding')
    result = []
    for i in range(count):
        sf = int.from_bytes(payload[2 + i * lane_bytes:2 + (i + 1) * lane_bytes], 'little')
        exponent = base + ((packed >> (i * width)) & ((1 << width) - 1))
        if exponent > 255:
            raise ValueError('Exponent overflow')
        result.append(((sf >> fraction_bits) << 31) | (exponent << 23) |
                      ((sf & ((1 << fraction_bits) - 1)) << (23 - fraction_bits)))
    return result


def packed_groups(words, block_size, fraction_bits=7):
    """Actual packed bytes, bucketed by width with original block indices."""
    words = np.asarray(words, dtype='<u4')
    if words.ndim != 1 or block_size not in BLOCK_SIZES or not len(words) or len(words) % block_size:
        raise ValueError('Expected complete, contiguous fixed-size blocks')
    blocks = words.reshape(-1, block_size)
    exponents, sf = fields(blocks, fraction_bits)
    base = exponents.min(axis=1)
    widths = WIDTHS[exponents.max(axis=1) - base]
    lane_bytes = (1 + fraction_bits) // 8
    for width in np.unique(widths):
        width = int(width)
        indices = np.flatnonzero(widths == width)
        fractions = sf[indices].astype('<u4').view('u1').reshape(-1, block_size, 4)
        fractions = fractions[:, :, :lane_bytes].reshape(len(indices), -1)
        deltas = exponents[indices] - base[indices, None]
        if width:
            bits = ((deltas[:, :, None] >> np.arange(width, dtype=np.uint32)) & 1)
            packed = np.packbits(bits.reshape(len(indices), -1), axis=1, bitorder='little')
        else:
            packed = np.zeros((len(indices), 0), dtype=np.uint8)
        headers = np.column_stack((base[indices], np.full(len(indices), width))).astype(np.uint8)
        yield indices, np.concatenate((headers, fractions, packed), axis=1)


def decode_group(encoded, count, fraction_bits=7):
    """Vectorized decoder checks actual header, fraction and packed byte arrays."""
    if fraction_bits not in (7, 23) or count not in BLOCK_SIZES:
        raise ValueError('Invalid group descriptor')
    if encoded.ndim != 2 or not len(encoded) or encoded.shape[1] < 2:
        raise ValueError('Empty or invalid encoded group')
    width = int(encoded[0, 1])
    lane_bytes = (1 + fraction_bits) // 8
    if width > 8 or np.any(encoded[:, 1] != width) or encoded.shape[1] != 2 + count * lane_bytes + count * width // 8:
        raise ValueError('Invalid exponent group length or width')
    raw_sf = encoded[:, 2:2 + count * lane_bytes].reshape(-1, count, lane_bytes)
    sf = np.zeros((len(encoded), count), dtype=np.uint32)
    for byte in range(lane_bytes):
        sf |= raw_sf[:, :, byte].astype(np.uint32) << (8 * byte)
    delta = np.zeros_like(sf)
    if width:
        bits = np.unpackbits(encoded[:, 2 + count * lane_bytes:], axis=1, bitorder='little')
        bits = bits.reshape(len(encoded), count, width)
        for bit in range(width):
            delta |= bits[:, :, bit].astype(np.uint32) << bit
    exponents = delta + encoded[:, 0, None].astype(np.uint32)
    if np.any(exponents > 255):
        raise ValueError('Exponent overflow')
    return ((sf >> fraction_bits) << 31) | (exponents << 23) | ((sf & ((1 << fraction_bits) - 1)) << (23 - fraction_bits))


class ExponentAudit:
    def __init__(self):
        self.tensors = {}

    def __call__(self, tensor, raw, consumed):
        row = self.tensors.setdefault(tensor['name'], {
            'name': tensor['name'], 'role': tensor['role'], 'elements': 0,
            'exponent_histogram': [0] * 256, 'blocks': {str(n): {
                'blocks': 0, 'packed_bytes': 0, 'aligned16_bytes': 0,
                'delta_width_histogram': [0] * 9, 'roundtrip_mismatched_words': 0,
            } for n in BLOCK_SIZES}})
        if consumed != row['elements'] * 4 or len(raw) % (4 * max(BLOCK_SIZES)):
            raise ValueError('Unexpected payload order or incomplete block')
        words = np.frombuffer(raw, dtype='<u4')
        exponents, _ = fields(words, 7)  # Refuse any silently dropped fraction.
        row['elements'] += len(words)
        histogram = np.bincount(exponents, minlength=256)
        row['exponent_histogram'] = [a + int(b) for a, b in zip(row['exponent_histogram'], histogram)]
        for n in BLOCK_SIZES:
            stats = row['blocks'][str(n)]
            for indices, encoded in packed_groups(words, n):
                decoded = decode_group(encoded, n)
                mismatches = int(np.count_nonzero(decoded != words.reshape(-1, n)[indices]))
                if mismatches:
                    raise ValueError('Packed CPU reconstruction differs from original words')
                width, length = int(encoded[0, 1]), encoded.shape[1]
                stats['delta_width_histogram'][width] += len(indices)
                stats['blocks'] += len(indices)
                stats['packed_bytes'] += encoded.size
                stats['aligned16_bytes'] += len(indices) * ((length + 15) // 16) * 16

    def report(self):
        tensors = list(self.tensors.values())
        totals = {'elements': sum(t['elements'] for t in tensors), 'exponent_histogram': [0] * 256, 'blocks': {}}
        for t in tensors:
            for i, count in enumerate(t['exponent_histogram']):
                totals['exponent_histogram'][i] += count
            for n, s in t['blocks'].items():
                # Proposed layout accounting, not an actual GPU allocation:
                # uint32 block offsets plus sentinel; 16-byte tensor descriptor.
                s['offset_table_bytes'] = 4 * (s['blocks'] + 1)
                s['tensor_descriptor_bytes'] = 16
                s['addressable_bytes'] = s['packed_bytes'] + s['offset_table_bytes'] + 16
                s['aligned16_addressable_bytes'] = s['aligned16_bytes'] + s['offset_table_bytes'] + 16
                total = totals['blocks'].setdefault(n, {})
                for k, v in s.items():
                    if isinstance(v, list):
                        total[k] = [a + b for a, b in zip(total.get(k, [0] * len(v)), v)]
                    else:
                        total[k] = total.get(k, 0) + int(v)
        return {'schema': 'synapse-lie.exact-exponent-packing.v1', 'totals': totals, 'tensors': tensors,
                'matrix_order_preserved': True, 'fraction_bits_retained': 7,
                'eligibility': 'Every original F32 low 16 bits must be zero; no rounding or truncation is permitted.',
                'reconstruction': 'Integer reconstruction of original F32 bits; no arithmetic precision, reduction, or activation change.',
                'GPU_access': False, 'GPU_codec_implemented': False,
                'GPU_latency_measured': False, 'model_quality_assessed': False}


def run_audit(plan, catalog_reader, precision_audit):
    if plan.get('exponent_packing_block_sizes') != list(BLOCK_SIZES):
        raise ValueError('Frozen exponent audit scope differs')
    observer = ExponentAudit()
    original = precision_audit(plan, catalog_reader, observer)
    packed = observer.report()
    if packed['totals']['elements'] != original['totals']['elements']:
        raise ValueError('Packing and original precision censuses differ')
    return {'original_precision': original, 'exponent_packing': packed}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--catalog-reader', type=Path, required=True)
    parser.add_argument('--precision-auditor', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_audit(json.loads(args.plan.read_text()),
                              runpy.run_path(str(args.catalog_reader))['catalog'],
                              runpy.run_path(str(args.precision_auditor))['audit']), indent=2, allow_nan=False))
