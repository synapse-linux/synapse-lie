#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded read-only audit of original Qwen F32 stack representability in F16.

This CPU audit does not execute a GPU cast or establish model quality. The
existing GGUF catalog reader is supplied explicitly; no model file is written.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import signal
import stat
import time

import numpy as np

SCHEMA = 'synapse-lie.qwen-f32-stack-audit.v2'
PAYLOAD_BYTES = 287_539_200
CHUNK_BYTES = 512 * 1024
ROLES = {
    'ffn_gate_inp': ([2560, 512], 48),
    'ffn_gate_inp_shexp': ([2560], 48),
    'ssm_alpha': ([2560, 48], 36),
    'ssm_beta': ([2560, 48], 36),
}
NAME = re.compile(r'^blk\.(\d+)\.(ffn_gate_inp|ffn_gate_inp_shexp|ssm_alpha|ssm_beta)\.weight$')
IDENTITY_FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_atime_ns')


def identity(s):
    return {k: getattr(s, k) for k in IDENTITY_FIELDS}


def exact_f16_finite_mask(bits):
    """Independent IEEE bit condition, without a floating-point cast."""
    magnitude = bits & np.uint32(0x7fffffff)
    exponent = (bits >> 23) & np.uint32(255)
    fraction = bits & np.uint32(0x7fffff)
    exact = magnitude == 0
    normal = (exponent >= 113) & (exponent <= 142)
    exact |= normal & ((fraction & np.uint32(8191)) == 0)
    subnormal = (exponent >= 103) & (exponent <= 112)
    shifts = np.uint32(126) - exponent[subnormal]
    masks = (np.left_shift(np.uint32(1), shifts) - np.uint32(1))
    exact[subnormal] |= (((fraction[subnormal] | np.uint32(0x800000)) & masks) == 0)
    return exact


def inspect_chunk(raw):
    if not raw or len(raw) % 4:
        raise ValueError('Expected a nonempty complete F32 payload chunk')
    x = np.frombuffer(raw, dtype='<f4')
    bits = x.view('<u4')
    finite = np.isfinite(x)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        half = x.astype('<f2')
        back = half.astype('<f4')
    half_bits = half.view('<u2')
    changed = bits != back.view('<u4')
    exact = exact_f16_finite_mask(bits)
    if not np.array_equal(exact[finite], (~changed)[finite]):
        raise ValueError('CPU cast disagrees with the independent representability oracle')
    finite_pair = finite & np.isfinite(back)
    difference = back[finite_pair].astype(np.float64) - x[finite_pair].astype(np.float64)
    absolute = np.abs(difference)
    original_abs = np.abs(x[finite_pair].astype(np.float64))
    relative = np.divide(absolute, original_abs, out=np.zeros_like(absolute), where=original_abs != 0)
    indices = np.flatnonzero(changed & finite)[:4]
    counts = {
        'elements': x.size, 'nonfinite_inputs': np.count_nonzero(~finite),
        'finite_changed': np.count_nonzero(changed & finite),
        'finite_exact': np.count_nonzero(exact & finite),
        'bf16_finite_exact': np.count_nonzero(finite & ((bits & 0xffff) == 0)),
        'bf16_finite_changed': np.count_nonzero(finite & ((bits & 0xffff) != 0)),
        'overflow_to_infinity': np.count_nonzero(finite & np.isinf(back)),
        'nonzero_to_zero': np.count_nonzero(finite & (x != 0) & (back == 0)),
        'half_subnormals': np.count_nonzero(((half_bits & 0x7c00) == 0) & ((half_bits & 0x03ff) != 0)),
        'float_subnormals': np.count_nonzero(((bits & 0x7f800000) == 0) & ((bits & 0x007fffff) != 0)),
        'input_zeros': np.count_nonzero(x == 0),
    }
    return {
        **{k: int(v) for k, v in counts.items()},
        'min_abs_nonzero_input': float(np.min(np.abs(x[finite & (x != 0)]), initial=np.inf)) if np.any(finite & (x != 0)) else None,
        'max_abs_input': float(np.max(np.abs(x[finite]), initial=0.0)),
        'max_abs_error_finite_pairs': float(absolute.max(initial=0.0)),
        'max_relative_error_finite_pairs': float(relative.max(initial=0.0)),
        'squared_error_sum_finite_pairs': float(np.dot(difference, difference)),
        'examples': [{'index': int(i), 'original_f32_bits': f'{int(bits[i]):08x}',
                      'cpu_f16_bits': f'{int(half_bits[i]):04x}',
                      'roundtrip_f32_bits': f'{int(back.view("<u4")[i]):08x}'} for i in indices],
    }


def select_tensors(metadata, plan):
    expected = {t['name']: t for t in plan['tensors']}
    if len(expected) != 168 or len(plan['tensors']) != 168:
        raise ValueError('The complete 168 target stacks are required')
    result, counts = [], Counter()
    for t in metadata['tensors']:
        match = NAME.fullmatch(t['name'])
        if not match or int(match[1]) >= 48:
            continue
        role = match[2]
        if t['type'] != 0 or t['ne'] != ROLES[role][0]:
            raise ValueError('Unexpected original stack shape or dtype: ' + t['name'])
        item = expected.get(t['name'])
        size = math.prod(t['ne']) * 4
        if item is None or (item['shape'], item['offset'], item['bytes']) != (t['ne'], t['offset'], size):
            raise ValueError('Current catalog differs from the frozen tensor plan')
        result.append({**t, 'role': role, 'bytes': size})
        counts[role] += 1
    if counts != Counter({k: n for k, (_, n) in ROLES.items()}):
        raise ValueError('Original target-stack census is incomplete')
    if sum(t['bytes'] for t in result) != PAYLOAD_BYTES:
        raise ValueError('Original tensor payload budget differs')
    return result


def live_guard(plan):
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != plan['boot_id']:
        raise ValueError('Boot identity changed')
    for r in plan['registries']:
        path = Path(r['path'])
        if path.exists() != r['exists']:
            raise ValueError('Registry existence changed')
        if r['exists']:
            if path.stat().st_size > 16 * 1024 * 1024:
                raise ValueError('Registry exceeds the read bound')
            if hashlib.sha256(path.read_bytes()).hexdigest() != r['sha256']:
                raise ValueError('Registry changed')
    for hw in Path('/sys/class/hwmon').glob('hwmon*'):
        if (hw/'name').exists() and (hw/'name').read_text().strip() == 'k10temp':
            for p in hw.glob('temp*_input'):
                if int(p.read_text()) > plan['cpu_limit_mc']:
                    raise ValueError('CPU temperature exceeds audit bound')


def audit(plan, catalog_reader, payload_observer=None):
    if plan['schema'] != SCHEMA or plan['payload_bytes'] != PAYLOAD_BYTES:
        raise ValueError('Unsupported precision audit plan')
    signal.alarm(min(180, plan['timeout_seconds']))
    live_guard(plan)
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NOATIME
    fd = os.open(plan['model_path'], flags)
    started = time.monotonic()
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or identity(before) != plan['model_identity']:
            raise ValueError('Original model identity differs')
        with os.fdopen(os.dup(fd), 'rb', buffering=0) as stream:
            metadata = catalog_reader(stream)
        header_size = metadata['catalog_end']
        if not 0 < header_size <= 32 * 1024 * 1024:
            raise ValueError('Unexpected catalog read extent')
        header = os.pread(fd, header_size, 0)
        if len(header) != header_size or hashlib.sha256(header).hexdigest() != plan['catalog_sha256']:
            raise ValueError('Original catalog identity differs')
        tensors = select_tensors(metadata, plan)
        output, total_bytes = [], 0
        last_guard = started
        for t in tensors:
            offset = metadata['data_offset'] + t['offset']
            if offset < metadata['data_offset'] or offset + t['bytes'] > before.st_size:
                raise ValueError('Tensor range exceeds original model')
            digest, row = hashlib.sha256(), {'name': t['name'], 'role': t['role'], 'bytes': t['bytes']}
            for consumed in range(0, t['bytes'], CHUNK_BYTES):
                if time.monotonic() - last_guard >= 1:
                    live_guard(plan)
                    last_guard = time.monotonic()
                raw = os.pread(fd, min(CHUNK_BYTES, t['bytes'] - consumed), offset + consumed)
                if len(raw) != min(CHUNK_BYTES, t['bytes'] - consumed):
                    raise ValueError('Truncated original tensor payload')
                if payload_observer is not None:
                    payload_observer(t, raw, consumed)
                digest.update(raw)
                item = inspect_chunk(raw)
                for k, v in item.items():
                    if k == 'examples':
                        room = 4 - len(row.get(k, []))
                        row.setdefault(k, []).extend({**e, 'index': e['index'] + consumed // 4} for e in v[:room])
                    elif k.startswith('max_'):
                        row[k] = max(row.get(k, 0), v)
                    elif k.startswith('min_'):
                        if v is not None:
                            row[k] = min(row.get(k, v), v)
                    else:
                        row[k] = row.get(k, 0) + v
                total_bytes += len(raw)
            row['original_tensor_sha256'] = digest.hexdigest()
            output.append(row)
        live_guard(plan)
        after = os.fstat(fd)
        if identity(after) != identity(before) or identity(os.stat(plan['model_path'], follow_symlinks=False)) != identity(before):
            raise ValueError('Original model identity changed during audit')
        if total_bytes != PAYLOAD_BYTES:
            raise ValueError('Incomplete payload traversal')
    finally:
        os.close(fd)
        signal.alarm(0)
    totals = {k: sum(row[k] for row in output) for k in (
        'elements', 'nonfinite_inputs', 'finite_changed', 'finite_exact',
        'bf16_finite_exact', 'bf16_finite_changed',
        'overflow_to_infinity', 'nonzero_to_zero', 'half_subnormals', 'float_subnormals', 'input_zeros')}
    return {'schema': SCHEMA, 'at': datetime.now(timezone.utc).isoformat(),
        'plan_sha256': hashlib.sha256((json.dumps(plan, sort_keys=True, indent=2)+'\n').encode()).hexdigest(),
        'numpy_version': np.__version__, 'model_identity': identity(before),
        'catalog_sha256': plan['catalog_sha256'], 'tensor_payload_bytes_read': total_bytes,
        'tensor_count': len(output), 'totals': totals, 'tensors': output,
        'cpu_roundtrip_all_finite_exact': totals['finite_changed'] == 0 and totals['nonfinite_inputs'] == 0,
        'BF16_original_value_representation_exact': totals['bf16_finite_changed'] == 0 and totals['nonfinite_inputs'] == 0,
        'BF16_method': 'Finite F32 values have zero low 16 bits; upper-word storage and zero-extension reconstruct original F32 bits. No BF16 arithmetic or activation conversion is tested.',
        'independent_bit_oracle_agrees': True, 'elapsed_cpu_audit_seconds': time.monotonic()-started,
        'GPU_access': False, 'device_conversion_verified': False, 'model_quality_assessed': False,
        'model_modified': False, 'full_model_hash': False, 'model_identity_unchanged': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--catalog-reader', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    module = runpy.run_path(str(args.catalog_reader))
    print(json.dumps(audit(plan, module['catalog']), indent=2, allow_nan=False))
