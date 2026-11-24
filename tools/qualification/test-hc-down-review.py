#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU checks that HC comparison defects fail review; no GPU execution."""
import argparse
import copy
import importlib.util
import json
import struct
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'hc_review', Path(__file__).with_name('review-hc-down-chain.py'))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def run():
    rejected = []

    def reject(name, call):
        try:
            call()
        except (AssertionError, KeyError):
            rejected.append(name)
        else:
            raise RuntimeError('Accepted defect: ' + name)

    rows = [96,97,127,128,1023,1024,2047,2048,2049,96,96,96,2048,2048,2048]
    for parent in (1, 3):
        logs = [dict(case=i, rows=n, graph=i>=12, exact_bits=True,
                     guards=True, inputs_unchanged=True) for i,n in enumerate(rows)]
        logs += [dict(dispatch_graph=True, parent_kernels=parent,
                      candidate_kernels=1, distinct_projection_functions=2)]
        logs += [dict(timing_round=i, warmup=i<2, first=i%2, calls=48,
                      parent_ms=4., fused_ms=3.9) for i in range(14)]
        logs += [dict(complete=True,cases=15,records=60,graph_replays=3,
                      refusals=18,timed_complete_arrays=168,closed=True,
                      archive_closed=True,performance_assessed=True)]
        review.log_check(logs, parent)
        for index, fields in [
                (15, {'parent_kernels': 2}),
                (15, {'candidate_kernels': 2}),
                (15, {'distinct_projection_functions': 1}),
                (16, {'fused_ms': float('nan')}),
                (16, {'calls': 47}),
                (16, {'first': 1}),
                (12, {'graph': False}),
                (30, {'timed_complete_arrays': 84}),
                (30, {'closed': False})]:
            bad = copy.deepcopy(logs)
            bad[index].update(fields)
            reject(f'parent{parent}/log{index}/{next(iter(fields))}',
                   lambda: review.log_check(bad, parent))
    n = 96
    a = review.CANARY*review.G + bytes(n*review.M*4)
    a += review.CANARY*(review.COUNT-review.G-n*review.M)
    h = b'\x55\x7e'*review.G + bytes(n*review.M*2)
    h += b'\x55\x7e'*(review.COUNT-review.G-n*review.M)
    review.exact(a,a,n)
    review.half_exact(a,a,h,h,n)
    review.zero_pair(a,h,n)
    bad = bytearray(a)
    bad[review.G*4] ^= 1
    reject('one-bit F32 mismatch', lambda: review.exact(a,bad,n))
    badh = bytearray(h)
    badh[review.G*2] ^= 1
    reject('one-bit half mismatch', lambda: review.half_exact(a,a,h,badh,n))
    reject('same incorrect half rounding', lambda: review.half_exact(a,a,badh,badh,n))
    reject('nonzero zero-input F32', lambda: review.zero_pair(bad,h,n))
    reject('nonzero zero-input half', lambda: review.zero_pair(a,badh,n))
    for value in (float('nan'), float('inf')):
        badfloat = bytearray(a)
        struct.pack_into('<f', badfloat, review.G*4, value)
        reject('equal nonfinite F32/' + str(value),
               lambda: review.exact(badfloat,badfloat,n))
    badguard = bytearray(a)
    badguard[0] ^= 1
    reject('equal guard write', lambda: review.exact(badguard,badguard,n))
    poisoned = review.CANARY*review.COUNT
    reject('matching unwritten F32 arrays', lambda: review.exact(poisoned,poisoned,n))
    w = b'\x00\x3c'*(review.M*review.K+2*review.G)
    x = b'\x00\x3c'*(n*review.K+2*review.G)
    correct = review.CANARY*review.G + struct.pack('<f',2560.)*(n*review.M)
    correct += review.CANARY*(review.COUNT-review.G-n*review.M)
    review.witness(w,x,correct,n)
    reject('incorrect FP64 SiLU witness', lambda: review.witness(w,x,a,n))
    return dict(passed=True, GPU_used=False, synthetic_CPU_only=True,
                positive_parent_kernel_counts=[1,3],
                negative_controls_rejected=rejected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        with args.output.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    print(json.dumps(result))
