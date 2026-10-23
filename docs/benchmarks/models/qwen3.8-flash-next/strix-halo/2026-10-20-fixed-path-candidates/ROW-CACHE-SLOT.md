<!-- SPDX-License-Identifier: MIT -->
# Encoded-row cache: slot-address audit through256K

R271 is a CPU-only serial address model over the exact original Qwen Q2
physical prefixes and all128saved native AR tokens at each of128depths.
It reads no model payload and makes no product, benchmark or GPU change.
The unchanged C17 planner and independent Python vectors agree; all256
original R268 native/retention cells are reproduced exactly.

## What the native mapping does

The actual C17 reader uses `(uint32_t)(row *2654435761) &16383` for both
lookup and publication. Because the multiplier is odd and the table size
is a power of two, two rows collide exactly when their low14bits match.
A different odd multiplier only permutes slots: it cannot change serial
collision relationships. This algebra does not price real worker timing,
cache-line sharing or nonblocking busy-slot misses.

Three alternatives use multiplication high bits, an upper/lower xor, or
a full32bit avalanche. Slots, encoded payload, original rows, sorted large
gathers and small-request harvesting are unchanged. Each is evaluated
with native publication and separately with R268two-gram retention.
This factor separation is an address model, not a combined speed claim.

## Serial counts, not measured live misses or throughput

| Mapping | 2gram-only large-gather publication | PP misses | PP miss change% | AR misses | AR miss change% |
|:---|:---:|---:|---:|---:|---:|
| native_low_bits | False | 4,080,624 | +0.000000 | 65,052 | +0.000000 |
| native_low_bits | True | 4,051,571 | +0.000000 | 59,716 | +0.000000 |
| multiply_high | False | 4,080,660 | +0.000882 | 64,899 | -0.235196 |
| multiply_high | True | 4,051,427 | -0.003554 | 59,436 | -0.468886 |
| xor_high | False | 4,080,989 | +0.008945 | 64,939 | -0.173707 |
| xor_high | True | 4,052,148 | +0.014241 | 59,650 | -0.110523 |
| avalanche | False | 4,080,819 | +0.004779 | 65,027 | -0.038431 |
| avalanche | True | 4,051,867 | +0.007306 | 59,750 | +0.056936 |

Changes compare against the native hash with the same retention rule.
All cases retain16384slots and5242880encoded payload bytes. The first
cold prefill still misses every unique row. Every depth and both positive
and negative cells are in the [complete1024-cell CSV](ROW-CACHE-SLOT-256K-ADDRESS-MODEL.csv).

The high-bit mapping has small retained favorable counts, including AR.
This does not demonstrate a large systematic solution to readiness tails.
Nor does small magnitude alone reject it: real instruction/copy/ownership
cost and matched timing remain unmeasured. No context gate is fitted.

The model omits real32worker completion interleavings and busy-slot misses.
An encoded-row miss need not cause physical IO or Btrfs decompression.
Extra hash instructions are unpriced. There is no PP/TG speed claim,
runtime admission, numerical qualification, task-quality test or default
promotion. R270 remains the separate real retention comparison; normal
R223and paused MTP are unchanged.

The CPU command exits0under GPU masking and nice10; peak CPU95.625C is
below its98Cbound. Source, input hashes and all summary counts are in the
[portable record](../../../../../development/validation/qwen-row-cache-slot-address-model-2026-10-23.json).
