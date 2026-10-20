<!-- SPDX-License-Identifier: MIT -->

# Qwen embedded-MTP head qualification — October 18, 2026

The current product reuses the independently pinned Gufo MIT reduced-head algorithm.
The original Qwen Q2 predictor has compatible Q8_0 projections and shared head,
with F16 HC leaves. Routed Q4_K/MXFP4 decoders remain typed and unchanged.
C17 owns the request-local vocabulary and pending-head coherence; neural work stays on HIP.

The r68 native-tokenizer error and r71 performance regression remain preserved.
The tokenizer special-token callback now uses the shared C17 owner. A pending
head is reused only after the existing parent/position checks and a matching
C17 epoch/count/subset tag. Reset, restore, row growth or mode changes force
refresh; empty catch-up cannot publish a fresh head. Identical fixed-input
traces reduce subset mask/remap launches from 53 to 27, with unchanged tokens
and 26 drafted/4 accepted. These trace durations are not throughput evidence.

The feature is automatic with `--mtp` for the supported head. The existing full
head remains the format/history fallback; `LIE_QWEN_MTP_DRAFT_SUBSET=0` is an
internal diagnostic override. Qwen uses its embedded predictor. F32 prefill
attention is OFF. No dependency, remote build, conversion or model-file change
was introduced.

## Final default-path throughput

All rows use the same physical input IDs within each AR/MTP/MTP/AR window,
`synapse-lie-bench --suite corpus-walk-core`, chunk2048/TG128, C1, ignore EOS,
context133760 and 8GiB RAM prefix state. Each point evaluates exactly 2048 fresh
prefill tokens; prior prefixes are restored. No profiler or MTP environment
override is active. Rates pool equal-token phase times. All 128 output IDs
match at each frontier. Normal and repetitive inputs are separate datasets.

### Normal corpus

| Physical context | AR PP | MTP PP | AR TG | MTP TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1592.30 | 1587.59 | 27.959 | 29.117 | +4.14% |
| 4096 | 1507.12 | 1511.56 | 27.954 | 30.069 | +7.57% |
| 6144 | 1434.32 | 1442.04 | 27.999 | 27.454 | -1.95% |
| 8192 | 1483.72 | 1480.87 | 27.964 | 27.414 | -1.97% |

### Repetitive corpus

| Physical context | AR PP | MTP PP | AR TG | MTP TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1613.58 | 1613.14 | 27.966 | 37.872 | +35.42% |
| 4096 | 1542.63 | 1541.95 | 27.970 | 37.351 | +33.54% |
| 6144 | 1523.54 | 1521.81 | 27.991 | 37.330 | +33.36% |
| 8192 | 1506.96 | 1505.18 | 27.977 | 37.351 | +33.51% |

PP and TG are tok/s. PP uses the preserved core timing boundary. Small PP
differences are guards, not isolated head-kernel effects. R75/r76 separately
compared the same-source full head with the reduced head: repetitive TG gained
4.4–4.5%, while the first duplicate-head integration had regressed and was
corrected before automatic selection. The published donor 116.94 HTTP result
uses a different model/input and additional lookup/verification paths; it is
not a matched ratio to these corpus walks.

## Functional and ownership gates

The r84 "repetitive" input is a 32-token raw corpus span repeated 256 times,
with one distinct token at physical positions 2048/4096/6144 to prevent reuse
of a matching generated continuation. It is not Gufo's request to copy a
synthetic passage. Gufo's HTTP benchmark uses an explicit repetition
instruction, a warmed sample and calibrated approximately2048-token Chat
input. Its reported depth is cached history, whereas the tables above report
total physical prompt frontiers. The 37 versus116 tok/s figures are therefore
not a matched workload comparison. The separate committed develop-features
catalog materializes Gufo's recipe at a 2048-word budget; selecting that literal
does not by itself produce pp2048 or reproduce the HTTP calibration/history.

- Five callback/vocabulary/host contracts pass normally and under ASan/UBSan;
  the later pending-head change passes its three relevant contracts in both modes.
- Unchanged logit leaves retain r67 numerical qualification: 27 cases and 82,962
  bitwise elements/guards. Original greedy traces witness mask/remap; no original
  sampled-gather selection is claimed.
- R77 captures 96 complete target rows across 6 sampled profiles, 35 point-mass
  verifications and 15 rejections. Three independent native CPU replayers agree
  on probability, correction, output, RNG, history and controller witnesses.
- R78 passes production-core RAM restore, C2 admissions/backpressure/queued
  progress, decode/prefill cancellation and fresh recovery.
- R79 matches 83 physical prompt IDs and 32 output IDs between bench and HTTP:
  Chat JSON/SSE/n2, transient Responses, actual-content SSE cancellation and
  recovery. Seven jobs complete, one cancels, none fails.
- The R73 force-on route supplies these functional gates. R81 changes only the
  default selector/comment across 512 compared provider source files; owned
  numerical files are unchanged. R82 proves the same route is selected without
  an environment override; R83/r84 are final unprofiled default-path walks.

Every workload/reviewer completes with its actual exit retained. The r79 local
collection sequence exits 1 at its first external port-bind check despite clean
owned-process/KFD scans; that failure is preserved. A later TCP inspection sees
no socket and both plain/reuse binds succeed. The unchanged external verifier
then passes. TIME_WAIT is plausible but unobserved at the initial failure, so
the root cause remains unproven. No product closure error was suppressed.

All windows retain strong closure/release/hash checks and external retirement
evidence. The owner-waived five locks and GLM-off declaration apply as recorded
in COORDINATION.md. No future GPU grant is created.

## Remaining E09.V work

Normal 6K/8K MTP remains below AR. The source audit also identifies the newer
donor prompt lookup, request/resume snapshot state, and wider verification
integration as unfinished. Reuse their execution structure and typed kernels,
preserving correction, recurrent/PLE state, masks, tail/EOS and rollback; do
not merely raise a row-count constant or copy Q4 cost timings into Q2. True
device-fault retirement and exact sampled snapshot resume across proposal
policies remain unqualified. Phase E and provider Session retirement stay open.

[Machine-readable receipt](validation/refactor-e09-v-mtp-vocab-head-2026-10-18.json).
