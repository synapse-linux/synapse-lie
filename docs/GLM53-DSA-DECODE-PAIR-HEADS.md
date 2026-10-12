<!-- SPDX-License-Identifier: MIT -->
# Paired-head DSA autoregressive decode

The saved 16K original-model trace attributes 16.9% of decode GPU kernel
time to DSA latent attention, including one large outlier. This percentage
is a profiling priority, not a predicted speedup. Kyojin's pinned DSA
decode uses several query heads per selected-key tile. LIE's existing
split-key AR kernel assigns one CTA to each head and key partition, so
adjacent heads load the same F16 latent row independently.

`LIE_GLM53_DSA_DECODE_PAIR_HEADS` is an opt-in original-format adaptation.
One CTA handles two adjacent heads for each of the 16 key partitions. It
loads each F16 key fragment once for two F32 query dots and each value
fragment once for two accumulators. The existing selected IDs, F32 query,
F16 cache, per-head `(maximum, sum, accumulator)` scratch layout and split
combine stay in use. The CTA grid changes from 64×16 to 32×16. MTP
verification uses its separate path; prefill dispatch is unchanged.

The option requires `LIE_GLM53_DSA_DECODE_SPLIT` and defaults OFF. The
explicit Kyojin candidate profile still leaves it OFF pending an original
model AR comparison. A Release ON/OFF `synapse-lie-bench` pair compiled on
`.155` with devices masked. Its 62 GLM boolean settings differ only in
this option, and masked `--build-info` succeeds for both arms. The
[build receipt](../config/glm53-dsa-decode-pair-heads-build-20261012.json)
retains executable hashes and build IDs. Compilation does not establish
device behavior or throughput. The extracted gfx1151 code objects show
62 versus 44 VGPR and 3,080 versus 1,540 bytes of fixed LDS for paired
versus single-head split kernels, with no register spill in either. This
quantifies the occupancy tradeoff without predicting its runtime effect.

Measure first with the original antirez Q2 GGUF in AR mode on `.157`, fixed
physical IDs, C1, chunk2048, TG128 and cache off. Keep output differences as
diagnostics rather than a performance veto. Compare decode only for complete
requests with comparable emitted lengths and finish reasons. The candidate
may lose occupancy from extra registers despite sharing key reads; retain
both arms until the model rate resolves that tradeoff.

The original-model AR comparison is complete at 16K. The ON/OFF/OFF/ON
sequence measured 12.962178 versus 12.824930 decode tok/s, a 1.070161%
gain for paired heads. Prefill measured 428.788745 versus 427.996845
tok/s (+0.185025%); that difference is outside this decode-only change.
All four requests completed 128 decode tokens with identical output IDs.
The independent rate review, 46 artifact hashes, strong closure, five-FD
release and two external scans passed. This is two samples per arm at one
context length; the option stays opt-in pending integrated and longer-context
measurements. [Frozen plan and complete result](../config/glm53-dsa-decode-pair-heads-core16k-157-20261012-r1-results.json).
