<!-- SPDX-License-Identifier: MIT -->
# Native signed-Q8 BF16 pair qualification

Candidate: frozen delta over c9652869; source `qmm_frag.cuh::pair` adapted
from unsigned nibbles to signed bytes using per-half128/256 subtraction.
Group-major codes retained. Both arms have corrected GDN/shared-vector ON,
all compatible paths,2048 physical prompt tokens, chunk2048, KV8, TG256,
one warmup and three trials.

CUDA exact comparison covers65536 byte pairs, plus130 dense oracle checks,
21 packed checks and11 prefill checks. Complete benchmark preserves all IDs
and resolved dispatch. Median PP1138.488→1136.713, TG26.107→26.066: no
appreciable improvement and no default promotion. No broader text-quality
claim. `review.py` checks frozen plan/output hashes, real exits, numeric
coverage, IDs, dispatch, candidate feature metadata and independent closure.
