<!-- SPDX-License-Identifier: MIT -->
# Source-tile Q8 complete fixed2048 comparison

Candidate source is checkpoint6a4438e2, with compile-time source-tile layout
ON, corrected GDN and shared-vector ON. Control is the previously qualified
corrected GDN/shared-vector binary with group-major codes. Both arms select
the full compatible path at2048 physical prompt tokens, chunk2048, KV8,
TG256, one warmup and three trials. No long-context performance tests.

`review.py` verifies collected output hashes, zero build/numeric/model exits,
independent retirement, exact token equality and unchanged execution profile.
`analysis.json` records all trials, linked layout and binary identities.

Median PP1135.314→1138.322 (unchanged prefill algorithm), TG26.039→25.842
(−0.759%). No default promotion. Exact bytes and output IDs are preserved.
The candidate remains a tested adaptation, not a speed improvement.
