<!-- SPDX-License-Identifier: MIT -->
# R780: current ordinary-AR decode costs

Read-only CPU analysis of the two already completed R780 diagnostic profiles.
Both original-model commands and frozen case reviews exit 0. Their review and
trace hashes are checked before and after inspection. The unprofiled ABBA
comparison is still running; no live walk measurements are read here.

Each profile contains 128 prefill chunks and exactly one diagnostic decode
step at 256K. Embed boundaries, the frozen decode count map and 48 routers,
48 Q2-down calls and 36 GDN calls independently check that divisor. The
complete 36-name decode inventory is classified, with zero unknown duration.

| Control family | Kernel ms per diagnostic step | Share of kernel sum | Calls |
|---|---:|---:|---:|
| Q8 and small dense projection | 18.840892 | 50.5566% | 303 |
| HC projection and mixing | 7.087704 | 19.0188% | 290 |
| Routed experts and preparation | 4.818997 | 12.9310% | 96 |
| Attention and indexer | 4.067258 | 10.9139% | 96 |
| GDN and PLE recurrent state | 1.260611 | 3.3827% | 149 |
| Q8 activation quantization | 0.450551 | 1.2090% | 314 |
| Expert router | 0.287915 | 0.7726% | 48 |
| Expert counts and combine | 0.174755 | 0.4689% | 48 |
| Activation and casts | 0.138076 | 0.3705% | 109 |
| Normalization | 0.125835 | 0.3377% | 18 |
| Embedding | 0.007199 | 0.0193% | 1 |
| Runtime buffer operations | 0.007119 | 0.0191% | 1 |

The kernel sum is 37.266912 ms; the instrumented span is 57.093192 ms, with
19.826280 ms of gaps and no overlap. This closes exactly. The gaps are not
established as production scheduler overhead. Neither value is an ordinary
AR throughput measurement or a measured memory-bandwidth ceiling.

## Where the current kernel time is spent

| Actual selected body | Calls | Kernel ms |
|---|---:|---:|
| Q8 K2560 CU mode | 48 | 8.699424 |
| Generic Q8 matvec | 122 | 4.490851 |
| HC scalar up/mix | 97 | 3.216280 |
| HC F16 down matvec | 97 | 2.974046 |
| Planar Q8 vocabulary | 1 | 2.858289 |
| Routed IQ2 matvec | 48 | 2.560014 |
| Routed Q2 down | 48 | 2.258983 |

These are separate selected bodies. The generic Q8 symbol covers multiple K
values; its full time must not be assigned to K6144 from a logical-byte share.
The current candidate changes prefill attention only; both decode count maps
are identical. The second diagnostic map remains available in the CSV and
JSON, without using its timing difference as an isolated decode improvement.

Q8 remains the first decode family to investigate after the admitted R780
model gate. Repeating the slower two-row Q8 wave or fixed6144 specialization
unchanged is not warranted. HC remains a separate sizeable decode target.
This intake introduces no new kernel variant, selector or GPU window.

## Analysis checks and retained failure

Nine deliberate accounting defects are rejected: wrong divisor, missing or
zero count, non-integer or negative duration, wrong total, wrong span,
unknown family and missing router-step count. Family and kernel sums use
integer nanoseconds and reconcile to the unchanged frozen review.

The first read-only extractor refused the 68,160,052-byte CSV at its 64-MiB
size cap, before parsing. Its remote and local exits remain 1, with original
source, empty stdout and stderr retained. Both actual trace sizes were then
read as metadata (68,160,052 and 68,176,451 bytes); the corrected 128-MiB
bounded reader succeeds. Local masked CPU thermal peak is 54.25 C, below
98 C. No inference, review, numerical source or benchmark was restarted or
modified by that correction.

Evidence:
`evidence/q2-ar-prefill-recovery-20261019/r780-attention-uniform-keys-model256k/closed-decode-attribution.json`,
`closed-decode-source.json`, `closed-decode-families.csv`,
`closed-decode-intake-r2-thermal/result.json` and
`first-decode-intake-size-refusal/`.
The inspector is `inspect-closed-decode.py`; it reuses the retained R606
family rules and verified R727 role aliases. Current normal R757 selection,
MTP pause and the open 2300 PP / 37 AR objective are unchanged.

After R780 closes, `closed-decode-final-reconciliation.json` checks both
original reviews and complete trace hashes against the final strong inventory,
reproduces both decode maps from the collected CSV files, and verifies all
family integer sums. This separate CPU reconciliation exits 0, peak 63.625 C;
it starts no new GPU or model work.
