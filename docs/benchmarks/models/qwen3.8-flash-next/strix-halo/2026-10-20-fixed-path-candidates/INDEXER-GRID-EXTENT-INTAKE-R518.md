<!-- SPDX-License-Identifier: MIT -->
# Indexer grid extent: source-derived intake

Status: hypothesis only. No kernel, model, dispatch default or running R518
comparison changed. These are integer workgroup counts, not measured latency,
memory bandwidth or throughput gains.

The existing C17 plan sets score grid y from allocated `max_blocks=65600`:
257 groups for every admitted context. The compiled scorer exits before key
loads when a group is beyond the complete causal prefix. The current model
caller already has host `start_pos`, but the borrowed HIP binding intentionally
passes only the ordered device-position pointer. That boundary must be resolved
and qualified before using a smaller host-planned extent.

| Context | Current y per subcall | Hypothetical bounded y across four subcalls | Entirely empty workgroups removable |
|---:|---:|---|---:|
| 8192 | 257 | 7/7/8/8 | 97.081712% |
| 32768 | 257 | 31/31/32/32 | 87.743191% |
| 65536 | 257 | 63/63/64/64 | 75.291829% |
| 131072 | 257 | 127/127/128/128 | 50.389105% |
| 262144 | 257 | 255/255/256/256 | 0.583658% |

The percentages are the same for four/eight reuse; absolute group counts
differ. Across125admitted frontiers, the eight-query case issues98,688,000
groups; a hypothetical bounded grid issues50,496,000. All48,192,000removed
groups already return before key loads. This does not remove any valid F32
score operation or original key payload read and does not imply a48.83%speedup.
The96,000integer-group checks prove the proposed extent covers the same accepted
causal groups under the stated host/device-prefix equality assumption. They
are not numerical GPU qualification.

Any implementation must bind the authoritative host prefix to the same ordered
device position and borrowed generation; reject overflow, mismatch, unsupported
phase/shape and capture before enqueue. Keep query/score F32, original F16 keys,
score/mark layouts, native rank/ties and fallback. Never read the device position
on CPU. Qualify complete output arrays, actual launch geometry and a separately
frozen same-body comparison before a performance or normal-selection claim.

This is a possible follow-up after R518 closes. It is neither a new acceptance
dependency for R518 nor a change to its four/eight-query experiment. The shared
model benchmark and unchanged normal selection remain authoritative.
