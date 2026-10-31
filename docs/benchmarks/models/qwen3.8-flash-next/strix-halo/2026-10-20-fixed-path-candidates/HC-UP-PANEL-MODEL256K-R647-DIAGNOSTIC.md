<!-- SPDX-License-Identifier: MIT -->
# R647 interim completed diagnostic profiles; throughput remains pending

Both frozen original-model profiles and their case reviews exit0. These are
diagnostic observations during the unmeasured warmup, not the final strong
inventory/CPU replay or unprofiled ABBA rates. The runtime remains active.

Both arms verify128chunks,12032HCtargetcalls,96pre-inferencepacks,allthree
complete GPUimages,all output checks and unchanged unrelated/decode geometry.

| Diagnostic scope | Native ms | Panel ms | Delta ms |
|---|---:|---:|---:|
| HCup/mix | 10980.238696 | 10980.329579 | +0.090883 |
| GPU pack, once/model | 6.059048 | 6.037604 | -0.021444 |
| All prefill kernels | 190584.374621 | 195949.713492 | +5365.338871 |
| Prefill span | 192311.827419 | 197759.918249 | +5448.090830 |

The HC sum is essentially unchanged in this diagnostic pair. The complete
prefill profile is slower, chiefly in unrelated kernels. No causal statement
about clocks, cache/TLB, bandwidth or occupancy follows. Keep the evidence
and wait for the frozen unprofiled warmups/ABBA, retaining every context/order.
Every per-kernel delta is preserved;kernel/overlap/gap closes the total span
with zero residual. No default change or future grant.
