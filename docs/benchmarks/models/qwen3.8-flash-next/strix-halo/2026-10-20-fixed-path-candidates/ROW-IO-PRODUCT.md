<!-- SPDX-License-Identifier: MIT -->
# Automatic C17 table I/O selection — R136

The integrated model owner selects buffered I/O automatically for BF16/160 tables on verified gfx1151 when the caller requests DIRECT_AUTO. Explicit BUFFERED/DIRECT_REQUIRED and unqualified devices/formats/shapes preserve the previous route. Generic row-reader defaults are unchanged. There is no new CLI tuning option. Bench and server use this same C17 model owner.

Only qwen_ngram.c.o in the113-member provider core archive and ngram.cpp.o in the43-member model archive change. All other members and79retained link inputs are unchanged. The complete HIP fatbin is identical; the selected owning translation unit calls the C17 policy, and fresh CMake generation includes its target definition. No algorithm, numeric format/reduction, weight data, reader-pool size, budget, snapshot protocol or reactive lifetime changes.

The CPU suite passes12focused normal+ASan/UBSan checks. The new asymmetric real-file fixture covers BF16 bit patterns, allocation-end rows, repeated unsorted IDs, both reader paths and retirement. The initial Make invocation regenerated its rules after loading the target list and could not find the newly added test; its exit2/logs remain. Explicit configuration followed by the full build and six CTests in each mode passes, without skipping tests. Fifteen negative reviewer controls reject invalid selection, geometry, physical/output IDs, RAM configuration and MTP hot-prefix behavior.

Seven bounded commands/24original-model jobs pass: one historical RAM0 checkpoint walk, four default-AUTO RAM walks in ABBA, then cold/hot8K MTP checks for each arm. All physical/input and128output-ID witnesses match, every automatic mode is observed at startup, remote frozen review0 and offline replay are identical, and71collected artifacts hash-verify. The startup observer only delegates unchanged options and describes the reader; it is outside every PP/TG phase. Product binaries are separately retained.

## Default automatic RAM, ordinary AR

| Physical context | Control PP t/s | Product PP t/s | PP change | Control AR t/s | Product AR t/s |
|---:|---:|---:|---:|---:|---:|
| 2048 | 1629.299 | 1658.602 | +1.798% | 28.072 | 28.064 |
| 4096 | 1538.732 | 1564.611 | +1.682% | 28.067 | 28.070 |
| 6144 | 1491.555 | 1536.217 | +2.994% | 28.079 | 28.079 |
| 8192 | 1480.798 | 1519.575 | +2.619% | 28.064 | 28.057 |

At each context both product PP samples exceed both control samples. The6K control samples are1515.360/1468.486 versus product1536.085/1536.350; the8K controls1467.084/1494.772 versus product1520.465/1518.685. These slow controls inflate aggregate deltas: do not present2.99/2.62% as a uniform isolated saving. R135 separately confirms2..8K benefits with matched historical and default-AUTO protocols, retaining all R134 slow samples. Decode guard differences are-0.030..+0.012%; no separate decode speedup is claimed.

All ordinary AR walks retain PP2048/chunk2048/TG128 and exact partial-prefix reuse. AUTO uses no RAM-budget option. MTP cold runs prefill8192new tokens, hot runs restore8192tokens with0new-token PP (reported null, not infinity). Both arms reach MTP and preserve output IDs. This is functional compatibility, not a new MTP optimization or a repeated MTP performance comparison.

Performance is measured only at2..8K. The allocation capacity262273 is not a256K performance test. Longer-context, concurrency, other targets and task quality remain unqualified by this change. The OS page cache remains outside the owned row/KV allocation budget; no flush/preload or cold-storage claim is made.

Selected product `/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/build/q2-row-io-product-r136/synapse-lie-bench` SHA256`53b5dae25916f2ee0644ba20d700cf1c58c4225b7ef7664b2fc74492d9741bbb`.
Plan `8ceb591b400ccfd497881c4c19da984d8673cef72d390f51614bf4d2bb530898`; strong `58120554d3560d7b9364057bf7f6b2122dcab1ba8ca949456a22efd65d8334fc`; release `686a66d401672d1fd9a41b94eba11e1b8894aa7dee0eba27ea37c2d3ee1d9942`.

External verification passes two empty owned PID/start/group scans, emptyKFD, unchanged model metadata and matching registry release. Standing original-FD/GLM-off waivers apply; no held/released-five-FD claim, foreign cleanup, remote build/install/tuning/model hash/mutation or future grant. No owned GPU work remains.

The automatic C17 policy is promoted for the specified table/device envelope. The broader2300PP/37ordinaryAR objective remains open.
