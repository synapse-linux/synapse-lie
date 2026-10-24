<!-- SPDX-License-Identifier: MIT -->
# Current original-source automatic KV cache — October24

R318 verifies automatic RAM snapshot reuse on the same current R310 product
and original GGUF used by R317. Three fresh processes complete10 original
Qwen Q2 C1 AR jobs: a reference walk, an AUTO RAM incremental walk and two
identical8K requests in one process. There are no warmups or discarded jobs.
Chunk2048/TG128/capacity262273/YaRN2, live-session retention off, SSD off,
no MTP, identical physical IDs and all128 output IDs are verified.
The original ngram source is direct; no new weight payload copy is created.

| Context | Reference new-token PP | AUTO RAM new-token PP | New / RAM-reused tokens | AUTO TG | AUTO total s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K | 1661.254 | 1656.989 | 2048 / 0 | 27.745 | 6.037318 |
| 4K | 1562.772 | 1558.751 | 2048 / 2048 | 27.737 | 6.115891 |
| 6K | 1540.189 | 1535.642 | 2048 / 4096 | 27.747 | 6.156757 |
| 8K | 1518.136 | 1518.860 | 2048 / 6144 | 27.737 | 6.175028 |

The reference already restores the preceding prefix with one temporary
checkpoint. Both walks compute2048 new tokens per frontier; serving cache
persistence does not avoid more model prefill work in this workload.
Reference PP uses core_sync_elapsed (corpus-walk-v2); the explicitly retained
RAM-dependent route uses prepared_phase_elapsed (corpus-walk-v1). Transfer
timings and total request times remain separate. These are descriptive single
observations; do not treat their small difference as a kernel speedup.

| Repeated8K request | New / reused tokens | PP new tokens/s | TG tokens/s | First token s | Job total s | RAM restore ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 8192 / 0 | 1564.301 | 27.717 | 5.462386 | 10.074705 | 0.122 |
| Same physical prompt again | 0 / 8192 | N/A | 27.766 | 0.175511 | 4.767576 | 6.472 |

The full hit reduces this ordered pair's whole-job latency by52.678%.
It performs zero prefill calls. Dividing cached tokens by restore time would
invent a PP rate; the table therefore reports N/A. The first request evaluates
all8192 tokens in four chunks, separately from the incremental2048-token cells.
Automatic RAM budget at8K is1090.607MiB, with1021.376MiB retained after the hit.
It is three times the largest complete observed state, constrained by host
headroom, allocated lazily; no fixed-size RAM budget is passed to the repeated
serving request. This does not qualify256K cache sizing, live full-history
conversation continuation, concurrency, HTTP, MTP or task quality.

All three model/wrapper/case-review exits and final frozen review exit0.
All68 artifact hashes verify; exact independent GPU-masked CPU replay
matches the saved review. External retirement verifies two empty owned PID/
start/group scans, KFD empty, unchanged model/boot, empty weight-cache inventory
and the exact registry release. Standing owner-waived-five-fds: leases=[],
no acquired/held/released/reacquired lock claim and no future grant.
No benchmark/runtime/kernel/model modification, build, installation, tuning
or global page-cache eviction occurs. CPU-only fixtures cover47 negative
controls and seven archive refusals, using the actual command constructor.
Their initial integer-warmup representation assertion failure is retained
and corrected before freezing; it launches no model or GPU work.

Plan `c0509996776a1db4aa78dfe6d06d5572d641c1c70e790e6195ba70308a374220`.
Strong `668e765180c48fe9602f6162732570c1954be7e007e6fdb28345cf3fbac046c9`.
Release `fb16018ea39604368e482389146d522142de28079a4546edac4760d64db28bc1`.
[All10 timing/count rows](current-kv-auto8k.csv).
