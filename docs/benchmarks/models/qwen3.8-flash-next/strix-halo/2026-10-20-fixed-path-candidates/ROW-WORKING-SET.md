<!-- SPDX-License-Identifier: MIT -->
# Row-address footprint through256K

This offline integer census reproduces the complete previously verified C17/Python row-vector hash for the fixed262144-token input. It reads saved metadata and token IDs only; no GPU, model payload, model forward or future-address prewarm occurs.

Every useful row is320bytes. The table counts the cumulative logical pages/bins intersected by those rows. The128KiB column is a geometric scenario, not an observed full extent map, physical disk traffic, cache occupancy or memory allocation. Decode reads, readahead and eviction are not simulated.

| Physical context | Distinct rows | Useful payload GB | 4KiB footprint GB | 128KiB footprint GB |
| --- | ---: | ---: | ---: | ---: |
| 8K | 124,646 | 0.040 | 0.541 | 15.136 |
| 32K | 475,294 | 0.152 | 2.048 | 46.685 |
| 64K | 916,694 | 0.293 | 3.916 | 70.470 |
| 128K | 1,755,463 | 0.562 | 7.376 | 90.961 |
| 256K | 3,325,750 | 1.064 | 13.524 | 100.358 |

The4KiB source and private-backing footprints match; both contain identical rows. A coarser read/cache unit can enlarge the retained working set considerably. This supports testing long process histories, but cannot attribute the measured latency or define an admission cutoff. R306 measures the unchanged-reader exact-backing candidate separately.

The first CPU attempt stopped before computation because an old cleaned census helper was absent. The retained independent integer formula was then used, with its complete vector hash and all128unique-row counts checked against qualified historical evidence. The failed attempt remains retained.

[All128points](row-working-set.csv) · [Exact inputs and verification](../../../../../development/validation/qwen-row-working-set-2026-10-24.json).
