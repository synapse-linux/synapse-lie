<!-- SPDX-License-Identifier: MIT -->
# Private IQ2 feature-wide wave-owned output preparation — R521

One output-ownership axis over the selected M640/K2560,BN128,256-thread
paired projection. The original IQ2 codes/signs/scales,F16 input rounding,
ordered K16 WMMA products,F32 accumulation and SwiGLU order remain unchanged.
Only the epilogue reader/writer ownership changes. Native BN64 remains native.
No user option,normal caller,model selector or selected binary changes.

The private wrapper instantiates the shared numerical body with a distinct
symbol. No copied reconstruction/compute body or separate model-forward loop
is added. Existing synchronous borrowed C17 shape/binding checks still govern
the entry. The normal include's preprocessed tokens are exactly the parent
ffad8205d body for every includer. The actual compiled control reproduces the
selected R509 function's complete instruction bytes,full metadata and tables.

| Static resource | Selected/rebuilt control | Private candidate |
|---|---:|---:|
| Threads / wave width | 256 / 32 | 256 / 32 |
| VGPR | 232 | 233 |
| LDS bytes | 34944 | 34944 |
| Scratch bytes / compiler spills | 0 / 0 | 0 / 0 |
| Complete static instruction packets | 2367 | 2357 |
| Static CTA-barrier sites | 18 | 2 |

Static sites are not dynamic time. Forty K64 stages still execute two compute
CTA barriers each:80 remain. Only the16 epilogue CTA barriers are replaced by
16 wave-scoped synchronizations per wave,with HIP release/acquire fences.
The last compute CTA barrier still protects aliasing stage storage as scratch.
Each wave exclusively reads/writes its own scratch plane during the epilogue.

The global float2 stores preserve every output value/address and byte count,
but change from one256-byte contiguous run per wave/instruction to four64-byte
runs on different token rows. More fragmented transactions and one additional
VGPR may offset the synchronization change. No occupancy,bandwidth,latency
or throughput improvement follows from these static measurements.

## Completed local checks

- Both HIP/C++20 objects compile GPU-masked using the retained control compiler
  flags. No GPU execution,model access or copied provider/build tree.
- C17 ownership tests pass normally and with ASan/UBSan/LSan:1935cases and
  14,062,720scalar owner comparisons per mode,all129tail residues,five feature
  blocks,identity/permuted/negative output maps and untouched slots.
- An independent canonical wave/lane/element formula checks the two traversals;
  corrupting a written owner makes comparison fail. Zero-output cases stay empty.
- Four source checks pass:exact native preprocessing and rejecting compilation
  without the private qualifier,for BN64 and for an unowned include flag.
  The three expected nonzero compiler exits and their diagnostics remain saved.
- Full function extents,metadata,unchanged IQ2 magnitude/sign tables and exact
  selected control bytes pass;both objects retain wave32 and the twelve-argument
  numerical ABI. Both actual R520 executable hashes remain unchanged.

The build/test/audit commands exit0;maximum local CPU95.25C under98C.
These are compilation,integer-address and static-code checks. They do not
qualify GPU memory ordering,floating-point arrays,graph replay or performance.

## Remaining qualification

The existing mixed-route qualifier compares native64-feature versus128-feature
CTAs. It cannot be reused unchanged here:both BN128 arms now have128features
and grid.x=5. Preserve the old qualifier/reviewer and add an explicit new graph
contract and schema requiring current feature-wide control versus the private
output variant,with unchanged native BN64 tails. Verify all192actual nodes,
2304arguments/191edges,independent allocations,generations and refusal cases.

Then require independent complete-array/encoded-FP64 checks,poison/canary
coverage,changed-input graph replay and exact loaded modules before balanced
complete mixed48-operator timing. Only a useful qualified component proceeds
to its separately frozen canonical PP2048/TG128 model comparison and eventual
shared normal delivery. No minimum-gain cutoff or early promotion is assumed.

R520's existing normal-indexer comparison and its postprocessor remain active
and unmodified by this local preparation. No new .157 stage,job,lease,waiter,
reservation or future grant. MTP stays paused and2300PP/37AR remains open.
