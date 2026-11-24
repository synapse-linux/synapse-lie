<!-- SPDX-License-Identifier: MIT -->
# Private exact indexer mask word publication: R824–R826

Continuation: the [R830–R832 actual build report](INDEXER-WORD-ACTUAL-BUILD-R832.md)
closes compiler/CTest/static gates and identifies the remaining device checks.

The next private candidate removes redundant mask initialization and per-bit
atomic publication, without changing the actual score/rank algorithm. Every
wave owns one complete32-key word. It combines above-threshold bits with the
lowest-index threshold ties;only words beyond the live key extent are zeroed.
The original all-ones behavior when complete<=budget is retained. Both ballots
execute in every lane before the word-owner branch. All block barriers stay.

One shared C17 inline integer body is compiled for native fixtures and included
by the private HIP source. It has no float operations,type narrowing,model
forward,allocation or callbacks. The GPU enqueue stub reuses existing C17
span/shape validation. Three source substitutions reverse exactly to the pinned
MIT Gufo-derived mark body;histogram window/clipping/refinement bytes are exact.
No production provider/selector is changed. The private kernel is not admitted.

## Actual local results

Normal C17 and ASan/UBSan/LSan1 each pass2162688 word cases and512 complete
synthetic mask rows covering4664320 score-bit inputs. Independent complete-row
sorting preserves descending score bits and lowest-index ties. Empty/bypass,
31/32/33-key tails,capacity endpoints,all-equal/unique/quantized/subnormal-bit
patterns,partial ties,guard words and three wrong-result controls are included.
The identical header also compiles/runs as C++20. CPU peak64.875C
under98C. These are integer publication fixtures,not GPU threshold/score or
original-model qualification. No local CTest executable is available;no CTest
or HIP compilation is counted. Five changed-source and six metadata controls
refuse malformed inputs. The two instruction-coverage controls refuse a missing
real return/tail and a wrong symbol.

The exact qualified native image is embedded in both R821 clients. Full
ELF-extent disassembly reproduces1270 packets
in6328 bytes:45VGPR/32SGPR/17456LDS/zero scratch,
wave32/WGP. There are2 static global
atomic-OR sites and13 static barrier sites.
These are static counts,not dynamic frequency,occupancy or a contention proof.
No current-model loaded-mark-image capture is claimed by this local audit.

At the qualified256K geometry,the native full-clear loop logically writes
201523200 bytes per2048-token chunk across12 sparse
layers. The candidate tail-only clear writes936192
bytes;200587008 redundant logical write
bytes are removed. Final output words are still written completely. These
source counts are not measured DRAM transactions or a speedup. Native measured
mark cost79.072625ms belongs to the closed selected R757 control trace.

## Preserved local failures and remaining gates

R824 stops with actual exit1 before C17 compilation because optional YAML was
absent. No dependency is installed. R825 reuses successful native notes and a
restricted dependency-free metadata reader;it stops with actual exit1 because
its negative fixture removes only printed alignment padding,which is valid.
R826 reuses the successful disassembly and corrects only that fixture to remove
real function instructions. Full function bytes remain the checked scope.
Original commands/exit codes/sources are retained;no successful suite or GPU
run was repeated to repair these two local preparation issues.

Next gates,after the existing R822 window releases:actual private HIP compile,
matched ABI/resource/full-image audit,independent complete score/mask/rank/tie/
causal/tail arrays and changed-input graph refresh,then balanced full score+mark
timing across context regimes. Only a qualified positive may reach a separate
original-model phase/context gate and normal delivery. R757 remains selected;
R822 inputs are unchanged. No model throughput,quality gain,promotion or future
GPU grant is implied. MTP optimization remains paused.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r824-indexer-word-mark-preparation/`,
`r825-indexer-word-mark-preparation-retry/`and
`r826-indexer-word-mark-preparation-coverage/` in the same parent directory.
Prepared source SHA256:`2c65f62718aa3a13da3f45381543a4214a2ff354a62849323cecf72c3d9e0e89`.
