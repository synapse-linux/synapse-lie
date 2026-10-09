<!-- SPDX-License-Identifier: MIT -->
# GLM routed activation staging for short expert buckets

`LIE_GLM53_ROUTED_SKIP_PADDED_ACT=ON` is an opt-in, default-OFF PREFILL
candidate for the original antirez IQ2 gate/up and Q2 down kernels. It leaves
GGUF bytes, expert assignments, selected rows, WMMA arithmetic, accumulated
outputs and DECODE policy unchanged. Kyojin's general lesson is to avoid
staging data that a matrix tile cannot consume; the change is implemented in
LIE's original-format reader and does not import EXL3 code.

The existing `compact_bounds` pads each expert bucket to 16 rows and makes
BN64 pair and BN48 down tasks. `RoutedF16GEMMKernel` already skips WMMA for
complete 16-row token tiles past the bucket end through `live_tok_tiles`, but
its activation stage still writes zero fragments for those tiles to LDS on
every K step. The candidate sets their `a_slot` to -1, so the existing store
guard omits those writes. The option follows the same compile-time guard as
`live_tok_tiles`: separate IQ2 kernels still consume complete token tiles
and retain their zero writes. Since bucket boundaries and task starts are
both multiples of 16, every activation LDS element consumed by a live WMMA
tile is still written. Intra-tile padding for an incomplete 16-row tile
remains unchanged.

The saved original-model count probe has 336 calls, each with 16,384 expert
assignments over at most 288 experts. The number of live 16-row tiles is at
most `floor((16384 + 15*288)/16) = 1294` per call. The observed mean task
lists reserve 1,695.44 BN64 pair tile slots and 1,515.27 BN48 down tile
slots; therefore at least 401.44 (23.7%) and 221.27 (14.6%) of those slots
are complete unused 16-row tails in the mean call. This is a bound on
**candidate activation LDS stores**, not a throughput estimate. The original
expert distribution is not preserved, so the exact omitted write count is
unknown. Weight decode and live WMMA remain the dominant work.

Two matched gfx1151 Release builds of the routed target exit 0/0. The active
BN64 IQ2 pair and BN48 Q2 down bodies keep respectively 1,866/2,916 static
instructions, 102/96 VGPR and zero private bytes in both arms; static LDS
store counts remain 21/29. The corrected code object changes only three of
twelve device functions; separate IQ2 functions are byte-identical. The
differences are in predicates that guard the activation fetch/store. These static counts cannot
measure dynamic skipped stores or runtime speed. The CMake-wired numerical
fixture builds offline; focused compact and batch layout CTest passes 2/2.
The saved fixture is
`run/glm53-routed-pad-lds-r1/numeric-ready/test_glm53_numeric_gpu`, SHA256
`26bdeef460973580934dd1be2004d46b748498f5e5dff4f00a39e7c3e6273db5`.
It has **not** run on a GPU. [Code-object, build and count evidence](../evidence/glm53-routed-pad-lds-local-r1/static.json).

An initial version also suppressed writes in the separate IQ2 specialization,
which does not have the WMMA tail guard. Source review found that correctness
issue before any GPU run; the corrected version above excludes it. The
initial static record and the superseded, unrun fixture hash are preserved
with the evidence, and the old fixture was replaced.

The next admitted GPU window must first run that fixture with
`--compact-experts-only`, preserving its original-format array/error checks.
Only a passing numerical result justifies a matched original 16K/TG128
component and whole-prefill comparison on the same host and physical IDs.
The current Core-19 `.157` window has GLM exact NON USE through all four final
notices; this preparation is not a GPU reservation or performance claim.
