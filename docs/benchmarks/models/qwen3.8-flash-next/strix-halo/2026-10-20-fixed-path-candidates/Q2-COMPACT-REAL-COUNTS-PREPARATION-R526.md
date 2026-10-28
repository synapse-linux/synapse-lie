<!-- SPDX-License-Identifier: MIT -->
# Q2 compact transport on retained real counts — R526 preparation

Status: source implemented, client linked and CPU contracts checked. No new
GPU launch, model inference, timing or normal selection. R509 stays selected;
MTP remains paused and the approximately 2300 PP / 37 AR target stays open.

R525 qualified bit-identical compact Q2 transport and found uniform duration
+3.2964% (0/6 faster), skew -1.8001% (6/6 faster, both orders favorable).
Retain that useful result. Two synthetic patterns cannot justify a normal
routing cutoff. The next comparison uses all 48 retained model count sets
and the exact original C17 down-map prefixes, without fitting a selector.

## Scope and what is actually shared

The metadata is an earlier 2048-token Qwen Q2 capture, not a current R509
route observation. Its SHA256 is
`aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee`.
Every bank has 512 experts and 20480 routed slots. There are 503..705 down
tiles per bank, 28956 total; the largest expert has 1024..2046 live rows.
The R525 synthetic skew stopped at 97 rows. Counts and encoded maps are real
retained metadata; weights, activations and reverse-slot permutations are
synthetic. Actual model gather locality is unknown and no quality claim follows.

The existing C17 `lie_qwen_route_prepare` and fixture build the maps/bounds;
the normal and sanitizer tests compare all 28956 down descriptors, 983040
live slots, tails and failed-update preservation. No alternative routing
implementation is added to the engine. The qualifier reuses the exact native
and compact numerical objects from R525; neither numerical object recompiles.
Both complete linked images are byte-identical to the already qualified ones.
Original Q2 decoder, full-array writer, 16-bit bulk checker and encoded FP64
oracle are reused. No numerical kernel, production caller or precision changes.

## Planned complete qualification

The new client runs 48 complete Q2-down operators over distinct encoded banks.
It retains the previous real-count qualifier's exact-reference protocol:
48 full baseline array pairs, 3 changed-input graph pairs and 384 explicit
references after full comparisons to those baselines. The 435 logical pairs
therefore contain 51 unique full pairs and 1632 encoded FP64 witnesses, rather
than copies of unchanged timed arrays. The third changed graph uses all-zero
input and requires complete zero output.

Actual graph validation covers 96 nodes, 95 edges, 1152 borrowed arguments,
both numerical entries and every original per-bank grid. There are 18 invalid
binding refusals. Eight balanced AB/BA pairs contain 2 declared warm pairs and
6 measured pairs; each arm has 2 conditioning passes and 3 timed complete
48-operator passes. These will be component timings, not model PP/TG.

Planned device allocations are 25958101680 bytes, including 15854470656 bytes
of distinct synthetic encoded banks. CPU canonical outputs add 5036362848
bytes. The exact uncompressed archive is 10702288044 bytes; compressed size
is not predicted. These are source budgets, not GPU memory-fit, traffic,
bandwidth or occupancy measurements. Keep full arrays remotely and collect
metadata locally, then replay the frozen full-array review on CPU.

Four final CTests pass, including the ASan/UBSan/LSan C17 executable and seven
new Python reader tests. Sixty-seven parser/binding/header refusals pass;
an additional actual reader process exits 1 as required for missing numerical
artifacts. Fabricated graph metadata in CPU tests is explicitly not GPU proof.
Local compilation uses two jobs, reduced priority and GPU masking; CPU peak
84.750 C, below the 98 C local limit. No dependency is installed.

The initial reader test exits 1 because a timing's route string was counted
as a second event selector. Require a true boolean for the route event;
all original numerical oracles remain untouched. The initial source/failure
and initial CMake build recipe remain retained. Adding reader registrations
leaves the linked executable and numerical objects byte-identical.

The portable data generator is
`tools/qualification/generate-q2-compact-real-counts.py`; pass the retained
JSON as `--source` and a new header path as `--output`. The private CMake
project accepts its directory as `LIE_Q2_REAL_DATA_DIR` and its exact SHA256
as `LIE_Q2_REAL_DATA_HEADER_SHA256`, plus the audited parent/candidate object
paths and hashes. It fails closed on mismatches; no root CMake flag is added.

## Remaining

Freeze a bounded R527 scope against the fresh latest release after resource,
registry, boot, KFD, model-stat and thermal checks under standing user authority.
Use an admission RAM floor appropriate to the roughly 26 GB device and 5 GB
CPU-output budget. Require complete actual arrays/FP64, graph arguments/edges,
loaded images, all timing samples, exact saved-array CPU replay and external
retirement. Only a useful measured envelope proceeds to the shared C17 model
caller and unchanged PP2048/TG128 corpus-walk and AR guards. R525 remains the
last GPU release; R526 creates no .157 stage, job, FD, lease, waiter, reservation
or future grant.
