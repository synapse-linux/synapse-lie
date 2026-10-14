<!-- SPDX-License-Identifier: MIT -->
# Kyojin mpw2x live-tile specialization for original IQ2

The selected original GLM IQ2_XXS gate/up prefill kernel has an eight-token-tile
BM128/BN128 body. It computes `live_tok_tiles` once per expert CTA, then guards
each unrolled token tile in every K stage. The earlier selected-bin profile
attributes 6.382 seconds per physical-16K request to routed IQ2; it predates
the latest 481.909-tok/s sparse-PV composition.

Pinned Kyojin `mpw2x` [source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L1024)
has an optional `OPT32` mode. It selects separate K loops for 6, 7 or 8 live
row groups outside the K loop, retaining a dynamic fallback. The
[local prototype patch](../experiments/glm53-iq2-live-tiles-mpw2x.patch)
applies the same control-flow idea to LIE's *original* IQ2_XXS reader and
existing eight-token-tile output. It does not import EXL3 decoding or alter
the model representation.

The prototype compiled with GPU visibility masked for gfx1151. Its
[static receipt](../config/glm53-iq2-live-tiles-static-20261013-r1.json)
shows the selected IQ2 device body grows from 19,792 to 30,288 bytes and
143 to 256 VGPR/thread, without reported spills. The 32→116 static WMMA
count includes all four mutually exclusive branch bodies; it is **not** the
executed WMMA count. The generic-lambda form also changes four other routed
device bodies, although they keep their original runtime loop. That prevents
attributing a whole-model comparison solely to IQ2 specialization.

The next build isolates that prototype behind the default-OFF
`LIE_GLM53_IQ2_LIVE_TILES` option. The specialized body lives in a separate
HIP translation unit and is called only by the original-IQ2 BM128/BN128
batched-prefill route. The existing routed object retains all 17 device
functions byte-for-byte between the GPU-masked control and candidate. The
candidate adds exactly one original-IQ2 device kernel; its object has 256
VGPR/thread, 42,240 bytes LDS/CTA, zero reported register spills, and 116
static WMMA sites across mutually exclusive branches. The original selected
body remains 143 VGPR/thread, 19,792 bytes and 32 static WMMA sites.
[Audited build pair](../config/glm53-iq2-live-isolated-codegen-20261013-r1.json).
The whole `synapse-lie-bench` binaries link and have distinct build IDs.

The static build alone established no throughput result. At a 2048-token
chunk, top-8 routing over 288 experts yields only 56.9 assignments per expert
*on average*, roughly four 16-row groups. The learned router is uneven, so a
direct original-model histogram was collected below before the performance
comparison.

The selected-profile build now offers a separate
`LIE_GLM53_IQ2_LIVE_HISTOGRAM=1` diagnostic. It copies the already computed
padded expert boundaries after route preparation, counts actual live
16-row groups for each BM128/BN128 task in C17, and prints one JSON event per
routed prefill call. The [summary tool](../tools/glm53-summarize-live-histogram.py)
aggregates those events and reports the fraction of tasks with six, seven or
eight live groups. Its [GPU-masked build receipt](../config/glm53-iq2-live-histogram-local-20261013-r1.json)
records 17 byte-identical routed device functions versus the untraced parent,
and focused ASan/UBSan CPU histogram and parser tests pass. The opt-in host
copy synchronizes the GPU stream, so that diagnostic run is not a performance
sample.

The older [original-model routed-count probe](GLM53-ROUTED-CAPACITY.md)
uses the same 16K physical IDs and reports only total live pair/down tasks
per call (mean 423.86 pair tasks at the older 64-row tile). It does not save
per-expert boundaries or the 16-row-group distribution. Those aggregate
counts cannot establish how many BN128 IQ2 tasks enter the 6/7/8-group
branches; the direct histogram below supplies that missing distribution.

The paired binaries were compared with the original physical-16K
C1/chunk2048/TG128/cache0/no-MTP contract. The 256-VGPR body could lower
occupancy, but this experiment did not isolate that as the cause of the loss.
Kyojin also keeps `mpw2x` opt-in; its published throughput cannot be assigned
to this one mode.

## Original-model task frequency

The one-request [diagnostic](../config/glm53-iq2-live-histogram-core16k-157-20261013-r1-results.json)
ran on `.157` with the original 16,384 physical token IDs, eight 2K prefill
calls, C1, cache off and MTP off. It emitted 336 reviewed routed histogram
events covering 94,450 nonempty original-IQ2 tasks. The live-tile counts for
one through eight groups were 30,070 / 12,372 / 8,201 / 6,003 / 4,741 /
3,525 / 2,771 / 26,767. Thus **33,063 tasks (35.006%)** enter the 6/7/8
cases from Kyojin's `mpw2x` split. The eight-group case alone accounts for
28.340% of all tasks. The earlier per-expert mean did not predict this skew.

The diagnostic copies device boundaries to the host and synchronizes the
stream, so its PP/TG timings are deliberately excluded. Both collection
manifests, independent review, strong closure, five-FD release and two
external keeper scans passed. This frequency justified the matched screen;
it did not predict its result.

## Original-model performance screen

The [four-request ABBA comparison](../config/glm53-iq2-live-tiles-core16k-157-20261013-r1-results.json)
used the same 16,384 physical token IDs, eight 2K prefill calls, C1,
cache off, MTP off and 128 ordinary AR output tokens for both arms. The
control reached **483.915 PP tok/s** and the 6/7/8-tile candidate reached
**460.182 PP tok/s**, a **4.904% regression**. Ordinary AR TG was
14.953 versus 14.936 tok/s on unchanged decode dispatch. Both candidate PP
samples lost to both controls. The option stays OFF; the selected
481.909-tok/s four-wave PV checkpoint remains unchanged. Command exits,
independent review, all 77 collected hashes, strong closure, five-FD release
and external keeper scans passed. No numerical quality gate was used.

The branch frequency and static resource difference do not establish why the
candidate lost. A narrower eight-tile-only form would cover 26,767 of the
94,450 observed tasks (28.340%) without duplicating the six/seven branches.
An [eight-only source patch](../experiments/glm53-iq2-live8-only.patch)
compiled with the same gfx1151 Release flags and GPU visibility masked.
Its [static audit](../config/glm53-iq2-live8-static-20261013-r2.json)
reports **191 VGPR/thread**, 42,240 bytes LDS/CTA, zero reported spills and
23,188 body bytes. That is narrower than the rejected 6/7/8 body's
256 VGPR and 30,288 bytes, but still exceeds the selected body's 143 VGPR
and 19,792 bytes. The 60 static WMMA sites span two exclusive branches;
they are not executed work. This patch is an object-only experiment and has
not been linked into a complete bench or measured with original weights.
A full-model test needs an isolated opt-in build and matched request; if it
also loses, return to decoder/scale and activation traffic on the already
reached original-IQ2 path.
