<!-- SPDX-License-Identifier: MIT -->
# Flash projection binding and phase coverage

The existing native C17 graph fixture now checks exact weight identity and
phase-specific dispatch for the complete greedy trunk. The captured catalog
supplies names, original offsets, formats, shapes and extents independently of
the production role enum/binder. Fake registration/views retain mapping identity
and absolute offsets; no tensor content is read or arithmetic evaluated.

The original catalog contains these810 projection tensors, including the final
vocabulary head:

| Original stored format | Tensor count | Candidate PREFILL | Candidate DECODE |
|---|---:|---|---|
| Q8_0 |440| Qwen MMQ/group/head paths;68 K128 low-rank direct F32 projections; final Qwen vector head | Original Qwen singleton/paired vectors;22 head projections use distinct packed head rows |
| Q4_K |68| Qwen grouped Q/K MMQ | Original paired Qwen Q/K vectors |
| IQ2_XXS |84| Grouped expert gate/up MMQ using device maps | Original expert gate/up vectors using device IDs |
| Q2_K |42| Unique-input expert down MMQ | Original decode-only four-row expert down vector |
| BF16 |134| Original-format grouped mHC/indexer arithmetic | Original-format F32-activation scalar mHC/indexer arithmetic |
| F32 |42| Original router arithmetic grouped over tokens | Original router arithmetic |

Counts refer to weight tensors, not expert selections, head count, launches or
execution time. Each routed weight contains288 experts; each DSA head weight
contains64 heads. Token embedding is a separately checked lookup. Pool APE,
normalization, convolution/state operators, MTP layer45 and vision are excluded
from this projection inventory. Their exclusion does not qualify or implement
those separately tracked features.

For a completed dense frontier at or below2048, the graph invokes788
projections including its final head. The22 index-query/index-weight projections
are required only above2048; an indexed frontier invokes810. A4099-token
prefill in2048/2048/3 blocks invokes2406 projections:787+809+809 trunk bindings
and one final vocabulary head. These are repeated binding invocations, not2406
distinct model tensors. A one-token prefill still requires PREFILL dispatch.

The fixture expands grouped descriptors individually and checks the exact
catalog tensor and the expected phase-specific private host entry. A shape-only
match cannot substitute another role/layer, an embedding for the vocabulary
projection or a generic scalar path for candidate MMQ. Nine existing successful
graph sequences cover multiblock prefill, resumed suffixes and mixed phases
across the2048/pool4 boundary.

Six negative cases swap only fake view offsets for equal-size Q/K, Q across
layers0/1 and F_B/G_B, in both phases. The real C17 session receives a mock
binding failure, drains, poisons and preserves all154880 caller logits and its
public frontier. Previous dimension/call-count checks did not inspect those
offset identities.

Focused candidate/default CTest2/2 and native ASan/UBSan/LSan2/2 pass, leak
detection enabled without suppressions. Graph4843967/lifetime45 checks include
the retained publication/resource/state cases. The six unrelated native
controls are hash-verified and reused. All35 production model source files,
21 selected Qwen numerical files,333 frozen benchmark files and34 non-fixture
artifacts remain unchanged. No new build directory or device compilation is
introduced. One initial build command used nonexistent target names and exited2;
the corrected existing targets build successfully. This is not a numerical
failure. Commands and intermediate successful fixture results are retained.

[Source hashes, commands and native receipt](../config/glm53-weight-bindings-qualification.json).
This closes a host invocation-coverage gap. It establishes no GPU arithmetic,
persistent device-state values, activation quality, original-model correctness,
memory fit or rate. The latest canonical .157 graph remains the partial
head-only sample, PP8.885479445/TG3.775221353. Subsequent full2048 components
and one original-weight optimized2048→128 sequence pass on the owner-reserved
.155. An actual unchanged-binary ROCm trace independently matches788 prefill
and810 per-step projection invocations, while identifying the serial decode
DSA selector as61.403% of decode kernel time. Kernel counts do not check tensor
offsets or promote independent quality/long-context/.157 performance.
[Actual runtime paths and costs](GLM53-RUNTIME-ATTRIBUTION.md).
