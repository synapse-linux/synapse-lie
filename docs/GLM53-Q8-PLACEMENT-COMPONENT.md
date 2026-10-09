<!-- SPDX-License-Identifier: MIT -->
# GLM Q8 mapped-versus-device component prepared offline

The original-model .157 r1 component is now complete. All 28 F32 output
pairs are exact and all 126 raw timings are retained. Large Q8 roles show
no consistent copied-weight gain; the apparent 31–34% shared-expert copy
regression in the primary arm medians is confounded by measurement order.
See the [complete result and same-order table](GLM53-Q8-PLACEMENT-RESULTS.md).
The preparation and static gate below remain historical context.
The post-run report tool uses schema v2 for future windows, exposing
same-order medians and the unstratified ratio separately. The r1 window's
frozen v1 report is preserved byte for byte; see the
[v2 replay receipt](../evidence/glm53-q8-placement-report-v2-offline-r1/receipt.json).

The saved decode trace establishes substantial time in native ROCm Q8_0
vector kernels, but it cannot separate arithmetic from delivery of packed
weights. The original provider registers the complete GGUF mapping with
`hipHostRegisterMapped`; its Q8 tensors are device views of that mapping.
This prepared component varies only their placement: the same retained Qwen
Q8_1 packer and Q8_0 vector kernel read either that registered view or an
untimed byte-exact `hipMalloc` copy. It does not change quantization,
arithmetic, row grouping, output shape or the deterministic synthetic F32
activation shared by both arms. Offline device
image extraction confirms that the fixture's 812-byte Q8 vector function is
byte-identical (SHA256 `9dd89c905119532181c5524003088bcebfa7687881c96abc8960448ae9989896`)
to the plan-verified saved `.157` control. This proves compiled function
identity, not runtime rate or memory behavior.

`test_glm53_q8_placement_gpu ORIGINAL_GGUF` uses the C17 GGUF catalog and
payload APIs, verifies each original tensor's type, dimensions and byte
extent, and checks the mapped file identity again at the end. It does not
hash or convert the model. Several original tensors rotate per role; the
single vocabulary-head tensor already exceeds the cache-sized working set:

| Decode role | Q8 shape K×M | Tensor bytes each | Timed weight set |
| --- | ---: | ---: | ---: |
| KDA output, layers 0/1/2/4 | 8,192×4,096 | 35,651,584 | 142,606,336 B |
| KDA value, layers 0/1/2/4 | 4,096×8,192 | 35,651,584 | 142,606,336 B |
| DSA output, layers 3/7/11/15 | 16,384×4,096 | 71,303,168 | 285,212,672 B |
| Shared FFN gate/up/down, five layers each | 4,096×2,048 or 2,048×4,096 | 8,912,896 | 44,564,480 B per role |
| Vocabulary head | 4,096×154,880 | 674,037,760 | 674,037,760 B |

Each timed weight set exceeds the 32 MiB cache used by the existing
[same-machine component protocol](GLM53-HC-DECODE.md). Copies are allocated
and released one role at a time; the largest extra weight allocation is
0.628 GiB. The fixture registers the same complete file mapping as the
provider, times that registration and each role's
allocation/copy separately, and excludes them from HIP kernel events. It
checks every F32 output bit for that activation across mapped and copied
arms before timing. For each role it records nine paired rounds in
alternating arm order, one
launch per tensor in the role's weight set, two marked warmup rounds and
seven retained rounds. All 126 raw timing samples, including outliers, are
emitted as JSON lines. The
[offline report tool](../tools/glm53-q8-placement-report.py) requires 28
exact output records, the full sample grid and a completion marker before
it computes per-role medians; it also hashes the supplied executable. A
copied/mapped ratio below one means the device copy was faster on that
component.

The fixture is built only with the default-OFF CMake option
`LIE_GLM53_Q8_PLACEMENT_FIXTURE=ON`. An isolated local gfx1151 build and the
report tool pass with GPU visibility masked. A catalog-only check confirms
all 28 selected tensor names, types and dimensions. **No GPU or model
payload was accessed**
for this preparation. The later .157 result is linked above. Running it on
`.157` required a new coordinated lease. The
[original-model r1 plan](../config/glm53-q8-placement-157-r1-plan.json) now
pins the existing fixture binary and one component command. Plan-specific
NON USE requests were queued to the three peer owners and all three exact
replies were observed. Fresh five-FD admission, execution, independent
review, strong closure and three final notices are recorded in the result.

The [offline priority join](../config/glm53-q8-placement-priority.json)
cross-checks all 19 roles in the saved original-model 16K/TG128 decode trace
against the catalog's unique encoded bytes. The seven sampled roles account
for 3.229 s of the 4.252 s Q8 kernel time after excluding one 1.403 s DSA
outlier **only for diagnosis**. The original decode time (17.685 s), PP/TG
results and outlier remain intact. If every tensor in those seven roles were
copied, the additional allocation would be 5.006 GB (4.662 GiB), not the
fixture's 0.628 GiB maximum. Their time is an absolute zero-cost diagnostic
ceiling of 18.26% of saved decode, not a predicted saving from copying.
At 1M, subtracting 5.006 GB from the nominal memory arithmetic does not
establish usable HIP headroom or fit.

| Selected roles | Unique encoded bytes if fully copied | Saved nonoutlier Q8 kernel time |
| --- | ---: | ---: |
| KDA output + value | 2,424,307,712 | 1.533 s |
| Shared FFN gate + up + down | 1,123,024,896 | 0.806 s |
| DSA output | 784,334,848 | 0.511 s |
| Vocabulary head | 674,037,760 | 0.379 s |

The component should be paired with residency/fault counters if available;
the registered and copied pages can have different cache or page residency.
Only a material, repeatable component result warrants an opt-in model-level
placement policy and canonical 128K/256K PP/TG check. A copied-weight policy
must also fit the measured 1M memory envelope before broad activation.
[Expanded local build and source receipt](../evidence/glm53-q8-placement-local-r2/receipt.json),
[existing Q8 role timing](GLM53-Q8-DECODE-TRAFFIC.md).
