<!-- SPDX-License-Identifier: MIT -->
# GLM Q8 mapped-versus-device component prepared offline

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
hash or convert the model. Four distinct layers rotate per role:

| Decode role | Q8 shape K×M | Tensor bytes each | Four-tensor rotation |
| --- | ---: | ---: | ---: |
| KDA output, layers 0/1/2/4 | 8,192×4,096 | 35,651,584 | 142,606,336 B |
| KDA value, layers 0/1/2/4 | 4,096×8,192 | 35,651,584 | 142,606,336 B |
| DSA output, layers 3/7/11/15 | 16,384×4,096 | 71,303,168 | 285,212,672 B |

Each rotation exceeds the 32 MiB cache used by the existing
[same-machine component protocol](GLM53-HC-DECODE.md). Copies are allocated
and released one role at a time; the largest extra weight allocation is
272 MiB. The fixture registers the same complete
file mapping as the provider, times that registration and each role's
allocation/copy separately, and excludes them from HIP kernel events. It
checks every F32 output bit for that activation across mapped and copied
arms before timing.
For each role it records nine paired rounds in alternating arm order, four
tensor launches per arm, two marked warmup rounds and seven retained rounds.
All 54 raw timing samples, including outliers, are emitted as JSON lines.
The [offline report tool](../tools/glm53-q8-placement-report.py) requires 12
exact output records, the full sample grid and a completion marker before
it computes per-role medians; it also hashes the supplied executable. A
copied/mapped ratio below one means the device copy was faster on that
component.

The fixture is built only with the default-OFF CMake option
`LIE_GLM53_Q8_PLACEMENT_FIXTURE=ON`. An isolated local gfx1151 build and the
report tool pass with GPU visibility masked. A catalog-only check confirms all 12 selected
tensor names, types and dimensions. **No GPU or model payload was accessed**
for this preparation, so there is no placement result yet. Running it on
`.157` requires a new coordinated lease and a frozen original-model plan.
The component should be paired with residency/fault counters if available;
the registered and copied pages can have different cache or page residency.
Only a material, repeatable component result warrants an opt-in model-level
placement policy and canonical 128K/256K PP/TG check. A copied-weight policy
must also fit the measured 1M memory envelope before broad activation.
[Local build and source receipt](../evidence/glm53-q8-placement-local-r1/receipt.json),
[existing Q8 role timing](GLM53-Q8-DECODE-TRAFFIC.md).
