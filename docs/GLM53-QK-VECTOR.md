<!-- SPDX-License-Identifier: MIT -->
# GLM sparse QK: contiguous F16 tile transfer

The current GLM5.3-Flash sparse PREFILL QK kernel is a two-pass WMMA path
using the original antirez GGUF model. A source review of pinned
[Kyojin DSA](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py)
identified contiguous F16 tile loading as a candidate. The first-party HIP
change packs each lane's query fragment and two key fragments into aligned
16-byte loads and LDS stores. It retains the same query and key half bits,
selected IDs, zero fill, WMMA instructions, score arithmetic and causal
boundaries. This is a numerical-kernel change; no reactive scheduler, C17
graph, model format, persistent state, decode dispatch or public ABI changes.
No Kyojin source or EXL3 artifact is copied.

Before admitting a GPU run, the gfx1151 code object confirmed that looped
`global_load_d16_b16` / `ds_store_b16` become `global_load_b128` /
`ds_store_b128`. Per lane per 64-dimensional pass, eight query and sixteen
key scalar half loads become one query and two key 16-byte loads. Bytes and
four WMMA opcodes remain unchanged; LDS stays 23,296 bytes, VGPR rises
102 to 104, and there are no spills. The static kernel instruction count
changes 427 to 423; this alone does not predict the runtime gain.
[Code-object comparison](../evidence/glm53-qk-vector-r1-preparation/static-analysis.json).

The owner-reserved .155 numerical fixture passes four sparse cases, including
the 128K operator frontier and coupled 2048-token DSA stage. It performs
150,136,532 checks, with zero of 600 sampled FP64 checks outside the existing
threshold, maximum absolute difference 4.478e-6, and exact split selection
and state. The synthetic coupled stage takes 0.282 s here; this is diagnostic,
not original-model throughput. [Actual output](../evidence/glm53-qk-vector-functional-155-r1/command.stdout).

## Original-weight 16K diagnostic

The two saved query-pack reference runs and two new vector-QK runs use the
same physical 16,384 IDs (SHA256
`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`),
eight 2048-token chunks, TG128 greedy autoregressive generation, context
capacity 32,768, cache0, warmups0, one repetition and the same installed
ROCm profiler. The saved reference binary is SHA256
`498ef547da6f70acb40a4c5742c65da8984243448272081685ba89897df916a6`;
both new runs use SHA256
`d450883521781a064f9ee645da8e9be46328fb6718f7ff7aabcd24033de6ebbe`.
References were neither rebuilt nor replayed. All 128 generated IDs match
the saved reference in each new run.

| Metric | Query-pack ref r1 | Query-pack ref r2 | Vector QK r1 | Vector QK r2 |
|---|---:|---:|---:|---:|
| Prefill seconds | 66.724 | 67.175 | 64.193 | 68.676 |
| Prefill tokens/s | 245.550 | 243.900 | 255.230 | 238.569 |
| QK, 2464 calls, seconds | 8.173 | 8.322 | **3.892** | **3.118** |
| Query pack, seconds | 0.237 | 0.226 | 0.234 | 0.232 |
| PV, seconds | 8.094 | 8.094 | 8.107 | 8.749 |
| Routed IQ2 prefill, seconds | 10.467 | 10.493 | 11.523 | 11.207 |
| Q4 prefill, seconds | 3.937 | 3.958 | 4.196 | 4.904 |
| Prefill GPU busy union, seconds | 66.572 | 66.978 | 63.906 | 64.293 |
| Prefill GPU span minus busy, seconds | 0.150 | 0.195 | 0.279 | 4.370 |
| Decode seconds | 12.578 | 14.816 | 17.710 | 29.683 |
| Decode tokens/s | 10.177 | 8.639 | 7.228 | 4.312 |
| Complete job seconds | 84.569 | 87.559 | 114.083 | 106.477 |

The QK kernel saves 4.28–5.20 s relative to the saved references, with
identical 2464 calls. Complete prefill is **mixed**: one new run is faster
than either reference, while the other is slower. In the second new run,
other kernels also slow and the profiled GPU idle interval grows to 4.370 s.
The trace does not identify the cause of that gap. Decode code is unchanged;
its large timing variation is not attributed to QK. Total job time includes
setup and is not a decode or prefill-only measure. No sample has been discarded
or replaced by a median. This is an instrumented .155 diagnostic, not a
canonical .157 rate or evidence of the external Kyojin throughput curve.

Matching greedy IDs to a parent that already contains experimental numerical
paths does not independently qualify logits, long-range state or task quality.
The vector load is retained as a verified QK-kernel improvement; whole-model
prefill and decode gains are **not** qualified. No additional GPU trial is
justified solely by the static result. The next higher-impact source transfer
should first identify which Kyojin or owned-Qwen numerical mechanism attacks
the still costly PV, KDA or routed-expert paths, preserve the original weight
format, and establish a compiled-code and correctness rationale before an
original-model run. The [follow-up source audit](GLM53-KYOJIN-AUDIT.md)
shows why Kyojin's PV split and trailing-ID trim are not sufficient transfers
here and bounds the standalone KDA inverse opportunity.

All three owner-reserved .155 scopes exit child/runner0 and pass independent
strong closure: original model six-stat identity unchanged, owned processes
and groups retired, KFD empty and original lease free. Model trace analysis
also exits0. CPU peaks at 80.875, 95.0 and 95.125 °C, below the agreed
98 °C CPU limit. Start/final peer notifications were attempted, but their
MCP HTTP transport failed; delivery is not claimed. No .157 use or foreign
process, service, dependency, model conversion, tuning or cleanup action
occurred. No own GPU job, handle, lease or waiter remains.

- [Machine-readable trial](../config/glm53-qk-vector-trial.json)
- [First model trace analysis](../config/glm53-qk-vector-model16k-attribution.json)
- [Second model trace analysis](../config/glm53-qk-vector-model16k-r2-attribution.json)
- [Numerical closure](../evidence/glm53-qk-vector-functional-155-r1/strong-closure.json)
- [Model closures r1](../evidence/glm53-qk-vector-model16k-155-r1/strong-closure.json) and [r2](../evidence/glm53-qk-vector-model16k-155-r2/strong-closure.json)
