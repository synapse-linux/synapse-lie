<!-- SPDX-License-Identifier: MIT -->
# GLM5.3-Flash with the existing antirez compression

Current priority: **first correct GLM generation, then optimization**. The
[complete C17 GPU graph](GLM53-FIRST-GENERATION.md) now generates a correct
first original-weight response on .155, with genuine stop and verified closure. Earlier reuse/performance
candidates below are retained hypotheses, not the active work order.

This worktree starts from Q2 checkpoint
`da66cdfe6d285297718ea73973f550cb61540e3d`, after the IQ2 scalar LDS
component completed and its .157 GPU window was released. The owner
explicitly requested this current-branch fork. Branch:
`feature/glm53-flash-antirez`. The compatibility audit and first C17 loader/state
slice are complete. The newer complete GPU graph now supplies the first real
original-weight answer; this historical catalog audit alone does not qualify it.

The owner authorized implementation with the existing material. Task-owned
`src/gguf.c` and `src/models/glm53.c` now read and bind the original mixed-format
catalog, distinguish trunk/MTP weights and describe KDA/DSA state behind the
existing LIE execution/status and state ABI. Four unchanged core contract/layout
files were materialized from the verified LIE capsule (20435 bytes); no complete
provider, build tree or model was duplicated. The native C17 reader successfully
admits the original .157 model catalog. Debug CTest2/2 and unsuppressed
ASan/UBSan/LSan CTest2/2 pass: 27 catalog/binding cases per suite, every111
truncated prefix of the small parser fixture, and14 state frontiers through1M.
[Owned contracts and reproducible build](GLM53-CONTRACT.md),
[qualification receipt](../config/glm53-loader-state-qualification.json).

The owner-selected model already exists on `192.168.5.157`:
`/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf`.
Read-only stat reports 96505816384 bytes, device54/inode786094 and
mtime1787989371366313995ns. The optional sibling
`GLM-5.3-Flash-Vision-Encoder.gguf` is also present (1127280960 bytes).
The bounded .157 inspection reads the 9515198-byte metadata/tensor catalog,
with a 32MiB upper limit, O_NOATIME and unchanged before/after file identity.
It reads no tensor payload and computes no full-model hash. The model is GGUFv3,
architecture `glm5-next`, source revision
`84c6a6aa9497188e15a635ba793b0f95a79b1033`.

| Format | Tensors | Role in the observed file |
|---|---:|---|
| IQ2_XXS | 86 | Routed expert gate/up |
| Q2_K | 43 | Routed expert down |
| Q4_K | 68 | KDA query/key projections |
| Q8_0 | 450 | Other quantized projections, shared/dense FFN, embeddings/head |
| BF16 | 151 | mHC, indexer and MTP projection weights |
| F32 | 614 | Norms, biases, routing and convolution parameters |

The 1412 tensors contain 89.869GiB of payload. The Q2 filename denotes this
mixed format; there are no Q5 tensors. Preserve it without conversion or
additional lossy formats. Catalog extents are aligned, non-overlapping and
end at the actual file size; this is structural inspection, not payload quality.

The catalog and exact-revision [official configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/84c6a6aa9497188e15a635ba793b0f95a79b1033/config.json)
agree on 26 inspected parameters and the trunk layer order: 45 trunk layers,
34 KDA plus11 sparse-attention layers, one embedded MTP layer, hidden4096,
288 experts/top8, expert width2048, three initial dense FFNs, four mHC streams
and 20 Sinkhorn iterations. Native context metadata is1048576; that is not a
demonstration of memory fit or throughput at1M on .157.

## Compatibility and reuse

The inherited checkout is the Q2 qualification project. Its native C17 core
is a separate frozen source capsule at commit15c60821 with the recorded edits;
the numerical provider derives from official Gufo pinf783fedb. All333 core
files and1032 retained-provider files verify against the inherited manifests.
The parent worktree is read-only reference storage, not this branch's editable
source. The first four task-owned core files are recorded in
[the materialization manifest](../config/glm53-materialized-core.json).

| Area | Current implementation | GLM integration required |
|---|---|---|
| Model admission | Qwen adapter remains Qwen-specific | C17 `glm5-next` catalog/config and exact tensor binder implemented; GPU provider selection still pending |
| Dense Q4_K | Codec exists in routed-expert paths; Qwen dense binder/dispatch excludes it | Original Q4_K KDA Q/K dense dispatch, for decode and prefill |
| Experts | IQ2/Q2/Q8 numerical paths exist |4096/2048/288/top8 geometry, sigmoid router/bias, normalized weights×2.5 and SwiGLU clamp10 |
| KDA | Qwen GDN and its state/history are model-specific | Per-channel KDA gates, three convolution histories and FP32 recurrent state |
| Attention | Qwen GQA/QSA and DeepSeek-specific operations | Zero-RoPE MLA with latent512 cache, pool4 DSA indexer/top2048/tail semantics |
| Hyper-connections | Qwen low-rank mixer | Direct16384→24 BF16 projection and mHC Sinkhorn; examine official Gufo DeepSeek helpers |
| Tokenization/chat | Qwen tokenizer has explicit `qwen35` preprocessing; Qwen chat renderer | C17 `glm4` preprocessing checked on96 original-vocabulary cases; GLM reasoning/tool rendering and generation stop behavior still pending |
| State/cancellation | Existing C17 state layout ABI now reused by GLM | GLM geometry, completed frontier and domain/layout validation implemented; allocation, transfers, cancellation and rollback still pending |
| MTP/vision | Separate Qwen predictor/vision contracts | Embedded layer45 and explicit existing vision sidecar, after text AR qualification |

The GGUF stop IDs are154820/154827/154829. Its padding ID154821 differs from
the official text config's154820: keep this difference visible and resolve it
against tokenizer/template behavior; do not silently normalize the artifact.

The independently downloaded public [antirez reference](https://github.com/antirez/ds4/tree/b1b4ea03645434423e5cb4f39818fdc075e49825)
is the historical selected-port provenance atb1b4ea03. `rocm/ds4_rocm_glm.cuh` contains concrete ROCm KDA
decode/prefill, dense Q4_K and indexer operations; `tests/test_glm53_kda.c`
provides targeted operator checks. These are possible numerical ports and
references, not a replacement HTTP server or an already qualified LIE backend.
The source/license/hash receipts are local audit evidence. No code/artifact is
imported from the sibling CachyOS/DS4 workspace and no DS4 service is changed.

## Next implementation slices

Follow the owner's [ordered reference policy](GLM53-Q2-REUSE.md): **LIE/Qwen →
Gufo (including its antirez DeepSeek port) → kyuz0/ds4 `main-gfx1151`**.
The target and all model comparisons are exclusively GLM5.3-Flash. The ordinary
GLM model is excluded. Inspect common compressed projections, activation/scratch
reuse and phase dispatch in LIE first; document preceding gaps before selecting
Gufo or the Flash-specific kyuz0 path. The latter is audited at4738e702.
Functional/correctness tests may now use .155 and its verified USB catalog;
performance benchmarks remain on .157. This changes future test placement,
not the historical .157 qualification evidence.

1. Completed: bounded C17 catalog/config/binder and state description, with
   explicit unavailable execution capabilities. Preserves original GGUF formats
   and read-only/noatime identity. No full-model mapping or registration yet.
2. Connect the bound original-format dense/expert projections and port KDA/mHC operations
   through a narrow device ABI; use the actual GLM shapes and precision contracts.
3. Add latent MLA/DSA, complete GLM state accounting and text AR execution under
   the existing C17 device owner. Establish one matched original-GGUF reference
   before claiming performance parity. A quantized-codec match alone is insufficient.
4. Qualify physical token IDs, logits/continuations, chat/tool rendering, chunk
   boundaries, cancellation and snapshot continuation. Then measure the unchanged
   agreed benchmark workloads and extend context/concurrency only after those gates.
5. Add embedded MTP and the existing vision sidecar with their own state and
   quality gates. Do not inherit Qwen throughput numbers or its unresolved quality
   qualification as GLM evidence.

Keep LIE's C17 runtime, reactive scheduling and OpenAI protocol ownership;
follow the transitional numerical/backend rules in the canonical
[BACKEND.md](../../../docs/BACKEND.md).
GPU execution and any heavyweight model operations require a new window
under [COORDINATION.md](COORDINATION.md). This branch reserves no GPU.

The Q2 source, patches, build recipes and reports are inherited. Its ignored
build directories and raw evidence remain in `../antirez-compat-audit`;
they were not duplicated into this worktree. Qualified Q2 binaries and
measurements remain references, not GLM qualification. DS4-owned source,
services, caches, model files and evidence must remain unchanged.

[Fork receipt](../config/glm53-flash-integration-fork-plan.json).

## Validation of the preceding audit

The .157 CPU header fixture passes exact catalog/shape parsing, every truncated
prefix, oversized count/string rejection and read-only file identity checks.
The actual model-header command exits 0. All 8 remote evidence files (266462 bytes)
are copied directly and hash-verified; upstream reference text adds about 4 MiB.
No C17 runtime parser, lifetime or metrics code changes, GPU builds/runs, model
conversion, device tuning, dependency installation or cleanup occur.

[Structured audit](../config/glm53-compatibility-audit.json),
[bounded inspector](../tools/glm53-inspect-header.py),
[offline analysis](../tools/analyze-glm53-compatibility.py).
