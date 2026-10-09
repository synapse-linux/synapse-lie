<!-- SPDX-License-Identifier: MIT -->
# ModelOpt TP1 text source correspondence

## Checklist for the patched ModelOpt text path

This checklist concerns the ModelOpt/NVFP4 TP1 path under conversion, not the
versioned recipe's default Vontra MLX checkpoint. The exact patched checkpoint
identity and its tensor-header inventory have not yet been bound to this ledger;
until then, a conditional format branch cannot be called selected for that
checkpoint. "Source wired" means that the C17/CUDA caller exists, not that its
algorithm has passed the complete 1:1 gate.

The imported recipe and the local recipe configuration observed on `.158`
both default to the Vontra MLX checkpoint. That default does not identify the
different patched checkpoint requested for this ledger; its exact `MODEL_ID`
or directory is still needed to bind the selected branches. A read-only
top-level inventory of `.158`'s standard Hugging Face hub cache on 2026-10-09
found only the Vontra MLX Qwen Flash Next directory; it did not inspect other
model paths or payloads. A bounded name search found no other matching model
directory, and the recipe's expected `.env` file is absent. Read-only inspection
of the historical TensorFold container found that it mounts this same standard
Hugging Face cache, with no additional model mount. These observations still
do not identify every possible checkpoint path. The native CUDA
launch wrappers use host-thread-local attribute flags because LIE can call
them from concurrent C workers; this changes no numerical device body.

| Part | Current source status | Remaining 1:1 gate |
| --- | --- | --- |
| NVFP4 QMM/reduction, FP4/FP8/MXFP8 prompt GEMM, FP4-to-FP8 staging, W8 prompt and routed expert kernels | Their pinned CUDA device bodies are byte-identical in LIE; C17 owns shape and launch dispatch. | Bind the patched checkpoint's selected shapes, layouts, arguments and every call site; compare generated/numerical behavior. |
| Shared FP4 split policy/reduction | The 1,060-case shape differential has zero mismatches after the split override correction; the split-reduction tile/warp geometry now matches the pinned launch. | Confirm the selected shared weight representation, kernel arithmetic and complete face dispatch. |
| BF16 GEMM and shared FP4 GEMM | C17/CUDA translations exist with the original source-level shape and K-slice policies. | Finish operation/precision/staging correspondence for the actually selected shapes; these translated bodies are not byte-identical to Triton. |
| BF16 hyper-connection activation | The BF16 down projection now feeds its F32 result directly to the divide-then-BF16 activation/inject path, as `_readout_b16` and `glue._hc_act` do. The separate QMM path retains its prior input rounding. | Compile the changed CUDA source and compare activation/inject bytes on selected original-weight rows. |
| Weight load and resident preparation | Ordered embedding, layers, mixer/head, PLE, HC, branches and MoE have C17 owners and CUDA preparation calls. Raw numeric E4M3 casts now follow the source's BF16/F32 conversion branches where permitted. | Inventory the patched checkpoint's names/dtypes/shapes, then match every selected cast, pack, scale, padding, norm convention and face branch to `weights.py`. Compile and compare the new CUDA cast on selected rows. |
| Forward, State and sampling | Serial text stage, PLE, HC, GDN/attention, MoE, finish, commit, prefill/decode and sampling are connected to the shared C17 runtime/benchmark. | Complete the source-by-source map of selected numerical operations, state transitions, dispatch and callback/graph decisions; correct concrete differences it finds. |
| Source-matched PLE storage | ModelOpt's pinned `ple_nvfp4` selects mapped tables and refuses SSD. | Keep mapped mode for a 1:1 comparison. LIE's optional SSD route needs separate qualification as an extension. |
| Latest integrated executable | A prior ModelOpt text target linked on the dedicated Spark. | Build the latest source, including the later FP4 corrections, after functional source closure; that earlier link is not evidence for the current tree. |
| Original-weight acceptance and performance | No matched ModelOpt original/native State/logit or PP/TG result is recorded. | After source closure, run one grouped equal-input comparison, then matched long-context and concurrency performance on the same checkpoint/configuration. |

MTP and vision are owned by other forks. The source conversion gate is the
complete selected operation/dispatch correspondence and correction of any
differences, before the postponed grouped GPU comparison.

Scope: TensorFold `17c73e189f5e6a5304cda7ea37f086f9c49b4788`, its
ModelOpt checkpoint, one GPU, prepared physical token IDs, serial text AR.
This ledger records inspected source decisions. It is not a claim of GPU
execution, numerical equality or matched performance.
Pinned `weights.py::ple_nvfp4` rejects SSD tables for this checkpoint; LIE's
opt-in SSD mode is an extension and must be evaluated separately. Mapped PLE
is the source-matched default.

| Pinned source | Native source | Source correspondence and remaining gate |
| --- | --- | --- |
| `weights.py::load` | `cuda_modelopt_cold.c`, `cuda_modelopt_text_load.c` | Ordered embedding, layers, mixer/head, two-layer read-ahead and eight-layer allocator release are present. Individual tensor casts, packing and every face's selected branch still need a completed per-tensor comparison. |
| `weights.py::dense/face` | `cuda_qwen_weight_prepare.c::modelopt_face` | Adjacent same-kind FP8-block/BF16 parts form runs; MXFP8 cannot mix with block FP8; all-MXFP8 parts concatenate before packing. BF16 parts are cast and stacked, MXFP8 runs resolve the original inclusive `[3,134]` prompt predicate, and block-FP8 head retains its lane choice. The CUDA pack bytes and generated matmul remain unqualified. |
| `weights.py::moe_nvfp4` | `cuda_qwen_weight_prepare.c::lie_cuda_qwen_modelopt_routed_prepare` and `modelopt_face_moe_prepare` | Main routed gate/up/down projections are loaded as per-expert NVFP4 codes, block scales and global scales; gate and up are stacked before the grouped expert path. Shared plain or face linears are prepared separately. Exact pack/output numerical comparison remains open. |
| `forward.py::stage` | `cuda_modelopt_step.c`, `cuda_modelopt_stage.c` | Physical IDs, n-gram rows and fault descriptors stage on the CUDA stream; one event protects all three pinned-buffer loans. Ordinary full-keep prompt chunks wait for that event before the next staging copy. CUDA execution remains unverified. |
| `forward.py::compute` | `cuda_modelopt_compute.c` | Embedding, ordered layers and final mixer/head are submitted on one stream. The Python optional vision/features and multi-rank paths are outside this TP1 text scope. |
| `forward.py::_pre_moe/layer_forward` | `cuda_modelopt_layer.c` | Previous MoE writeback precedes PLE; attention HC, GDN/attention branch, MLP HC and new MoE follow in source order. PLE consumes the previous fault guard. Numerical bodies and generated instruction choices remain to be compared for the selected checkpoint. |
| `forward.py::_readout_b16`, `glue.py::_hc_act` | `cuda_modelopt_hc.c`, `hc.cu::act_scalar` | Python keeps `bf16.matmul(..., f32=True)` in F32 through division by stream count, then rounds to BF16 for SiLU and inject sigmoid. The native BF16 route now does likewise; it previously rounded the F32 down output before division. The changed CUDA kernel remains uncompiled and numerically unqualified. |
| `forward.py::ple_block` | `cuda_modelopt_ple.c`, `cuda_modelopt_bind_ple.c` | BF16 n-gram rows feed BF16 key/value projections, then PLE gate and convolution update the stream and tail. The selected table scale and previous MoE guard reach the bound GPU stages. Exact table-row and kernel outputs remain unverified. |
| `forward.py::gdn_block/_prefill_chain` | `cuda_modelopt_gdn.c`, `cuda_modelopt_bind_serial.c` | Projection precedes the serial GDN chain; prefill writes recurrent State and shifts convolution windows, including the interior Cut's bank choice. Decode leaves State commit to `commit`. Exact recurrent arithmetic and State bytes remain unverified. |
| `forward.py::attn_block` | `cuda_modelopt_attn.c`, `cuda_modelopt_bind_serial.c` | Projection, preparation, optional QSA pool/select, prompt attention tiles, gate and output projection follow the source sequence. QSA is selected above the same 2048-token cache budget; prompt tiles use 256 rows. Cache/selection values at long context remain unverified. |
| `attention.py::_pool_block/_scores/_select/_select_tiles` | `qsa_score.cu`, `qsa_select.cu`, `cuda_qsa_contract.c`, `cuda_modelopt_attn.c` | The ModelOpt wrapper pools completed four-key blocks before scoring each prompt tile. Score launches cover 64 blocks per CTA and only blocks through the tile's current context. Selection takes 512 blocks above the 2048-token budget; it changes from a register row to tiled radix selection when the next power of two of the launched block count exceeds 32768, with the same 4096/8-warp or 8192/16-warp tile choice at 64 rows. This closes those source dispatch predicates, not equality of pooled keys, scores or selected IDs from the patched checkpoint. |
| `nvfp4_moe.py::moe`, `cuda/nvfp4/experts.cu` | `cuda_nvfp4_moe.c`, `cuda_nvfp4_face_moe.c`, `nvfp4_experts.cu` | Router/select, routed gate/up, shared gate/up and activation, routed down and shared down follow source order. The decode buffer independently selects prompt-format MoE pairs. The routed-expert device body from `BLOCK4` through `nvfp4_expert_kernel` is byte-identical to the pinned source (5,730 bytes); C17 owns its plan and launch. Selected route/weight dispatch and GPU outputs remain unverified. |
| `forward.py::finish` | `cuda_modelopt_finish.c`, `cuda_modelopt_bind.c` | Last MoE writeback, prompt row/PSS selection, mixer and conditional head preserve source order. The no-injection mixer now binds with its loader-recorded `streams=0` metadata while the runtime supplies the configured stream count; attention/MLP HC still require injection and matching stream count. The CUDA gather/copy implementation differs from PyTorch's selection and needs numerical acceptance. |
| `forward.py::commit` | `cuda_modelopt_commit.c` | Decode recurrent replay/flip, convolution tail, PLE history/tail and position update follow the same selected serial order. Prompt GDN commits inside its forward; the outer commit shifts the PLE tail and advances position. |
| `decode.py::prefill_chunk/prefill` | `cuda_modelopt_prefill.c`, `cuda_modelopt_flow.c` | Chunk boundaries, read-ahead, kept point and final-row sampling are represented. Ordinary full-keep prompt chunks now enqueue after prior staging retires; the final completion observes their cumulative GPU fault and alone permits token publication. Kept/stopped/callback/controlled prompts retain per-chunk completion because they have intermediate host observers. CUDA execution remains unverified. |
| `decode.py::serial_decode` | `cuda_modelopt_serial.c`, `cuda_modelopt_decode.c` | The serial twin selects eager one-row forward; the sampled token is pending until the next step. For each step, the native control uses absolute position `State.pos + 1`, masks logits before sampling, captures raw probability before State commit, advances grammar after commit and exposes the token afterward. The first prefill token and EOS/length stop order also match in source. Full sampler numerical equality and committed State bytes are still open. |
| `cuda/nvfp4/qmmf.cu::qmmf_kernel/reduce_kernel` | `nvfp4_qmmf.cu` | The device body from `enum Mode` through the end of `reduce_kernel` is byte-identical to the pinned source (11,981 bytes). C17 supplies the shape policy, CUDA stream and checked launch in place of ATen. Selected shape/argument dispatch and GPU output still need integration qualification. |
| `cuda/nvfp4/prompt.cu::prompt_kernel`, `cuda/nvfp4/qmmf.cu::stage_fp4_kernel` | `nvfp4_prompt.cu`, `nvfp4_qmmf.cu` | The prompt device body (8,689 bytes) and FP4-to-FP8 staging body (2,473 bytes) are also byte-identical. The C prompt wrapper retains all six tile specializations and the original group/grid formula. [Source hashes and exact extraction bounds](benchmarks/2026-10-09/modelopt-prompt-stage-source.json) record this limited result; selected caller arguments and GPU outputs remain open. |
| `cuda/kernels/qmm_prefill8.cu::prefill8_kernel` | `modelopt_prefill8w.cu` | The device body from `mma8` through `prefill8_kernel` is byte-identical to the pinned source (10,902 bytes). The C wrapper selects the original W8/group/tile specializations; row quantization and group-scale preparation are separate translations requiring source and numerical correspondence. |
| `bf16.py::_b16mm/_reduce` | `qwen_bf16_mm.cu`, `cuda_qwen_bf16_mm_contract.c` | Shape, BM16/BM128, BN64, BK64 and split-K policy are mapped. Aligned input now queues up to three same-CTA K64 copies with `cp.async` before four ordered K16 WMMA steps; an unaligned stride or unavailable large shared-memory opt-in keeps the single-tile path. The original uses one `tl.dot` over K64 with `num_stages=3`. Generated instruction sequence, numerical outputs and performance remain unverified. The F32 split reduction follows the same slice order. |
| `nvfp4.py::_fp4mm/_reduce` | `nvfp4_shared.cu`, `cuda_nvfp4_shared_contract.c` | Pattern-BF16 shared expert weights queue up to three K16 tiles with `cp.async` on aligned inputs; the packed-code path and unaligned fallback keep scalar staging. The shape-only `split_for` overrides now apply in every row bucket as the pinned source does, preserving K slice count and ordered reduction. A 1,060-case source differential found 27 mismatches before this correction and none afterward. Split-K reduction now launches a 1,024-cell tile with four warps, matching the pinned `BLOCK=1024, num_warps=4` call and retaining ordered F32 addition per cell. Triton's actual stage schedule is compiler-selected for the default call; numerical output and throughput are unverified. |

For ModelOpt PLE, pinned `host_table.py::BF16Table` gathers BF16 bits and
`glue.py::_ple_embed_bf16` applies its optional table scale in the GPU embed.
Pinned `FP8Table` and `NVFP4Table` instead convert only selected rows to BF16
on the host, including their own table scale, so the GPU embed uses scale one.
The native `qwen_ple_weights.c` mapped gather and `cuda_modelopt_bind_ple.c`
select the same two branches; `ple.cu::embed_bf16` keeps BF16 rounding before
its F32 group sums. This is source correspondence, not row-byte or projection
output equality for the unidentified checkpoint.

Pinned `nvfp4_moe.py::moe` uses BF16 expert slots for prompt and F32 slots for
decode. Its shared down projection requests F32 from a pattern-FP4 table, but
an MXFP8/block-FP8 face returns BF16 and PyTorch casts that slot to F32.
`cuda_nvfp4_moe.c` follows the first route; `cuda_nvfp4_face_moe.c` follows
the second through its BF16-to-F32 slot copy. The selected shared dtype and
actual GPU slot values still need checkpoint-bound comparison.

## Weight construction decisions inspected in source

The following checks compare the pinned `weights.py::load` ModelOpt branch
with `qwen_modelopt_text_weights.c`, `qwen_modelopt_moe_weights.c`,
`qwen_dense_weights.c`, `cuda_modelopt_text_load.c`, and
`cuda_qwen_weight_prepare.c`. They establish which native operation is wired
for each source tensor group; they do not establish the installed checkpoint's
actual dtype inventory or equal GPU output bytes.

| Tensor group | Pinned ModelOpt construction | Native selection | Open proof |
| --- | --- | --- | --- |
| Embedding | `embed_tokens.weight.to(bfloat16).contiguous()` | BF16/F16/F32/E4M3 source casts to resident BF16, or retains a contiguous BF16 resident loan. | Exact resident bytes for the checkpoint. |
| Layer HC and mixer | `input_mix_weight_down`, optional `block_inject_weight`, then `input_mix_weight_up` as BF16 rows; `hc_norm.weight` becomes F32 scale or `1 + delta`. | Same down/inject row order and up shape; norm convention is classified from the selected layer HC means, then cast or add-one follows it. | Cast and norm bytes, including classification on the actual checkpoint. |
| GDN branch | `in_proj_qkv/z/b/a` form one ordered face; `conv1d.weight` selects Q/K/V channels; `A_log` and `dt_bias` cast F32; branch norm casts BF16; `out_proj` is last. | Same face order, channel selector and parameter order; output face prepares after parameters. | Packed face, convolution and scalar bytes. |
| Attention branch | `q_proj/k_proj/v_proj/indexer.index_qk_proj` form one face, then `o_proj`; four centered norms convert to F32. | Same input/output face order and four norm slots, using the classified scale/delta convention. | Packed face and F32 norm bytes. |
| PLE | Check hash constants; map n-gram shards; read table scalars; cast convolution, key/value BF16 rows, then three F32 norms. | Same checked constants, selected table format/scalars, convolution, key/value and norm order. Mapped storage is the source-matched ModelOpt choice. | Actual shard format, row bytes and projections. |
| MoE | BF16 router plus shared gate; each routed gate/up/down reads U8 NVFP4 codes, E4M3 block scales and one global factor; gate/up pack before down. Shared BF16 weights become unit-scale FP4-style tables, while FP8 shared faces use their own path. | Same metadata groups and gate/up/down stack order; shared plain or face path follows gate dtype. | Per-expert packed bytes, scale order and selected shared dtype. |
| Tail | Mixer then head; plain head casts to BF16, block-FP8 head keeps stored bytes with `lane=True`. | Same mixer/head order and head branch; block head sets `force_lane`. | Actual head format and packed bytes. |

`Fp8BlockLinear.column_scales` calls `scale_inv.float()` before repeating
each 128×128 scale across output rows and the two 64-input groups. The native
expansion now accepts every numeric safetensors dtype in the weight catalogue,
including E4M3 and F64, and performs that conversion on CUDA before the same
repeat/pad layout. The former native contract accepted only F32, F16 and BF16
scale tensors. Selected checkpoint dtype and expanded scale bytes still need
the checkpoint-bound comparison; the new CUDA conversion is not yet compiled
on Spark.

`dense/face` dispatch itself agrees in source: plain rows cast to BF16;
all-MXFP8 parts concatenate E4M3 weights and U8 scales before packing;
block-FP8 and plain parts form adjacent same-kind runs; an MXFP8 mix with
another format is rejected. The block scale expands each 128×128 checkpoint
value into two 64-input columns before packing, and padded rows carry unit
scales. The mapped PLE `read_ahead` call is a no-op in both the original
`HostTable` route and the native pipeline. This audit found no additional
concrete branch mismatch in those source decisions. The next required source
evidence is a lightweight inventory of the actual checkpoint's tensor
headers to bind each row above to its selected dtype and shape. The bounded
`tools/inspect-safetensors.py --tensor-headers MODEL_DIR` mode now accepts
FP8 header dtypes and emits every name/dtype/shape without reading payloads;
the installed checkpoint has not yet been inspected.

The source's direct `raw(...).to(torch.bfloat16)` and `raw(...).float()` calls
accept the catalogue's numeric tensor dtypes. The native shared ModelOpt
BF16/F32 casts now decode those dtypes on the GPU, including E4M3, integer
and F64 inputs, before the BF16 or F32 boundary. This applies to source
branches such as embedding, HC, convolution, norms and a shared expert whose
gate is plain. It does not loosen `dense()`'s separate rejection of an
unscaled E4M3 linear. The patched checkpoint's actual selection and cast
bytes, especially wide integer/F64 rounding, still require qualification.

The generic F32 cast already admitted E4M3, but the ModelOpt parameter
caller's private dtype check still excluded it. That check now uses the same
raw-numeric width rule as the BF16 path, so HC, attention, PLE and GDN F32
parameters can reach the cast selected by `raw(...).float()`. The latest CUDA
binary predates this source correction.

Pinned `weights.py::hc_nvfp4(..., inject=False)` constructs the final mixer
without an injection matrix. The native loader accordingly records zero
injection streams for that weight object, but the former common HC binder
required every weight object to report the runtime stream count. That rejected
the final mixer before `forward.py::finish` could run. The binder now checks
the no-injection mixer and injection-bearing layer HCs by their respective
source roles, while passing the configured stream count to the numerical HC
operation in both cases. This is source correction only; the latest binary
predates it and original-weight execution is still pending.

The PLE table-format branch was checked directly against pinned
`host_table.py::open_table`: `.scales` in the weight's shard file takes
priority, then an E4M3 weight, then `.weight_scale` in that shard file,
otherwise BF16. `qwen_modelopt_text_weights.c::table` follows this priority
and the same-file requirement. The separate global table scalar is read
according to the chosen format. This closes the source-level table-format
predicate, not the selected format or row bytes of the unidentified checkpoint.
For FP8 prompt quantization, pinned `qmm.py::_quantize_rows` produces E4M3
fragment bytes, group sums and an F32 row scale. The ModelOpt MXFP8 and
block-FP8 prompt consumers pass only the fragment bytes and row scale to
`qmm_prefill8w`; `modelopt_quantize8.cu` materializes those two outputs with
the original fragment permutation and max-absolute row scale. Its CUDA FP8
conversion and division still require generated/numerical comparison.

The BF16 matrix multiply is a concrete **kernel qualification** gate, beyond
weight selection. Its new CUDA source queues three K64 staging groups for
aligned rows, as the pinned Triton call requests three stages, but `cp.async`
and WMMA do not prove identical generated instructions or accumulation for a
K64 `tl.dot`. This matters because the selected ModelOpt checkpoint's
non-expert linears use `bf16.matmul`. The new source needs a CUDA build,
intermediate/full-output comparison and matched PP/TG measurement before any
equal or higher throughput claim.

The ordinary prompt queue correction splits status collection into descriptor
staging and same-stream reduction. It clears the device result at FIRST,
retains a sticky OR through MIDDLE, and copies the aggregate to pinned HOST
memory at LAST. A staging event covers descriptor reuse; the flow retains the
queue for drain-on-close and never publishes the final token before the LAST
completion validates the aggregate. Source inspection and strict local C17
syntax pass; CUDA compilation, lifetime checks and original-weight equality
remain open. Kept/stopped/callback/controlled prompt scheduling is still a
source correspondence item because those paths have host observation points.

The next source gate is the actual checkpoint header inventory and per-tensor
weight/face dispatch comparison, followed by any concrete corrections it
exposes. The grouped original/native test must
then use identical checkpoint, prepared IDs, options and context, comparing
generated IDs and intermediate State/logits at the first divergence. Only
after that can BF16/INT8/INT4 KV, FP8 prompt and mapped/SSD PLE variants and
matched long-context throughput be qualified.
