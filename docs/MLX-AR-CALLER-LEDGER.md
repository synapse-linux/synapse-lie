<!-- SPDX-License-Identifier: MIT -->
# Selected MLX serial AR caller correspondence

Source-only review of the **single-stream serial component** in patched
TensorFold v0.6.1 MLX text source at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788` against LIE
`feature/dgx-spark`. The initial caller review followed `c95a1d61`; the
next-piece PLE row below checks the later current source. The planned matched comparison uses
prepared physical token IDs, one GPU, affine4/group32 weights, int8 KV, SSD
PLE, 262144-token capacity and serial greedy AR without MTP or vision. It does
not establish numerical or performance parity. The recipe client uses five
streams by default and selects `MultiDecoder`/`Scheduler` even for one active
AR request; its C1 call path is outside this serial ledger. See the
[actual-executor routing receipt](benchmarks/2026-10-09/mlx-c1-actual-executor-routing-r1.json).

| Handoff | Pinned Python operation | Current C17 caller | Source finding |
| --- | --- | --- | --- |
| Prompt piece | `decode.prefill_chunk`: bound by `prefill_rows` and stops, forecast the next piece, `forward`, clone final logits and last streams, then commit all rows. | `lie_qser_prefill_piece_plan`, `chunk_begin`, `chunk_clone`, `chunk_commit`. | Same piece/end/point selection and full-keep commit. The final piece alone requests logits. |
| Next-piece PLE rows | Before `forward`, `prefill_chunk` appends the current piece to the committed n-gram history and calls `forward.read_ahead` on the next piece. The selected SSD table is `ReadAhead(SSDTable)`, with depth two and one background worker; mapped `HostTable` has no `read_ahead`. | `chunk_begin` passes `next_tokens`; `lie_cuda_qwen_serial_begin` admits the current and future slots, advances the n-gram history, computes next-piece keys and calls `lie_qwen_ple_pipeline_prefetch` before `stage_ids`/compute. The C17 read-ahead retains depth two and the pipeline's existing I/O worker. | Same selected one-PLE SSD key/history and submission point at source level. C17 worker/credit ownership differs; actual overlap, ready-time and throughput are unverified. Models with more than one PLE are currently refused by the serial contract. |
| Stage | `forward.stage`: retire the previous pinned-buffer copies, enqueue token IDs, gather PLE IDs for each segment, fill all HOST planes, enqueue DEVICE copies and record the staging event. | `stage_ids`, `stage_ple` and the SSD pipeline. | IDs precede PLE gather; all three PLE HOST planes precede their three copies. The staging event guards the next reuse. |
| Compute | `forward.compute`: embedding, each ordered layer, final mixer/head. | `lie_qcol_embed`, `lie_qcol_layer`, `lie_qcol_finish`. | Selected single-State call order agrees. The C worker advances the queue reactively, with no CPU model forward. |
| Layer | `_pre_moe/layer_forward`: pending MoE writeback before PLE, attention HC, GDN or attention, MLP HC, then new MoE pending result. | `ple`, `readout`, `linear/attention`, second `readout`, `lie_cuda_moe_pairs_guard_enqueue`. | Same pending-branch and layer order in the admitted MLX path. |
| Attention | `attn_block`: projection, prep, complete-block QSA pool, 256-row prompt QSA/attention tiles, gate, output projection. | `attention`, `attention_prompt`, `out_projection`. | Same selected QSA predicate (`capacity > 2048`), pool-before-tiles order and tile bound. |
| Finish | `finish`: copy residual streams, apply final pending MoE writeback, select final prompt row/PSS, mixer and conditional head. | `finish_batch`. | Same producer/consumer order; the C implementation uses explicit copies and a selected-row view. |
| Commit | `forward.commit`: prompt GDN State already committed by forward; shift PLE tail/history and advance position. Decode replays a partial GDN window if needed, flips its State bank, shifts conv/PLE windows and advances position. | `lie_qcol_serial_commit`/`commit_submit`. | Same selected full-prompt and one-row AR transition order. |
| Greedy sampling | `Engine.sample` selects `sample_rows` for the world-one, unmapped text head. `sampling is None` or temperature at most zero selects BF16 `logits.argmax(dim=-1)`, followed by GPU-to-HOST ID readback. PyTorch's `ArgMaxOps<float>` keeps the lowest physical ID on equal finite maxima. | `lie_sampling_groups_plan` selects candidates zero; `lie_cuda_sampling_streams` launches the pinned BF16 `ArgMaxOps<float>` reduction and reads I64 IDs through the C completion bridge. The serial sampler checks its retained model guard before commit. | Same selected greedy token rule and first-ID tie rule at source level. LIE's guard and reactive completion are additional control work; current GPU values and their latency remain separate acceptance gates. |
| Decode | `decode.serial_decode`: sampled pending token, one-row eager forward, sample, commit, publish token, stop/EOS check. | `lie_cuda_qwen_serial_decode::progress` and sample controller. | Same selected sequence and eager State-only twin. The C completion bridge owns callback/resource retirement. |

The original `prefill_chunk` clones logits/streams, queues optional MTP work
when enabled, then commits before the next piece; it does not synchronize the
whole forward at every piece.
LIE's `lie_cuda_qwen_serial_output_retire_cloned` is queue-ordered, and
`lie_cuda_qwen_serial_begin` admits the next piece without an intervening
whole-forward completion. `stage_ids` queries the previous staging event before
reusing pinned HOST buffers, matching `b.staged.synchronize()` in Python. The
current GPU sampler/diagnostic frontier remains separate. These statements describe
the caller source, not observed GPU overlap or throughput.

The comparison is scoped to actual selected call order. The PLE forecast row
checks source submission and key construction, not observed overlap or an
equal I/O schedule. It does not sign off
the weight bytes, every HC/attention/QMM/MoE/PLE numerical operation, compiler
layout or fault behavior. The later paired preparation and pooling edits have
compiled in the recorded `.158` builds, but their current numerical values
remain unqualified. A matched original/native intermediate State/logit
comparison and SSD-SSD long-context PP/TG campaign remain required after
source closure.

[Pinned forward](../third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py),
[pinned decode](../third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/decode.py),
[pinned sampler](../third_party/tensorfold-v061-path/src/tensorfold/cuda/sampling.py),
[pinned PyTorch argmax operations](../third_party/pytorch-9186a08b2c-candidates/aten/src/ATen/native/SharedReduceOps.h),
[C forward](../src/cuda_qwen_collective_forward.c),
[C serial forward/commit](../src/cuda_qwen_serial_forward.c),
[C serial stage](../src/cuda_qwen_serial.c),
[C prefill](../src/cuda_qwen_serial_prefill.c),
[C decode](../src/cuda_qwen_serial_decode.c),
[C greedy planner](../src/sampling_groups.c),
[C CUDA argmax port](../kernels/cuda/reduce.cu).
