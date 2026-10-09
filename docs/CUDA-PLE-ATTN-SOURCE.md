<!-- SPDX-License-Identifier: MIT -->
# PLE and attention constant dispatch source conversion

This checkpoint completes another source slice of the selected single-GPU,
affine4/group32 Qwen text path. Its reference is the retained TensorFold v0.6.1
source at `17c73e189f5e6a5304cda7ea37f086f9c49b4788`. The implementation is
uncompiled and untested. Configuration, builds, preparation, sanitizers, SDK,
GPU, model and remote execution remain postponed by the owner's instruction.
No new performance result or whole-engine algorithmic acceptance follows.

The subsequent [shared RoPE source increment](CUDA-ROPE-SOURCE.md) gives
preparation and pooling one numerical helper, preserving the previous native
math binding and arithmetic. Its generated math/FTZ acceptance is separate
and remains deferred; earlier source identities below are historical.

The subsequent [attention matrix-input source](CUDA-ATTENTION-MATRIX-SOURCE.md)
adds complete register fragments, BF16 matrix shared operations and the original
V-before-QK preparation sequence. This does not change the historical source
identity below or establish generated/numerical/performance acceptance.

The later [PLE table-scale conversion](ALGORITHM-PARITY.md#ple-table-scale-source-conversion)
now supplies the optional nonunit affine4 branch omitted from this historical
slice. It preserves both BF16 rounding points and actual source/caller wiring;
its build and numerical checks remain deferred.

The selected affine4 embedding later removed its second dequantization, but
inspection of the retained original PTX found that this did not preserve the
original reduction layout. The current source restores the raw-word shared
transpose and independently dequantizes the output and group-sum faces, as
the original does. The retained earlier-pin SM121
[`_ple_embed.ptx`](../evidence/dgx-ple-r1/references/J4Q6RONPHO34VHV6VZ2GV5EIRTAJB5XCG2OGGPJ7MDPZ6YQO6L7Q/_ple_embed.ptx)
(SHA-256 `f06d6468d919446ac5a115f048381664b6b6ca1a1986c5a9ddd80c5f5da1eccb`)
shows F32 butterfly additions at distances 16, 8, 4, 2, 1 for each of eight
logical groups, with only the five valid groups stored for DH160. Current
native source maps each word lane to the same 128-byte raw transpose before
applying that five-step tree to 32 physical lanes per group. It writes sums
directly from lane zero after the transpose. Arithmetic source order is mapped, while
current generated instructions, exact output bytes and performance remain
unaccepted. The corrected PLE object and benchmark link at `18d03bbf`;
no GPU model run occurred.
[Source correction receipt](benchmarks/2026-10-09/ple-embed-transpose-source.json).
[Build receipt](benchmarks/2026-10-09/ple-embed-build.json).

The later [PLE normalization disassembly](PROGRESS.md#patched-mlx-ple-normalization-ptx-versus-executed-cubin--2026-10-09)
shows that original PTX's separate division and epsilon addition are fused
to `FFMA` in the retained original gate and convolution cubins. The native
fused mean remains selected after that generated-code check.
The same cubin also uses dependent `FFMA` instructions for ordered convolution
tap accumulation. Current native source now contracts each tap explicitly;
the historical separate-multiply/add wording below is superseded for the
selected affine4 path.

The later [PLE gate dot-order correction](benchmarks/2026-10-09/mlx-ple-gate-dot-order-r1.json)
closes a separate numerical mismatch in the four-product local sum. The
retained original `_ple_gate` PTX adds the trailing pair first, then the first
two products: `(v2+v3)+v0+v1`. Native previously used `(v0+v1)+v2+v3`.
Current source and selected generated PTX use the original FP32 order;
warp/block reductions and the BF16 product boundary are unchanged. This
build/source result still needs actual model-value and performance acceptance.

## Source changes

| Operator | Selected source change | Preserved scope |
| --- | --- | --- |
| PLE embedding | Constant heads16/DH160; one packed word per lane, 128-byte shared reshape, separate vector output and column group-sum faces. | Affine4 group32, FMA-to-BF16 and ordered F32 sums, 32 GPU threads. |
| PLE gate | Constant D2560/S4 and static stream loop. | Original normalization, signed square root, sigmoid, BF16 boundaries and 128 GPU threads. |
| PLE convolution | Constant D2560/S4/taps4/dilation3; tap loop encloses the four lane components; each lane reuses one RMS factor for its components. | Nine immutable old-tail rows, ordered separate multiply/add, FMA in inverse RMS, BF16 SiLU/residual/normalized-row candidates; grid `[rows,20]`, 128 GPU threads. |
| Attention preparation | BITS0/8 and rotary MODE0/1/2 compile-time variants in standalone, guarded, multi and storage entries. Text/offset variants omit image-axis selection. | Existing Q/K/index RMS/RoPE, H32, quant8, candidates and grid `[rows,31]`, 64 GPU threads. |
| QSA pooling | Constant rotary MODE in standalone/multi/storage entries; text/offset omit image-axis selection. | Ordered four-row accumulation, BF16/RMS/RoPE boundaries, 32 GPU threads. Score body remains unchanged. |
| QSA selection | Constant ratio4/top512/ID width2052, static radix-byte and token-emission loops. | Existing stable lower-ID ties, scans, incomplete tail, 32768-block threshold and original long dispatch: TB4096/256 threads for rows>=64, TB8192/512 otherwise. |
| Native storage attention | The serial storage entry now selects the current BF16 kWidth2 operand order already used by multi, for both QK and PV. | KV8 retains kWidth4, chunk512/tile64 and 128 GPU threads; legacy standalone entry retains its historical order. |

Generic admitted PLE and QSA shapes still select their existing runtime geometry;
this checkpoint does not qualify them. The PLE contract requires D%512, so every
512-value convolution block and its four lane components belong to one stream.
Finite selected PLE arithmetic retains each component's tap order and BF16
boundaries. The new embedding guard rejects the whole gathered head before
stores if any unpacked value is nonfinite, rather than skipping just that group.
Other failures may leave partial candidate writes. Completion and zero status
remain mandatory before any associated state is published.

The new preparation/pooling launch helpers borrow the existing stream and loans.
Multi validation already requires preparation, pooling, selection and attention
stream identities to agree; it continues to admit only text MODE0. No ABI,
allocation owner, HOST worker, event, device wait, HTTP interface or persisted
State layout is added. The existing C17 reactive submission and completion
policy remains the owner of progress; specialization alone implies no speedup.

## Original source and historical artifacts

`glue.py` defines PLE embedding words `[8,4]`, gate `static_range(S)`, and
convolution `static_range(TAPS)` with the BLOCK vector inside. Existing local
original `_ple_embed` TTGIR/PTX describes one word per lane, a shared reshape,
and distinct vector-store and scalar column-sum layouts. Retained gate/conv
artifacts record D2560/S4/taps4/dilation3. They are reference text identities
in the new derivation audit, not a new execution of those artifacts.

Current `attention.py._chunks` and `attn_multi.py._chunks_multi` call the same
`_chunk`/`_tile` source body. Retained current original multi TTGIR/PTX records
BF16 kWidth2 for both dots, with the four warps spanning N; KV8 uses kWidth4.
The storage source now applies that mapping to actual native serial callers
in `cuda_qwen_collective_forward.c`. This is a source inference from the shared
body and existing multi artifact. A current original serial specialization has
not been newly captured; its installed compiler layout remains an acceptance
gate. BF16 storage accumulation order changes and needs numerical acceptance.
The earlier standalone cubin/source qualification remains historical and does
not qualify this change.

Required original MIT and current Apache-2.0 notices remain in `third_party/`.
The five numerical files carry `MIT AND Apache-2.0`; first-party control remains
MIT. [Current source/artifact identities](../third_party/tensorfold-ple-attn-source-audit.json),
[source checkpoint](benchmarks/2026-10-08/ple-attn-source/checkpoint.json).

## Remaining work

- Finish the selected-path numerical and launch audit, including actual router
  shared layout/ldmatrix/waits and instruction correspondence.
- Complete installed tokenizer, XGrammar, LSE and capture/private-pool acceptance.
- Preserve the separate scope of PLE BF16 tables/nonunit scaling, KV4, EXL3,
  NVFP4, TP and vision. This source slice does not implement those formats.
- After functional conversion, perform one grouped build/HOST/sanitizer/SDK
  and original-weight campaign, then matched prefill/decode measurements.

[Full conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
