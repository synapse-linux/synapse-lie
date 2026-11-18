<!-- SPDX-License-Identifier: MIT -->
# Private reference top-k diagnostic

This C17 client executes synthetic `GGML_OP_TOP_K` graphs on the exact saved
reference HIP backend. It does not load a model, run a CPU graph, change LIE,
or qualify task quality or throughput. GGML source and libraries retain their
upstream MIT provenance; no new numerical implementation is copied or compiled.

The linked-component backend exposes `ggml_backend_cuda_reg`, rather than the
dynamic-plugin `ggml_backend_init`. Resolve the former from the exact library
path. Both discrete GPU and IGPU device types are GPU execution; CPU is refused.
The existing CPU guard must install and remain intact with zero CPU backends or
graph calls. Drain the backend before freeing tensor storage or the context.

Six frozen cases cover a tiny unique-value control, wide unique values, repeated
four-cell scores, four-cell scores with causal tails/masks, all-equal values,
and permuted four-cell scores. Wide geometry is 31,184 columns, 32 rows and
2,051 selected IDs. Each case runs 16 times with unchanged input and poisoned
old output, in each of two independent processes. This is a controlled operator
geometry, not proof of the actual failed prefix's allocated KV width.

`topk_repeat_review.py` verifies every selection against an independent sorted
threshold, including size, unique/in-range IDs, all strictly greater values,
and no value below the cutoff. It compares sorted membership separately from
raw order. GGML permits arbitrary choices among cutoff ties: valid but changing
membership is reported as non-repeatability, not an invalid top-k result.

HOST CTest covers seven lifetime/failure paths, GPU/IGPU type acceptance and CPU
refusal, plus four Python methods for threshold, masking and comparison rules.
Use the pinned source via `-DGGML_SOURCE=.../full-source/ggml`; repeat with
`-DLIE_SANITIZERS=ON` for ASan/UBSan and default LSan. These mocked HOST cases are
not numerical GPU evidence. Runtime, binary and input hashes, live admission,
bounded owner closure and external retirement are required separately.

R1228/R1230 preserve the original loader/type-filter failures before any top-k
graph. R1232 completes 192 GPU graphs: all selections valid; all-equal rows have
32 different memberships across the two processes; four-cell ties remain stable
in the tested cases. See the retained report in
`docs/development/validation/mini-reference-topk-r1227-r1232-2026-11-19.json`.

`--replay BACKEND PACKET OUTPUT` also accepts up to eight saved score rows.
The little-endian packet contains `TKR1`, a u32 row count, then each row's u32
column count, u32 k and raw F32 scores. Each row is replicated into 32 query
rows and evaluated 16 times. `--check-rows PACKET` validates bytes and bounds
without initializing a GPU. NaNs, positive infinity, insufficient finite
values, excess data and truncated packets are refused. The same GPU lifetime
and CPU-forward guard apply. Eleven HOST packet cases and a saved-copy case
extend the original lifetime tests; six separate saved-review methods cover
the new comparison path.

R1234 captures 192 actual last-query QSA rows. All cutoff ties have four values.
R1236 replays four saved rows: all 4,096 selections retain the original captured
membership. The original query grid and other query rows are not reproduced;
this narrows the hypothesis without proving whole-model correctness or a
Terminal Bench fix. See
`docs/development/validation/mini-reference-topk-actual-r1233-r1236-2026-11-19.json`.
