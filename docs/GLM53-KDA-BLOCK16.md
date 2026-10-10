<!-- SPDX-License-Identifier: MIT -->
# Block-16 KDA inverse transfer from Kyojin

The pinned [Kyojin KDA intra solver](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/vendor/fla/kda_chunk_intra.py) inverts four 16-row diagonal blocks, then composes their six lower blocks. LIE's original-format chunk KDA had a 64-row serial inverse. A first-party HIP translation keeps the existing F32 lower matrix, BF16 output, chunk64 dispatch and C17-owned state. It changes neither reactive scheduling nor model weights. The candidate is **retained outside the active branch** because a complete-model benefit remains unproven. The [quality audit](GLM53-QUALITY-AUDIT.md) reopens its evaluation: changed greedy IDs do not establish worse task quality. Its [reapplicable patch](../experiments/glm53-kda-block16.patch) contains the kernel, paired fixture, CMake switch and trace-analyzer update.

The gfx1151 code object compiled with 34,368 bytes of LDS, 31 VGPR, 13 SGPR and no private scratch or register spill. A CPU algebra check covered 1, 3, 16, 17, 31, 48, 49 and 64 rows; its largest F64 difference from serial inversion was about 5.2e-18. This only checks the algebra, not the BF16 rounding or model quality.

On the owner-reserved .155, a same-input GPU fixture ran the original and block-16 inverse three times each. These are component times, not prefill rates.

| Inverse geometry | Serial ms | Block-16 ms | BF16 differences | Maximum absolute difference |
| --- | ---: | ---: | ---: | ---: |
| 1 head, 65 tokens | 0.0922 | 0.0190 | 0 / 4,160 | 0 |
| 64 heads, 2048 tokens | 3.3121 | 0.5320 | 32 / 8,388,608 | 0.0000610 |

The full KDA synthetic fixture also completed both whole/split cases and preserved guards, inputs, convolution and split state bytes. It returned **exit 1** for the existing original-F32/FP64 tolerance failures: at 64 heads/2048 tokens, 14,605,559 output and 241,836 recurrent elements exceeded its unchanged tolerance. The saved original Kyojin chunk fixture had 14,605,558 and 241,836, respectively. This is no claim of quality parity. The first functional attempt returned exit 1 before opening the device because the wrong executable received `--kda-chunk-only`; the corrected `test_glm53_kda_gpu --chunk-only` and paired fixture ran under fresh plans. Their actual exits and strong closures are retained.

One original antirez GLM5.3-Flash 16K/TG128 diagnostic used the same 16,384 physical IDs, eight 2048-token calls, greedy C1, cache disabled, 128 outputs and ROCm trace as the two saved QK-vector parents. Only the candidate ran. The two saved parents were neither rebuilt nor rerun.

| Measure | Saved QK-vector r1 | Saved QK-vector r2 | Block-16 candidate |
| --- | ---: | ---: | ---: |
| Prefill seconds | 64.193 | 68.676 | 66.933 |
| Prefill tokens/s | 255.230 | 238.569 | 244.783 |
| Decode seconds | 17.710 | 29.683 | 12.981 |
| Decode tokens/s | 7.228 | 4.312 | 9.860 |
| Time to first token, seconds | 95.320 | 75.704 | 84.886 |
| Complete job, seconds | 114.083 | 106.477 | 99.107 |
| 272 KDA inverse calls, seconds | 1.403 | 1.440 | 0.283 |
| Complete KDA prefill kernels, seconds | 6.514 | 6.605 | 6.392 |
| Routed IQ2 prefill kernels, seconds | 11.523 | 11.207 | 13.059 |
| 128 generated IDs versus saved parent | identical | identical | first difference at 19 |

The faster inverse does not establish a complete prefill gain. Other KDA kernels and unrelated routed IQ2 calls vary substantially; the new KDA sum saves only 0.122/0.213 seconds in these traces, and the whole prefill falls between the two saved parents. Decode code is unchanged, but its routed work sees a different generated continuation; its observed rate and the variable setup/first-token times cannot be attributed to the inverse. The candidate's changed continuation is a quality gate, not proof of damage or parity. There was no independent task-quality comparison and no canonical .157 run. A first offline analysis accidentally used the candidate as its own control; that self-reference artifact is retained locally, and the committed [corrected attribution](../config/glm53-kda-block16-model16k-attribution.json) uses the saved QK-vector r1 control with an explicit different output.

The active source and benchmark binary are restored byte-for-byte to the QK-vector checkpoint (`kda_chunk.hip.cpp` SHA256 `96a35368…`, `synapse-lie-bench` `d4508835…`). The final component/model scopes exit 0/0, have independent strong closure, unchanged original model stats, empty KFD and the original lease free. Their CPU peaks were 51.625/95.0 °C, below the agreed 98 °C limit. Four start notices per scope were attempted, but the peer-message transport returned errors; delivery is not claimed. There is no active GLM GPU job or reservation and no .157 access.

The next source-led high-cost transfer is Kyojin's [GEMM-shaped DSA indexer](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1048): it reuses a tile of pooled keys across query rows. LIE still computes one pooled key/one token per CTA, and its saved index scoring cost is about 5 seconds at 16K. Kyojin's queries/scores are F16, while LIE's original-format query and score contract is F32, so a direct copy would change selection arithmetic. A useful port must first define a bounded original-format tile and an independent selection/quality comparison; the earlier four-row grouping raised VGPR use to 69 and did not complete its model run. The original IQ2/Q2 experts cost more, but Kyojin's EXL3 bodies cannot read antirez blocks. LIE already uses its own Qwen compact path there; another transfer needs an explicit original-format decode/WMMA mechanism, not an EXL3 kernel rename.
