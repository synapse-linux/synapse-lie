# SPDX-License-Identifier: MIT
"""Repeat pinned TensorFold HC-down on synthetic inputs inside its CUDA image.

This isolates the original Triton launcher from the direct C Driver launch.
It uses no model weights and writes only to an externally supplied Triton cache.
"""
import hashlib
import json
import sys
from pathlib import Path

SOURCE = Path(sys.argv[1]).resolve(strict=True)
QMM = SOURCE / "tensorfold/families/qwen4_exp/cuda/qmm.py"
PIN = "772123811351485844054504ecd27c3398cef8d043420c000b16b26d3a986e11"
if hashlib.sha256(QMM.read_bytes()).hexdigest() != PIN:
    raise SystemExit("Pinned TensorFold qmm.py source hash mismatch")
sys.path.insert(0, str(SOURCE))

import torch  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import qmm  # noqa: E402

D, SS, K, SK, KG = 2560, 4, 10240, 32, 320
N = int(sys.argv[2]) if len(sys.argv) > 2 else 320
if N not in (320, 324):
    raise SystemExit("Expected HC-down width 320 or 324")
TILES = (N + 63) // 64


def bf16(bits):
    signed = [value if value < 0x8000 else value - 0x10000 for value in bits]
    return torch.tensor(signed, dtype=torch.int16, device="cuda").view(torch.bfloat16)


def run(rows):
    hvalues = (0x3D80, 0x3E80, 0x3F00, 0x3F80, 0xBE00, 0xBF00)
    h = bf16([hvalues[(i * 17 + i // 31) % 6] for i in range(rows * K)]).view(rows, K)
    pss = torch.tensor([0.25 + (i % 13) * 0.125 for i in range(rows * 10 * SS)],
                       dtype=torch.float32, device="cuda").view(rows, 10, SS)
    scale = torch.tensor([0.75 + (i % 9) * 0.03125 for i in range(K)],
                         dtype=torch.float32, device="cuda")
    seed = 0x936AC12D
    words = []
    for _ in range(TILES * KG * 64 * 4):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        seed &= 0xFFFFFFFF
        words.append(seed if seed < 0x80000000 else seed - 0x100000000)
    weight = torch.tensor(words, dtype=torch.int32, device="cuda").view(TILES, KG, 64, 4)
    scales = bf16([0] * (KG * N)).view(KG, N)
    biases = bf16([0xB900 if i % 11 else 0x3900 for i in range(KG * N)]).view(KG, N)
    normed = torch.empty((rows, K), dtype=torch.bfloat16, device="cuda")
    partial = torch.empty((SK, rows, N), dtype=torch.float32, device="cuda")
    out = torch.empty((rows, N), dtype=torch.bfloat16, device="cuda")
    previous = None
    observations = []
    cubin_sha256 = None
    for repetition in range(3):
        normed.fill_(float("nan"))
        partial.fill_(float("nan"))
        kernel = qmm._qmm_hcdown[(1, TILES, SK)](
            h, pss, scale, normed, weight, scales, biases, out, partial, rows, 1e-6,
            N=N, K=K, D=D, NC=10, SS=SS, SK=SK, BM=16, BLOCK_N=64,
            GPI=2, SBN=64, num_warps=4, num_stages=3)
        if cubin_sha256 is None:
            cubin_sha256 = hashlib.sha256(kernel.asm["cubin"]).hexdigest()
        torch.cuda.synchronize()
        bits = partial.view(torch.int32).cpu().reshape(-1).tolist()
        norm_bits = normed.view(torch.int16).cpu().reshape(-1).tolist()
        first_drift = next((i for i, (a, b) in enumerate(zip(previous, bits)) if a != b), None) if previous else None
        observations.append({
            "repetition": repetition,
            "zero_partials": sum(v == 0 for v in bits),
            "first_drift_from_previous": first_drift,
            "first_slice_partials": [bits[s * rows * N] for s in range(SK)],
            "normed_sha256": hashlib.sha256(torch.tensor(norm_bits, dtype=torch.int16).numpy().tobytes()).hexdigest(),
        })
        previous = bits
    print(json.dumps({"source_sha256": PIN, "n": N, "rows": rows,
                      "cubin_sha256": cubin_sha256, "observations": observations}, sort_keys=True))
    return any(o["first_drift_from_previous"] is not None for o in observations)


raise SystemExit(1 if any([run(rows) for rows in (1, 5)]) else 0)
