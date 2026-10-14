# SPDX-License-Identifier: MIT
"""Select and repeat pinned TensorFold HC up/mix row specializations."""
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

D, SS, K, N, KG = 2560, 4, 320, 10240, 10


def bf16(bits):
    signed = [value if value < 0x8000 else value - 0x10000 for value in bits]
    return torch.tensor(signed, dtype=torch.int16, device="cuda").view(torch.bfloat16)


def run(rows):
    values = (0x3D80, 0x3E80, 0x3F00, 0x3F80, 0xBE00, 0xBF00)
    act = bf16([values[(i * 13 + i // 17) % 6] for i in range(rows * K)]).view(rows, K)
    xs = torch.tensor([0.125 + ((i * 7) % 17) * 0.0625 for i in range(rows * KG)],
                      dtype=torch.float32, device="cuda").view(rows, KG)
    seed = 0x1CA57123
    words = []
    for _ in range((N // 64) * KG * 64 * 4):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        seed &= 0xFFFFFFFF
        words.append(seed if seed < 0x80000000 else seed - 0x100000000)
    weight = torch.tensor(words, dtype=torch.int32, device="cuda").view(N // 64, KG, 64, 4)
    scales = bf16([0x3A80 if i % 7 else 0x3B00 for i in range(KG * N)]).view(KG, N)
    biases = bf16([0xB900 if i % 11 else 0x3900 for i in range(KG * N)]).view(KG, N)
    normed = bf16([values[(i * 19 + i // 29) % 6] for i in range(rows * N)]).view(rows, N)
    mixed = torch.empty((rows, D), dtype=torch.bfloat16, device="cuda")
    xsm = torch.empty((rows, D // 32), dtype=torch.float32, device="cuda")
    previous = None
    observations = []
    cubin_sha256 = None
    for repetition in range(3):
        mixed.fill_(float("nan"))
        xsm.fill_(float("nan"))
        kernel = qmm._qmm_upmix[(1, D // 32)](
            act, xs, weight, scales, biases, normed, mixed, xsm, rows,
            N=N, K=K, D=D, SS=SS, BM=16, DB=32, GPI=2, SBN=64,
            num_warps=4, num_stages=3)
        if cubin_sha256 is None:
            cubin_sha256 = hashlib.sha256(kernel.asm["cubin"]).hexdigest()
        torch.cuda.synchronize()
        mixed_bits = mixed.view(torch.int16).cpu().reshape(-1).tolist()
        sum_bits = xsm.view(torch.int32).cpu().reshape(-1).tolist()
        pair = (mixed_bits, sum_bits)
        drift = None
        if previous is not None:
            for kind, (a, b) in enumerate(zip(previous, pair)):
                drift = next(((kind, i) for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                if drift is not None:
                    break
        observations.append({"repetition": repetition, "first_drift": drift,
                             "mixed_first16": mixed_bits[:16], "sum_first8": sum_bits[:8]})
        previous = pair
    print(json.dumps({"source_sha256": PIN, "rows": rows,
                      "cubin_sha256": cubin_sha256, "observations": observations}, sort_keys=True))
    return any(o["first_drift"] is not None for o in observations)


raise SystemExit(1 if any([run(rows) for rows in (1, 5)]) else 0)
