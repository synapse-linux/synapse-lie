#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU rounding-order screen only; math.exp is not gfx1151 __expf."""
import json
import math
import random
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def default_qk(scores):
    maximum = -math.inf
    total = f32(0)
    for start in range(0, len(scores), 64):
        block = scores[start : start + 64]
        next_max = max(maximum, *block)
        lanes = []
        for lane in range(8):
            local = f32(0)
            for value in block[lane * 8 : lane * 8 + 8]:
                local = f32(local + f32(math.exp(value - next_max)))
            lanes.append(local)
        for offset in (1, 2, 4):
            old = lanes[:]
            lanes = [f32(old[i] + old[i ^ offset]) for i in range(8)]
        carry = f32(math.exp(maximum - next_max)) if math.isfinite(maximum) else f32(0)
        total = f32(f32(total * carry) + lanes[0])
        maximum = next_max
    return total


def candidate_pv(scores):
    maximum = max(scores)
    total = f32(0)
    for start in range(0, len(scores), 16):
        lanes = [f32(math.exp(value - maximum)) for value in scores[start : start + 16]]
        lanes.extend([f32(0)] * (16 - len(lanes)))
        for offset in (8, 4, 2, 1):
            old = lanes[:]
            for lane in range(16 - offset):
                lanes[lane] = f32(old[lane] + old[lane + offset])
        total = f32(total + lanes[0])
    return total


rng = random.Random(5309)
worst = {"default_qk": (0.0, ""), "candidate_pv": (0.0, "")}
cases = []
for n in (1, 15, 16, 17, 63, 64, 65, 2048, 2051):
    for mode in ("normal", "wide", "ties", "one-dominant"):
        for rep in range(3 if n < 2048 else 20):
            if mode == "normal":
                scores = [f32(rng.gauss(0, 2)) for _ in range(n)]
            elif mode == "wide":
                scores = [f32(rng.gauss(0, 40)) for _ in range(n)]
            elif mode == "ties":
                scores = [f32(rng.choice((-4, -1, 0, 1, 4))) for _ in range(n)]
            else:
                scores = [f32(-30 + rng.random()) for _ in range(n)]
                scores[rng.randrange(n)] = f32(20)
            maximum = max(scores)
            exact = math.fsum(math.exp(value - maximum) for value in scores)
            label = f"n={n}/{mode}/rep={rep}"
            for name, method in (("default_qk", default_qk), ("candidate_pv", candidate_pv)):
                result = method(scores)
                relative = abs(result - exact) / exact
                if relative > worst[name][0]:
                    worst[name] = (relative, label)
                assert math.isfinite(result) and relative < 1e-4, (name, label, relative)
            cases.append(label)
print(json.dumps({"schema": "synapse-lie.glm53-pv-denominator-cpu-screen.v1",
                  "cases": len(cases), "max_relative_error": {name: value[0] for name, value in worst.items()},
                  "worst_case": {name: value[1] for name, value in worst.items()},
                  "scope": "CPU F32 reduction-order screen against math.fsum; math.exp is not GPU __expf; no model, GPU, timing or quality qualification"}))
