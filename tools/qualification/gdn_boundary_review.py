# SPDX-License-Identifier: MIT
"""Compare two engines at the same pair of adjacent singleton GDN frontiers."""
from array import array
import hashlib
import math
import sys


HEADS, WIDTH, CHANNELS, LAGS = 48, 128, 10240, 3


def read_f32(path, count, expected_hash):
    if path.stat().st_size != 4 * count:
        raise ValueError(f"{path.name}: unexpected F32 byte count")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{path.name}: SHA256 mismatch")
    values = array("f", data)
    if sys.byteorder != "little":
        values.byteswap()
    if values.itemsize != 4 or len(values) != count or not all(map(math.isfinite, values)):
        raise ValueError(f"{path.name}: invalid F32 values")
    return values


def convolution_lags(values, channels, reference):
    if len(values) != channels * LAGS:
        raise ValueError("Invalid convolution history shape")
    if reference:
        return [values[lag::LAGS] for lag in range(LAGS)]
    return [values[i:i + channels] for i in range(0, len(values), channels)]


def check_shift(before, after):
    if len(before) != LAGS or len(after) != LAGS:
        raise ValueError("Expected three convolution history rows in each capture")
    for old, new in zip(before[1:], after[:-1], strict=True):
        if old.tobytes() != new.tobytes():
            raise ValueError("Overlapping convolution history differs across the two replays")


def state_difference(lie_before, ref_before, lie_after, ref_after):
    """Measure the change in disagreement, including its signed cross term."""
    before = [a - b for a, b in zip(lie_before, ref_before, strict=True)]
    after = [a - b for a, b in zip(lie_after, ref_after, strict=True)]
    update = [a - b for a, b in zip(after, before, strict=True)]
    count = len(before)
    energies = [math.fsum(v * v for v in row) for row in (before, after, update)]
    cross = math.fsum(a * b for a, b in zip(before, update, strict=True))
    return dict(elements=count, before_squared_l2=energies[0], after_squared_l2=energies[1],
                update_difference_squared_l2=energies[2], twice_before_dot_update=2 * cross)


def review_checkpoints(capture, frames):
    """Compare physical checkpoints in order. Adjacent captures must overlap by two convolution rows."""
    def squared_distance(left, right):
        return math.fsum((a-b)**2 for a, b in zip(left, right, strict=True))

    checkpoints = []
    previous = None
    for prefix, pins in frames:
        if prefix < 0 or (previous and prefix <= previous[0]):
            raise ValueError("Expected increasing generated-token counts")
        state, history = {}, {}
        for engine in ("lie", "reference"):
            name, files = pins[engine]
            state[engine] = read_f32(capture/name/"gdn46-state.f32", HEADS * WIDTH**2,
                                     files["gdn46-state.f32"])
            conv = read_f32(capture/name/"gdn46-conv.f32", LAGS * CHANNELS,
                            files["gdn46-conv.f32"])
            history[engine] = convolution_lags(conv, CHANNELS, reference=engine == "reference")
        adjacent = previous is not None and prefix == previous[0] + 1
        if adjacent:
            for engine in ("lie", "reference"):
                check_shift(previous[1][engine], history[engine])

        squared = []
        for h in range(HEADS):
            span = slice(h * WIDTH**2, (h + 1) * WIDTH**2)
            squared.append(squared_distance(state["lie"][span], state["reference"][span]))
        energy = math.fsum(squared)
        reference_energy = math.fsum(v*v for v in state["reference"])
        checkpoints.append(dict(generated_tokens=prefix,
                                state_rms=math.sqrt(energy / (HEADS * WIDTH**2)),
                                relative_to_reference_l2=math.sqrt(energy / reference_energy)
                                    if reference_energy else None,
                                per_head_rms=[math.sqrt(e / WIDTH**2) for e in squared],
                                convolution_lag_rms=[math.sqrt(squared_distance(a,b) / CHANNELS)
                                    for a,b in zip(history["lie"], history["reference"], strict=True)],
                                overlapping_lags_checked=adjacent))
        previous = prefix, history
    if not checkpoints:
        raise ValueError("Expected at least one checkpoint")
    return checkpoints


def review_boundary(capture, pins):
    """The caller verifies input IDs and output logits before comparing states."""
    states, histories = {}, {}
    for engine in ("lie", "reference"):
        for position in ("earlier", "terminal"):
            name = engine + "-" + position
            dst = capture / name
            state_file, conv_file = "gdn46-state.f32", "gdn46-conv.f32"
            states[name] = read_f32(dst / state_file, HEADS * WIDTH**2, pins[name][state_file])
            history = read_f32(dst / conv_file, LAGS * CHANNELS, pins[name][conv_file])
            histories[name] = convolution_lags(history, CHANNELS, reference=engine == "reference")
        check_shift(histories[engine + "-earlier"], histories[engine + "-terminal"])

    latest = {}
    for label, begin, end in (("q", 0, 2048), ("k", 2048, 4096), ("v", 4096, CHANNELS)):
        rows = {}
        for position in ("earlier", "terminal"):
            left = histories["lie-" + position][-1][begin:end]
            right = histories["reference-" + position][-1][begin:end]
            squared_error = math.fsum((x - y)**2 for x, y in zip(left, right, strict=True))
            rows[position] = math.sqrt(squared_error / len(left))
        latest[label] = rows
    heads = []
    for head in range(HEADS):
        lo, hi = head * WIDTH**2, (head + 1) * WIDTH**2
        heads.append(state_difference(states["lie-earlier"][lo:hi], states["reference-earlier"][lo:hi],
                                      states["lie-terminal"][lo:hi], states["reference-terminal"][lo:hi]))
    total = {k: math.fsum(row[k] for row in heads) for k in heads[0] if k != "elements"}
    n = HEADS * WIDTH**2
    return dict(recurrent_elements=n, overlapping_lags_exact_in_each_engine=True,
                newest_convolution_channel_RMS=latest, per_head=heads,
                recurrent_before_RMS=math.sqrt(total["before_squared_l2"] / n),
                recurrent_after_RMS=math.sqrt(total["after_squared_l2"] / n),
                recurrent_update_difference_RMS=math.sqrt(total["update_difference_squared_l2"] / n),
                totals=total)
