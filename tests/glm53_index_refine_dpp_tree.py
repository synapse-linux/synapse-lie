#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the lane-zero F32 reduction tree of the optional DPP row shifts."""


def add(a, b):
    return ('+', a, b) if a is not None and b is not None else None


def shuffle_down(values, offset):
    return [values[lane + offset] if lane + offset < 32 else None
            for lane in range(32)]


def row_shift_left(values, offset):
    return [values[lane + offset]
            if lane // 16 == (lane + offset) // 16 else None
            for lane in range(32)]


def step(values, moved):
    return [add(a, b) for a, b in zip(values, moved)]


def main():
    original = list(range(32))
    candidate = original.copy()
    for offset in (16, 8, 4, 2, 1):
        original = step(original, shuffle_down(original, offset))
        shifted = (shuffle_down(candidate, offset) if offset == 16 else
                   row_shift_left(candidate, offset))
        candidate = step(candidate, shifted)
    assert original[0] == candidate[0]
    print('DPP row shifts preserve the exact lane-zero 32-input addition tree')


if __name__ == '__main__':
    main()
