# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import math
import struct

path = Path(__file__).with_name("review-hc-mix-parallel.py")
spec = importlib.util.spec_from_file_location("review_hmp", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Negative numerical control accepted")
m.exact_pair(b"a", b"a")
rejects(lambda: m.exact_pair(b"a", b"b"))
rejects(lambda: m.exact_pair(b"a", b"aa"))
low = (0.0,) * 320
up = [low] * 4
norm = [(1.0, 1.0, 1.0)] * 4
assert m.numerical(.5, low, up, norm, 0) == 0
assert m.numerical(.5, low, up, norm, 1) == 0
rejects(lambda: m.numerical(.625, low, up, norm, 0))
rejects(lambda: m.numerical(float("nan"), low, up, norm, 0))
rejects(lambda: m.read_exact(__import__("io").BytesIO(b"a"), 2))
for kind, width in [("f32", 4), ("f16", 2), ("q8", 1)]:
    raw = b"\xa5" * (m.G * width) + b"\0" * (32 * width) + b"\xa5" * (m.G * width)
    m.checked_array(__import__("io").BytesIO(raw + raw), 64, width, kind, 32)
    bad = bytearray(raw);bad[m.G * width] ^= 1
    rejects(lambda: m.checked_array(__import__("io").BytesIO(raw + bad), 64, width, kind, 32))
    bad = bytearray(raw);bad[0] = 0
    rejects(lambda: m.checked_array(__import__("io").BytesIO(bad + bad), 64, width, kind, 32))
print("Independent HC saved-array and FP64 negative controls passed")
