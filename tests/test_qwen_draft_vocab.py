# SPDX-License-Identifier: MIT
"""Compare every embedded ID and clipping boundary with the pinned source data."""
import hashlib
from pathlib import Path
import subprocess
import sys

binary, root = sys.argv[1], Path(sys.argv[2])
source = root / "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/draft_vocab.txt"
assert hashlib.sha256(source.read_bytes()).hexdigest() == "88d5b483a849ae9245b78b69f41f11cdfc8b5c024f0786c1c8196263857cc93e"
ids = sorted({int(value) for value in source.read_text().split()})
cases = [0, 129, 73620, 73621, 73623, 73624, 73625, 73630, 248076, 248077, 249344, 1048576]
checked = 0
for vocab in cases:
    result = subprocess.run([binary, "--ids", str(vocab)], capture_output=True, text=True, check=True)
    actual = [int(value) for value in result.stdout.split()]
    expected = [i for i in ids if i < vocab]
    assert actual == expected, (vocab, len(actual), len(expected))
    checked += len(expected)
print(f"Pinned default vocabulary: all {len(ids)} IDs and {len(cases)} clipping cases / {checked} IDs PASS (METADATA ONLY)")
