#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic qwen35 GGUF catalog; no original weights or GPU access."""
from pathlib import Path
import subprocess
import struct
import sys
from glm53_tokenizer_test import alphabet, fixture


def main():
    unit, directory = map(Path, sys.argv[1:])
    directory.mkdir(parents=True, exist_ok=True)
    base = [alphabet()[b] for b in range(256)]
    tokens = base + ['ab', 'abc', '<|im_start|>', '<think>', '<|foo|>',
                     '<0xFF>', 'plain🙂', '<|im_end|>', '<|endoftext|>']
    good = directory / 'qwen35.gguf'
    good.write_bytes(fixture(tokens, [], ['a b', 'ab c'], pre='qwen35',
                             include_types=False,
                             extra_metadata=[('tokenizer.ggml.eos_token_id', 4,
                                              struct.pack('<I', 259))]))
    subprocess.run([str(unit), str(good), 'accept'], check=True)
    metadata_only = directory / 'qwen35-metadata-only.gguf'
    metadata_only.write_bytes(fixture(tokens, [], ['a b', 'ab c'], pre='qwen35',
        include_types=False, metadata_only=True, extra_metadata=[
            ('tokenizer.ggml.eos_token_id', 4, struct.pack('<I', 259)),
            ('split.no', 2, struct.pack('<H', 0)),
            ('split.count', 2, struct.pack('<H', 4))]))
    subprocess.run([str(unit), str(metadata_only), 'accept'], check=True)
    for name, bad_tokens, pre in [
        ('duplicate', tokens + ['a'], 'qwen35'),
        ('missing-byte', tokens[:42] + ['xx'] + tokens[43:], 'qwen35'),
        ('wrong-split', tokens, 'glm4'),
    ]:
        path = directory / f'{name}.gguf'
        path.write_bytes(fixture(bad_tokens, [], ['a b'], pre=pre, include_types=False))
        subprocess.run([str(unit), str(path), 'reject'], check=True)
    print('Qwen35 synthetic GGUF admission and token IDs pass')


if __name__ == '__main__':
    main()
