# SPDX-License-Identifier: MIT
"""Extract the exact generated host entry for a recorder-only C++ probe."""
import argparse
import hashlib
import json
from pathlib import Path


def extract(raw):
    text=raw.decode()
    anchor='extern "C" bool lie_hip_qwen_indexer_word_mark('
    if text.count(anchor)!=1:
        raise ValueError('Private host entry missing or ambiguous')
    entry=text[text.index(anchor):]
    if (entry.count('lie_qwen_indexer_float_carry_plan_make(binding, &plan)')!=1 or
            entry.count('hipLaunchKernelGGL(')!=1 or
            entry.count('return true;')!=1 or
            not entry.endswith('  return true;\n}\n')):
        raise ValueError('Private host entry structure changed')
    return entry.encode()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reuse-exact',action='store_true')
    args=ap.parse_args()
    raw=args.source.read_bytes()
    entry=extract(raw)
    if args.output.exists():
        if not args.reuse_exact or args.output.is_symlink() or not args.output.is_file() or args.output.read_bytes()!=entry:
            raise ValueError('Existing host entry differs; use a fresh output path')
    else:
        with args.output.open('xb')as f:f.write(entry)
    print(json.dumps(dict(passed=True,source_sha256=hashlib.sha256(raw).hexdigest(),
        entry_sha256=hashlib.sha256(entry).hexdigest(),actual_HIP_compilation=False,GPU_used=False)))
