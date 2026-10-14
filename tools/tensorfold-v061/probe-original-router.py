# SPDX-License-Identifier: MIT
"""Replay the unchanged original top-k on saved logits and save its compiler artifacts."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

p = argparse.ArgumentParser(description=__doc__)
for key in ('source-root', 'inputs', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.source_root / 'third_party/tensorfold-v061-path/src'))
import numpy as np
import torch
import triton
from tensorfold.cuda.moe import _topk_rows

def load(name):
    return torch.from_numpy(np.frombuffer((a.inputs / name).read_bytes(), dtype=np.float32).copy()).cuda()

logits = load('moe-083-logits.bin').reshape(2048, 513)
picks = torch.empty((2048, 11), dtype=torch.int32, device='cuda')
weights = torch.empty((2048, 11), dtype=torch.float32, device='cuda')
kernel = _topk_rows[(2048,)](logits, picks, weights, NE=512, NL=513, TOPK=10, SLOTS=11,
                            BLOCK=1024, SLOTP=16, num_warps=4)
torch.cuda.synchronize()
ptx = kernel.asm['ptx']
(a.output / 'current-original-topk.ptx').write_text(ptx)
(a.output / 'compiler-inspection.json').write_text(json.dumps({'ptx': ptx, 'ttgir': str(kernel.asm['ttgir'])}, indent=2) + '\n')
record = {'rows': 2048, 'weights': 22528, 'source': 'Unchanged current original _topk_rows',
          'compiler_artifacts_sha256': {}, 'inputs_sha256': hashlib.sha256((a.inputs / 'moe-083-logits.bin').read_bytes()).hexdigest()}
for kind in ('cubin', 'ttir', 'ttgir'):
    raw = kernel.asm[kind]
    raw = raw if isinstance(raw, bytes) else raw.encode()
    path = a.output / ('current-original-topk.' + kind)
    path.write_bytes(raw)
    record['compiler_artifacts_sha256'][kind] = hashlib.sha256(raw).hexdigest()
record['compiler_artifacts_sha256']['ptx'] = hashlib.sha256(ptx.encode()).hexdigest()
for field, tensor in (('weights', weights), ('picks', picks)):
    actual = tensor.cpu().numpy().tobytes()
    expected = (a.inputs / ('moe-083-' + field + '.bin')).read_bytes()
    assert actual == expected, 'Original replay differs: ' + field
    (a.output / ('replayed-original-' + field + '.bin')).write_bytes(actual)
record['replayed_weights_exact'] = True
record['replayed_picks_exact'] = True
record['exit_code'] = 0
(a.output / 'original-replay.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
