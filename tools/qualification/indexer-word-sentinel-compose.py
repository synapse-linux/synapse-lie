# SPDX-License-Identifier: MIT
"""Restore the exact native mark body in an unlinked extraction sentinel."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('word_composition', Q/'indexer-word-mark-compose.py')
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def compose(raw):
    candidate, receipt = parent.compose(raw)
    text = candidate.decode()
    for before, after in reversed(parent.EDITS):
        if text.count(after) != 1:
            raise ValueError('Ambiguous native mark inverse')
        text = text.replace(after, before, 1)
    text = text.replace('IndexerWordMarkKernel', 'IndexerWordMarkSentinelKernel')
    text = text.replace('lie_hip_qwen_indexer_word_mark(', 'lie_hip_qwen_indexer_word_mark_sentinel(')
    original = raw.decode()
    expected = original[original.index('__global__ void SelectMarkKernel('):
                        original.rindex('\n\n\n}\n#endif')]
    actual = text[text.index('__global__ void IndexerWordMarkSentinelKernel('):
                  text.index('\n}\nextern "C" bool ')]
    if actual.replace('IndexerWordMarkSentinelKernel', 'SelectMarkKernel') != expected:
        raise ValueError('Restored native mark body differs')
    generated = text.encode()
    return generated, dict(passed=True, native_numerical_body_exact=True,
        inherited_composition=receipt, generated_sha256=hashlib.sha256(generated).hexdigest(),
        extraction_sentinel_only=True, native_control_rebuilt=False,
        sentinel_linked=False, actual_HIP_compilation=False, GPU_used=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--reuse-exact', action='store_true')
    a = ap.parse_args()
    generated, receipt = compose(a.parent.read_bytes())
    expected = {'indexer-word-sentinel.hip': generated,
                'composition.json': (json.dumps(receipt, indent=2)+'\n').encode()}
    if a.output.exists():
        if (not a.reuse_exact or a.output.is_symlink() or not a.output.is_dir() or
                {p.name for p in a.output.iterdir()} != set(expected) or
                any((a.output/name).is_symlink() or not (a.output/name).is_file() or
                    (a.output/name).read_bytes() != raw for name, raw in expected.items())):
            raise ValueError('Existing sentinel differs; use a fresh output directory')
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        for name, raw in expected.items():
            with (a.output/name).open('xb') as f:f.write(raw)
    print(json.dumps(receipt))
