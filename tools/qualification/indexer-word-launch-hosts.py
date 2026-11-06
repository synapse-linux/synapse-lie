# SPDX-License-Identifier: MIT
"""Extract the actual two host entry bodies, without numerical compilation."""
import hashlib
import importlib.util
import json
from pathlib import Path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def compose(root):
    here = root/'tools/qualification'
    source = root/'kernels/hip/qwen_flash/indexer_query_pair.hip'
    raw = source.read_bytes()
    anchor = 'extern "C" bool lie_hip_qwen_indexer_pair('
    text = raw.decode()
    if text.count(anchor) != 1 or not text.endswith('}\n#endif\n'):
        raise ValueError('Original scorer host entry boundary changed')
    score = text[text.index(anchor):-len('#endif\n')]
    if score.count('hipLaunchKernelGGL(') != 2 or score.count('return true;') != 1:
        raise ValueError('Original scorer host enqueue chain changed')
    composer = module(here/'indexer-word-mark-compose.py', 'word_mark')
    extractor = module(here/'indexer-word-host-entry.py', 'word_entry')
    word, _ = composer.compose((root/'kernels/hip/qwen_flash/indexer.hpp').read_bytes())
    entry = extractor.extract(word)
    # These are exactly the aliases from the selected float-carry translation
    # unit. The original scorer and generated word host bodies stay unchanged.
    aliases = b'''#define LIE_INDEXER_PLAN_MAKE lie_qwen_indexer_float_carry_plan_make
#define lie_hip_qwen_indexer_pair lie_hip_qwen_indexer_float_carry
#define IndexerQueryPairScore IndexerQueryFloatCarry4Score
'''
    suffix = b'''#undef IndexerQueryPairScore
#undef lie_hip_qwen_indexer_pair
#undef LIE_INDEXER_PLAN_MAKE
'''
    selected = (root/'kernels/hip/qwen_flash/indexer_float_carry.hip').read_bytes()
    for line in aliases.decode().splitlines():
        if selected.decode().splitlines().count(line) != 1:
            raise ValueError('Selected scorer alias differs from actual host fixture')
    if '#define LIE_INDEXER_QUERY_REUSE 4' not in selected.decode().splitlines():
        raise ValueError('Selected scorer is not four-query reuse')
    result = aliases+score.encode()+suffix+entry
    receipt = dict(passed=True, original_source_sha256=hashlib.sha256(raw).hexdigest(),
        selected_scorer_source_sha256=hashlib.sha256(selected).hexdigest(),
        original_entry_sha256=hashlib.sha256(score.encode()).hexdigest(),
        word_source_sha256=hashlib.sha256(word).hexdigest(),
        word_entry_sha256=hashlib.sha256(entry).hexdigest(),
        generated_host_probe_sha256=hashlib.sha256(result).hexdigest(),
        original_entry_body_changed=False, word_entry_body_changed=False,
        HIP_compiled=False, numerical_kernels_executed=False, GPU_used=False)
    return result, receipt


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--reuse-exact', action='store_true')
    args = ap.parse_args()
    raw, receipt = compose(args.root.resolve())
    if args.output.exists():
        if not args.reuse_exact or args.output.is_symlink() or args.output.read_bytes() != raw:
            raise ValueError('Existing host entry extraction differs')
    else:
        with args.output.open('xb') as f:
            f.write(raw)
    print(json.dumps(receipt))
