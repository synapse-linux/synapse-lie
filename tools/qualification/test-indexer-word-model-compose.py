# SPDX-License-Identifier: MIT
"""Refuse incomplete model callers instead of silently composing a sibling."""
import argparse
import importlib.util
import json
from pathlib import Path


def run(root, parent):
    spec=importlib.util.spec_from_file_location('composer',root/'tools/qualification/indexer-word-model-compose.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    raw=parent.read_bytes()
    generated, proof=mod.compose(root,raw)
    assert proof['inverse_exact'] and proof['edits']==3
    assert mod.probe(root,generated)
    refused=0
    for edit in mod.recipe(root)['edits']:
        before=edit['old'].encode()
        for mutant in (raw.replace(before,b'/* missing selected boundary */',1),
                       raw+before,generated):
            try:mod.compose(root,mutant)
            except ValueError:refused+=1
            else:raise AssertionError('Broken/duplicate/already composed caller accepted')
    for text in ('lie_qwen_indexer_mark_word_select','IndexerWordMarkEnabled',
                 'lie_hip_qwen_indexer_float_carry_word','return false; // Accepted work must never retry another producer.'):
        mutant=generated.replace(text.encode(),b'broken_boundary',1)
        try:mod.probe(root,mutant)
        except ValueError:refused+=1
        else:raise AssertionError('Wrong actual model enqueue expression accepted')
    print(json.dumps(dict(passed=True,negative_controls=refused,composition=proof,
        actual_model_compiled=False,CPU_fixture_only=True,GPU_used=False)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--parent',type=Path,required=True)
    args=ap.parse_args();run(args.root.resolve(),args.parent.resolve())
