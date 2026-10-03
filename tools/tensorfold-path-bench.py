#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Direct control for the same complete imported engine used by the C17 entry."""
import argparse
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser()
for key in ['root', 'model', 'tokens', 'output']:
    p.add_argument('--' + key, required=True)
for key, value in [('context', 262144), ('slots', 5), ('depth', 6), ('concurrency', 1),
                   ('output-tokens', 32), ('warmups', 1), ('repetitions', 5), ('top-k', 20), ('seed', 1234)]:
    p.add_argument('--' + key, type=int, default=value)
p.add_argument('--temperature', type=float, default=0)
p.add_argument('--top-p', type=float, default=.95)
p.add_argument('--drafts', choices=['on', 'off'], default='off')
a = p.parse_args()
if a.drafts == 'on' and not 1 <= a.depth <= 15:
    p.error('Drafts require depth from 1 to 15')
sys.path.insert(0, str(Path(a.root).resolve() / 'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
ids = [int(word) for word in Path(a.tokens).read_text().split()]
with Path(a.output).open('x') as output:
    engine = PathEngine(a.root, a.model, a.context, a.slots, a.depth, .6, 'int8')
    output.write(engine.header + '\n')
    output.flush()
    for trial in range(a.warmups + a.repetitions):
        output.write(json.dumps({'event': 'trial_begin', 'trial': trial, 'warmup': trial < a.warmups,
                                 'mode': 'python-direct'}) + '\n')
        output.write(engine.run(ids, a.output_tokens, a.concurrency, a.temperature,
                                a.top_k, a.top_p, a.seed, a.drafts == 'on') + '\n')
        output.flush()
        print(f'Completed trial {trial}', flush=True)
    engine.close()
    output.write(json.dumps({'event': 'complete', 'exit_code': 0}) + '\n')
