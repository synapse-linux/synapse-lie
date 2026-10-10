#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Direct control for the same complete imported engine used by the C17 entry."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
for key in ['root', 'model', 'output']:
    p.add_argument('--' + key, required=True)
inputs=p.add_mutually_exclusive_group(required=True)
inputs.add_argument('--tokens')
inputs.add_argument('--token-sequence')
inputs.add_argument('--workload-plan')
for key, value in [('context', 262144), ('slots', 5), ('depth', 6), ('concurrency', 1),
                   ('output-tokens', 32), ('warmups', 1), ('repetitions', 5), ('top-k', 20), ('seed', 1234)]:
    p.add_argument('--' + key, type=int, default=value)
p.add_argument('--temperature', type=float, default=1)
p.add_argument('--top-p', type=float, default=.95)
p.add_argument('--drafts', choices=['on', 'off'], default='on')
p.add_argument('--engine-version', choices=['v0.6.1', 'v0.3.6.3'], default='v0.6.1')
p.add_argument('--vision', choices=['on', 'off'], default='on')
p.add_argument('--source-root')
p.add_argument('--idle-ms', type=int, default=0)
p.add_argument('--stagger-after-first-output', action='store_true')
p.add_argument('--reactive-library')
p.add_argument('--reactive-credit',type=int,default=8)
p.add_argument('--reactive-hold-ms',type=int,default=0)
a = p.parse_args()
if a.drafts == 'on' and not 1 <= a.depth <= 15:
    p.error('Drafts require depth from 1 to 15')
if not 0 <= a.idle_ms <= 60000 or (a.vision == 'on' and a.slots < 2):
    p.error('Invalid complete-path profile or idle interval')
if a.stagger_after_first_output and (a.workload_plan or a.reactive_library or a.concurrency < 2 or a.output_tokens < 2):
    p.error('Staggered arrivals require ordinary multi-request trials with at least two outputs')
if a.source_root and not a.source_root.startswith('/'):
    p.error('Source root must be absolute')
if not 0<=a.reactive_credit<=64 or not 0<=a.reactive_hold_ms<=60000 or (a.reactive_library and
        (not a.reactive_library.startswith('/') or a.engine_version!='v0.6.1' or a.slots<2 or
         (not a.reactive_credit and not a.reactive_hold_ms))) or (not a.reactive_library and (a.reactive_credit!=8 or a.reactive_hold_ms)):
    p.error('Invalid reactive core profile')
sys.path.insert(0, str(Path(a.root).resolve() / 'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
jobs=[]
if a.workload_plan:
    for line in Path(a.workload_plan).read_text().splitlines():
        fields=line.split('\t')
        if len(fields)!=8:
            p.error('Workload plan requires eight tab-separated fields')
        label,path,count,width,temperature,seed,warmup,idle=fields
        if not 1<=len(label)<=63 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in label):
            p.error('Invalid workload label')
        if any(not text or not text.isascii() or not text.isdecimal() for text in (count,width,seed,warmup,idle)):
            p.error('Workload plan integers must be unsigned decimal')
        try:
            count,width,seed,warmup,idle=map(int,(count,width,seed,warmup,idle));temperature=float(temperature)
        except ValueError:
            p.error('Invalid workload plan values')
        if not math.isfinite(temperature) or not 1<=count<=4294967295 or not 1<=width<=a.slots or not 0<=seed<=18446744073709551615 or warmup not in (0,1) or not 0<=idle<=60000:
            p.error('Invalid workload plan geometry')
        jobs.append(dict(label=label,path=path,count=count,width=width,temperature=temperature,seed=seed,warmup=bool(warmup),idle=idle))
    if not 1<=len(jobs)<=200:
        p.error('Workload plan must contain from one to 200 trials')
else:
    paths=Path(a.token_sequence).read_text().splitlines() if a.token_sequence else [a.tokens]*(a.warmups+a.repetitions)
    if len(paths)!=a.warmups+a.repetitions:
        p.error('Physical token sequence must contain one file per trial')
    jobs=[dict(label='single',path=path,count=a.output_tokens,width=a.concurrency,temperature=a.temperature,
               seed=a.seed,warmup=trial<a.warmups,idle=a.idle_ms) for trial,path in enumerate(paths)]
if (a.token_sequence or a.workload_plan) and any(not j['path'].startswith('/') or len(j['path'])>4096 or '\0' in j['path'] for j in jobs):
    p.error('Physical token paths must be absolute')
for j in jobs:
    j['ids']=[int(word) for word in Path(j['path']).read_text().split()]
    if not j['ids'] or len(j['ids'])+j['count']>a.context or any(i<0 or i>2147483647 for i in j['ids']):
        p.error('Invalid physical token sequence or context')
with Path(a.output).open('x') as output:
    engine = PathEngine(a.root, a.model, a.context, a.slots, a.depth, .6, 'int8',
                        a.engine_version, a.vision == 'on', a.source_root or a.root)
    if a.reactive_library:engine.enable_reactive(a.reactive_library,a.reactive_credit,a.reactive_hold_ms)
    output.write(engine.header + '\n')
    output.flush()
    for trial,j in enumerate(jobs):
        output.write(json.dumps({'event': 'trial_begin', 'trial': trial, 'warmup': j['warmup'],
                                 'mode': 'python-direct','workload':j['label']}) + '\n')
        output.write(engine.run(j['ids'],j['count'],j['width'],j['temperature'],
                                a.top_k,a.top_p,j['seed'],a.drafts == 'on',
                                stagger_after_first_output=a.stagger_after_first_output) + '\n')
        output.flush()
        print(f'Completed trial {trial}', flush=True)
        if j['idle'] and trial + 1 < len(jobs):
            time.sleep(j['idle'] / 1000)
    engine.close()
    output.write(json.dumps({'event': 'complete', 'exit_code': 0}) + '\n')
