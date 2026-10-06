# SPDX-License-Identifier: MIT
"""Compare actual C admission metadata against the unchanged original MemoryGate."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--binary',type=Path,required=True)
parser.add_argument('--source-root',type=Path,required=True)
args=parser.parse_args()
source=args.source_root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/memory_gate.py'
before=hashlib.sha256(source.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('original_memory_gate_controls',source)
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
process=subprocess.run([str(args.binary.resolve()),'--trace'],capture_output=True,text=True)
if process.returncode:
    print(process.stdout,end='')
    print(process.stderr,end='')
    raise SystemExit(process.returncode)
records=json.loads(process.stdout)
assert len(records)==2048
context=dict(available=0,calls=0)


def live():
    context['calls']+=1
    return context['available']


current=None
gates=0
for record in records:
    if record['case']!=current:
        current=record['case'];context['calls']=0
        gate=original.MemoryGate(record['room'],record['reserve'],live if record['live'] else None)
        gates+=1
    context['available']=record['available']
    operation=record['operation']
    if operation=='fits':
        assert gate.fits(record['a'])==bool(record['fit']),record
    elif operation=='take':
        gate.take(record['a'])
    elif operation=='give':
        gate.give(record['a'])
    else:
        assert operation=='count'
        gate.waits+=record['a'];gate.ends+=record['b']
    assert (gate.held,gate.waits,gate.ends,context['calls'])==(record['held'],record['waits'],record['ends'],record['live_calls']),record
assert gates==8 and hashlib.sha256(source.read_bytes()).hexdigest()==before
print(json.dumps(dict(exit_code=0,original_source_sha256=before,
    original_module_loaded_unchanged=True,metadata_operations_compared=2048,cases=gates,
    gpu_forward=False,cpu_model_forward=False,global_cuda_allocator_or_slot_integration_accepted=False)))
