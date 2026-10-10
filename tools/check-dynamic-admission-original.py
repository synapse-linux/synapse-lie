# SPDX-License-Identifier: MIT
"""Compare HOST admission/room metadata with unchanged frozen Python methods.

Only control methods execute. Slot selection, memory-gate admission, tensor
storage and prefill/numerical work are explicit fixtures, never model forward.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'admit', '_slot_for', '_grow', '_make_room', '_fill', 'round'}


def original():
    root = ROOT/'third_party/tensorfold-v061-path'
    manifest = json.loads((root/'manifest.json').read_text())
    name = 'src/tensorfold/families/qwen4_exp/cuda/multi.py'
    path = root/name
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == manifest['files'][name], 'Frozen recipe-patched source changed'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'MultiDecoder')
    # Method ASTs (including decorators/body) are used unchanged. Other class
    # methods/imports are omitted to keep fixture-only dependencies explicit.
    selected = ast.ClassDef(name=cls.name, bases=[], keywords=[], body=[n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS], decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), selected], type_ignores=[])
    torch = NS(no_grad=lambda: lambda fn: fn, cuda=NS(is_available=lambda: True, empty_cache=lambda: None))
    ns = {'torch': torch, 'STEP': 8192, 'time': NS(perf_counter=lambda: 0),
          'prefixes': NS(slot_for=lambda decoder, prompt, reuse: (decoder.free.pop(), None, 0)),
          '_slot': lambda *args: NS(), 'prefill_begin': lambda *args, **kwargs: 0,
          'image_rows': NS(begin=lambda *args: None), 'entry_end': len}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), ns)
    return ns['MultiDecoder'], sha, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve();out.mkdir(parents=True, exist_ok=False)
    result = subprocess.run([str(args.binary.resolve())], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (out/'native.stdout').write_bytes(result.stdout);(out/'native.stderr').write_bytes(result.stderr)
    proof = {'scope': 'HOST frozen source control/admission only; no model, allocator, global memory gate, GPU, timing or numerical equivalence',
             'binary_exit_code': result.returncode, 'exit_code': result.returncode}
    if result.returncode:
        (out/'result.json').write_text(json.dumps(proof, indent=2)+'\n');raise SystemExit(result.returncode)
    records = [json.loads(line) for line in result.stdout.decode().splitlines() if line.startswith('{')]
    rows = [v for v in records if v.get('scope') == 'dynamic-admission'];assert len(rows) == 1
    native = rows[0];cls, sha, manifest = original()
    trace = {'needed': [], 'resized': [], 'empty_cache_calls': 0}
    class State:
        def __init__(self):
            self.capacity, self.limit, self.pos, self.mtp_len = 256, native['physical_limit'], 0, 0
        def cache_bytes(self, capacity=None):
            size = self.capacity if capacity is None else capacity
            return size*1344+(size+3)//4*256
        def layer_bytes(self, capacity):
            return capacity*1088
        def resize(self, capacity):
            before = self.cache_bytes();self.capacity = capacity;trace['resized'].append(capacity);return self.cache_bytes()-before
    grow = cls._grow
    def observed(self, state, needed, **kwargs):
        trace['needed'].append(min(state.limit, needed))
        return grow(self, state, needed, **kwargs)
    cls._grow = observed
    # The original method's torch namespace is retained, with a forwarding
    # empty-cache diagnostic. No tensors or numerical kernel are fabricated.
    def empty():
        trace['empty_cache_calls'] += 1
    grow.__globals__['torch'].cuda.empty_cache = empty
    decoder = cls.__new__(cls);state = State()
    decoder.capacity, decoder.depth, decoder.prefill_rows = native['physical_limit'], 6, native['chunk']
    decoder.free, decoder.streams, decoder.filling, decoder.fills = [state], {}, [], {}
    decoder.w = decoder.buf = decoder.mbuf = decoder.pbuf = decoder.vision = decoder.points = None
    decoder.copy, decoder.next_id = False, 1
    decoder.memory_gate = NS(fits=lambda n: True, take=lambda n: None, waits=0)
    decoder.converged=True
    stream = NS(prompt=[1]*native['prompt_tokens'], count=native['outputs'], draft=False, vision=None, done=False, waiting=False, drafts=[],constraint=None,out=[1])
    decoder.admit(stream)
    assert stream.count == native['outputs'] and stream.st is state
    # Execute the ORIGINAL round/_fill bodies. A metadata-only prompt pass
    # advances its explicit fixture frontier; stop at stage BEFORE any forward.
    # The first round checks room while filling, then joins the completed pass
    # into decode without another room check. A hand-called _make_room after
    # this fixture pass would change the source placement and hide that fact.
    class DispatchBoundary(Exception):
        pass
    passes=[]
    def prompt_pass():
        rows=min(native['chunk'],len(stream.prompt)-state.pos)
        passes.append(rows);state.pos+=rows
        if state.pos==len(stream.prompt):
            decoder.filling.remove(stream);decoder.streams[stream.sid]=stream
        return []
    decoder._pass=prompt_pass;decoder.arrived=lambda: False
    def boundary(*args):
        raise DispatchBoundary()
    cls.round.__globals__['stage']=boundary
    for index in range(native['outputs']-1):
        try:
            decoder.round()
        except DispatchBoundary:
            pass
        else:
            raise AssertionError('Original round never reached its explicit pre-forward boundary')
        assert state.pos==native['prompt_tokens']+index and not stream.waiting
        state.pos+=1  # Explicit accepted decode metadata, never fake forward.
    assert sum(passes)==native['prompt_tokens'] and max(passes)<=native['chunk']
    assert native['needed'] == trace['needed'] and native['resized'] == trace['resized']
    assert native['version'] == len(trace['resized']) and trace['empty_cache_calls'] == len(trace['resized'])
    proof.update(exit_code=0, native=native, original=trace, frozen_source_sha256=sha,
                 source_pin=manifest['source_pin'], recipe_pin=manifest['recipe_pin'],
                 original_ast_methods=sorted(METHODS),
                 original_rounds_to_pre_forward_boundary=native['outputs']-1,
                 metadata_prompt_piece_rows=passes,
                 binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest())
    (out/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({'exit_code': 0, 'needed': trace['needed'], 'resized': trace['resized']}))


if __name__ == '__main__':
    main()
