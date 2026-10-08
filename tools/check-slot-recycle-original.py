# SPDX-License-Identifier: MIT
"""Compare retired-slot HOST controls with unchanged State.reset and _shrink.

Synthetic byte arrays replace tensor storage; no CPU/GPU model forward,
allocator, shared-bank-layout, startup warmup or performance qualification.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'third_party/tensorfold-v061-path'
spec = importlib.util.spec_from_file_location('byte_reference', ROOT/'tools/check-cache-storage-original.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class Tensor(reference.Tensor):
    def zero_(self):
        self.value.fill(0)
        return self

    def fill_(self, value):
        self.value.fill(value)
        return self


class BytesTorch(reference.BytesTorch):
    def zeros(self, shape, dtype, device):
        return Tensor(self, shape, dtype, device)


def expected(bits, head):
    torch = BytesTorch()
    ns = dict(torch=torch, GROUP=32, SCALE_DTYPE='f16', DTYPES=('bf16', 'int8', 'int4'),
              BITS_OF={'bf16':16,'int8':8,'int4':4})
    reference.execute(BASE/'src/tensorfold/families/qwen4_exp/cuda/kvcache.py', ns,
                      {'KVCache'}, {'check','row_bytes'}, None)
    ns['kvcache'] = SimpleNamespace(**{n:ns[n] for n in ('KVCache','check','row_bytes')})
    ns.update(np=reference.np, gdn_mod=SimpleNamespace(GDNScratch=lambda *a: SimpleNamespace()))
    methods = {'__init__','cache_bytes','layer_bytes','ensure','resize','reset','set_pos','set_rope_delta','set_mtp_len'}
    reference.execute(BASE/'src/tensorfold/families/qwen4_exp/cuda/state.py', ns, {'State'}, {'_rows'}, methods)
    gate_spec = importlib.util.spec_from_file_location('original_memory_gate', BASE/'src/tensorfold/cuda/memory_gate.py')
    gate = importlib.util.module_from_spec(gate_spec)
    gate_spec.loader.exec_module(gate)
    ns['FIRST'] = 256
    reference.execute(BASE/'src/tensorfold/families/qwen4_exp/cuda/multi.py', ns, {'MultiDecoder'}, set(), {'_shrink'})
    cfg = SimpleNamespace(conv_kernel=4,conv_dim=5120,nk=8,nv=24,dv=128,dk=128,index_ratio=4,index_dim=128,
        kv_heads=2,head_dim=256,streams=1,hidden=512,ple_kernel=4,ngram_size=3,ple_layers=[0,2],
        ngram=lambda i: SimpleNamespace(initial_history=lambda: [99,99]))
    weights = SimpleNamespace(cfg=cfg,device='synthetic-host-bytes',mtp=SimpleNamespace() if head else None,
        layers=[SimpleNamespace(linear=True,index=0),SimpleNamespace(linear=False,index=1),SimpleNamespace(linear=True,index=2)])
    state = ns['State'](weights,256,33,{0:'bf16',4:'int4',8:'int8'}[bits],limit=8199)
    owner = object.__new__(ns['MultiDecoder'])
    owner.w,owner.memory_gate = weights,gate.MemoryGate(1 << 62,0)
    versions = [state.version]
    state.ensure(257);versions.append(state.version)
    state.conv.value.fill(0x45);state.rec.value.fill(0x45);state.ple_tail.value.fill(0x45)
    state.kc[0].k.value.fill(0x69);state.set_pos(1)
    state.reset(weights)
    assert state.pos == 0 and state.version == 1 and state.capacity == 8192
    assert state.ple_history == [99,99] and state.cur == [0,0]
    assert not state.conv.value.any() and not state.rec.value.any() and not state.ple_tail.value.any()
    assert state.kc[0].k.value.reshape(-1)[0] == 0x69
    owner._shrink(state);versions.append(state.version)
    owner._shrink(state);assert state.version == versions[-1]
    state.ensure(257);versions.append(state.version)
    state.set_pos(1);owner._shrink(state);versions.append(state.version)
    assert state.pos == state.mtp_len == state.mtp_drafted == state.rope_delta == 0
    return dict(scope='retired-slot-lifecycle-HOST-BYTES',kv_bits=bits,head=head,versions=versions,
                reset_allocations=0,reset_drains=0,final_capacity=state.capacity)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ctest-log',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    proof = dict(scope=__doc__,exit_code=125,errors=[],cases=[],gpu_forward=False,cpu_model_forward=False,
                 original_bodies_unchanged=True,complete_algorithm_accepted=False,performance_accepted=False)
    try:
        manifest = json.loads((BASE/'manifest.json').read_text())
        names = ['src/tensorfold/families/qwen4_exp/cuda/'+n for n in ('state.py','kvcache.py','multi.py')]
        names.append('src/tensorfold/cuda/memory_gate.py')
        hashes = {n:hashlib.sha256((BASE/n).read_bytes()).hexdigest() for n in names}
        assert all(manifest['files'][n] == sha for n,sha in hashes.items())
        proof.update(source_pin=manifest['source_pin'],original_source_sha256=hashes,
                     ctest_log_sha256=hashlib.sha256(a.ctest_log.read_bytes()).hexdigest(),
                     observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     byte_fixture_sha256=hashlib.sha256((ROOT/'tools/check-cache-storage-original.py').read_bytes()).hexdigest())
        records = [json.loads(line) for line in a.ctest_log.read_text().splitlines()
                   if line.startswith('{"scope":"retired-slot-lifecycle-HOST-BYTES"')]
        assert len(records) == 6 and {(r['kv_bits'],r['head']) for r in records} == {(b,h) for b in (0,4,8) for h in (0,1)}
        for actual in records:
            wanted = expected(actual['kv_bits'],actual['head'])
            proof['cases'].append(dict(actual=actual,original=wanted,equal=actual==wanted))
            assert actual == wanted
        proof['exit_code'] = 0
    except BaseException as e:
        proof['errors'].append(dict(type=type(e).__name__,message=str(e)))
    (a.output/'result.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps({k:proof[k] for k in ('exit_code','errors')} | dict(cases=len(proof['cases']))))
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
