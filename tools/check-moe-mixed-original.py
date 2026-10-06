# SPDX-License-Identifier: MIT
"""Original mixed-expert HOST row/order oracle; no tensor/model arithmetic."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS


class Tensor:
    def __init__(self, shape, element_bytes=2, name='', first=0, trace=None):
        self.shape, self.element_bytes, self.name = tuple(shape), element_bytes, name
        self.first, self.trace = first, trace

    @property
    def row_bytes(self):
        return math.prod(self.shape[1:])*self.element_bytes

    def __getitem__(self, item):
        assert isinstance(item, slice) and item.step in (None, 1)
        start, stop, _ = item.indices(self.shape[0])
        return Tensor((max(0, stop-start), *self.shape[1:]), self.element_bytes,
                      self.name, self.first+start, self.trace)

    def copy_(self, other):
        assert self.shape == other.shape and other.name == 'decode.mixed'
        assert self.name == 'prefill.mixed'
        self.trace.append('copy')

    def view(self, *shape):
        shape = list(shape)
        if -1 in shape:
            index = shape.index(-1)
            shape[index] = math.prod(self.shape)//math.prod(s for s in shape if s != -1)
        assert math.prod(shape) == math.prod(self.shape)
        return Tensor(shape, self.element_bytes, self.name, self.first, self.trace)


def extract(path, names, namespace):
    tree = ast.parse(path.read_text())
    methods = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and
                    n.name == name) for name in names]
    before = [ast.dump(n) for n in methods]
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
                         names=[ast.alias(name='annotations')], level=0), *methods],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    assert [ast.dump(n) for n in methods] == before


def original(forward, moe_source, experts_source, rp, rd):
    trace, pre = [], []
    dims, slots, width = 2560, 11, 640
    rows = rp+rd
    tree = ast.parse(experts_source.read_text())
    tile = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign) and
                            any(isinstance(t, ast.Name) and t.id == 'PREFILL_TILE' for t in n.targets)))
    def tensor(shape, size=2, name=''):
        return Tensor(shape, size, name, trace=trace)
    def buffer(n, name, prefill):
        return NS(rows=n, prefill=prefill, ids=tensor((n,), 4),
                  h=tensor((n, dims*4)), mixed=tensor((n, dims), name=name+'.mixed'),
                  inj_a=tensor((n, 4)), inj_m=tensor((n, 4)),
                  branch=tensor((n, dims)))
    db, pb = buffer(rd, 'decode', False), buffer(rows, 'prefill', True)
    pb.moe = NS(logits=tensor((rows, 513), 4), pick=tensor((rows, slots), 4),
                act=tensor((rows, slots, width)), plan=object(),
                y=tensor((rows, slots, dims)), wts=tensor((rows, slots), 4))
    cfg = NS(streams=4, hidden=dims, low=320, eps=1e-6, top_k=10, experts=512)
    layer = NS(ple=None, linear=True, attn_hc='attention', mlp_hc='mlp',
               moe=NS(router=object(), experts=NS(kernel='qmm', width=width, dims=dims)))
    w = NS(cfg=cfg, layers=[layer], comm=None, x3=None, mixer=object())
    def router(x, weights, logits):
        assert x.shape == (rows, dims) and logits.shape == (rows, 513)
        trace.append('router')
    def selection(logits, buf, top_k, experts):
        assert logits.shape[0] == rows and top_k == 10 and experts == 512
        trace.append('select')
    def route(pick, plan, tile):
        assert pick.shape == (rows, slots) and plan is pb.moe.plan and tile == 64
        trace.append('group')
    def gate_up(x, ex, plan, act, count):
        assert count == rows and x.shape == (rows, dims) and act.shape == (rows*slots, width)
        trace.append('gate_up')
    def down(act, ex, plan, y, count):
        assert count == rows and y.shape == (rows*slots, dims)
        trace.append('down')
    mn = dict(router=router, select_rows=selection,
              grouped=NS(PREFILL_TILE=tile, route=route, gate_up=gate_up, down=down))
    extract(moe_source, ['select', 'moe'], mn)
    def hc(hc_weight, b, count, *args, **kwargs):
        pre.append(('prefill' if b.prefill else 'decode', hc_weight, count))
    def gdn(layer_arg, weights, segs, b, count, cuts):
        pre.append(('prefill' if b.prefill else 'decode', 'gdn', count))
        return 1, b.branch
    fn = dict(_embed=lambda *args: None, image_rows=NS(embed=lambda *args: None),
              hc_block=hc, gdn_block=gdn, moe_mod=NS(moe=mn['moe']),
              finish=lambda weights, mixer, b, count, pending, **kwargs: pending)
    extract(forward, ['_pre_moe', 'moe_block', 'compute_mixed'], fn)
    d, p = fn['compute_mixed'](w, [(object(), 0, rd)], db,
                              [(object(), 0, rp)], pb, ends=[rp-1])
    assert pre == [('decode', 'attention', rd), ('decode', 'gdn', rd),
                   ('decode', 'mlp', rd), ('prefill', 'attention', rp),
                   ('prefill', 'gdn', rp), ('prefill', 'mlp', rp)]
    assert d[0] == p[0] == 2 and d[3] is db.inj_m and p[3] is pb.inj_m
    dy, dw, py, pw = d[1], d[2], p[1], p[2]
    assert py.first == pw.first == 0
    return dict(prefill_rows=rp, decode_rows=rd, dims=dims, slots=slots, group_tile=tile,
                copy_bytes=rd*dims*2, decode_y_offset=dy.first*dy.row_bytes,
                decode_y_bytes=math.prod(dy.shape)*dy.element_bytes,
                decode_weights_offset=dw.first*dw.row_bytes,
                decode_weights_bytes=math.prod(dw.shape)*dw.element_bytes,
                prefill_y_bytes=math.prod(py.shape)*py.element_bytes,
                prefill_weights_bytes=math.prod(pw.shape)*pw.element_bytes, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.source_root.resolve()
    forward = root/'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py'
    moe_source = root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/moe.py'
    experts_source = root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/experts.py'
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (forward, moe_source, experts_source)}
    native = subprocess.run([str(args.binary.resolve()), '--oracle'], capture_output=True, text=True)
    assert native.returncode == 0, (native.returncode, native.stderr)
    cases = json.loads(native.stdout)
    assert len(cases) == 20
    records = []
    for case in cases:
        reference = original(forward, moe_source, experts_source, case['prefill_rows'], case['decode_rows'])
        assert reference == case, (reference, case)
        records.append(dict(original=reference, native=case))
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest() == sha
               for name, sha in hashes.items())
    result = dict(exit_code=0, binary_exit_code=native.returncode,
                  scope='HOST original mixed-expert row/slice/call policy with inert tensor/backend endpoints; no CPU model forward, CUDA SDK or model execution',
                  source_sha256=hashes, original_bodies_unchanged=True,
                  original_methods=['compute_mixed', '_pre_moe', 'moe_block', 'moe', 'select'],
                  binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                  records=records, complete_algorithm_parity_accepted=False,
                  whole_cohort_policy_selected=False, performance_accepted=False)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'native.stdout').write_text(native.stdout)
        (args.output/'native.stderr').write_text(native.stderr)
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'records'}))


if __name__ == '__main__':
    main()
