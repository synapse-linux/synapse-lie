# SPDX-License-Identifier: MIT
"""Unchanged original Tables/block GPU witnesses, including both scratch/state banks.

Only a transparent back observer copies private intermediate Y; no numerical
substitution, source modification, model forward or throughput measurement.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import sys
from types import SimpleNamespace

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--original-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(exist_ok=False)
sys.path.insert(0, str(a.original_root / 'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.cuda.kernels import gdn
from tensorfold.families.qwen4_exp.cuda import gdn_io, gdn_multi

stream = torch.cuda.Stream()
gen = torch.Generator(device='cpu').manual_seed(614913)
record = {'scope': 'Complete original multi Tables/block GPU operator witnesses; no model, owner publication or performance proof',
          'cases': [], 'fixture_manifest': {}, 'errors': [], 'exit_code': 125,
          'observer': 'Copy original back Y into a separate private witness only; original front/tree/back functions retained'}


def raw(t):
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def rand(shape, dtype, scale=.05, center=0):
    return (torch.randn(shape, generator=gen) * scale + center).to(dtype).cuda()


def witness(name, data):
    (a.output / name).write_bytes(data)
    record['fixture_manifest'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def save():
    (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')


def shapes():
    cases = []
    for nv in (24, 48):
        for parity in (0, 1):
            for lengths, layers in (([1], 1), ([2, 3, 1], 2)):
                for pending in ('none', 'mixed', 'all'):
                    cases.append((nv, parity, lengths, layers, pending))
        for lengths in ([1, 2, 3], [31, 1, 33], [63, 65, 2], [2048]):
            cases.append((nv, 1, lengths, 2, 'all'))
        cases.append((nv, 0, [2], 36, 'all'))
    assert len(cases) == 34
    return cases


try:
    for name, ext in (('gdn', gdn._ext()), ('io', gdn_io._ext())):
        path = Path(ext.__file__); flags = (path.parent / 'build.ninja').read_bytes()
        if b'--fmad=false' not in flags or b'compute_121' not in flags:
            raise RuntimeError('Original build flags differ')
        record.setdefault('compiler', {})[name] = {
            'extension_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'ninja_sha256': hashlib.sha256(flags).hexdigest()}
        witness('original-' + name + '-build.ninja', flags)
    with torch.no_grad(), torch.cuda.stream(stream):
        for nv, parity, lengths, layers, pending_mode in shapes():
            index = len(record['cases']); n = len(lengths); rows = sum(lengths)
            nk = nv // 3; channels = (2 * nk + nv) * 128; pw = channels + nv * 128 + 2 * nv
            capacity = max(rows, 17); eps = struct.unpack('<f', struct.pack('<f', 1e-6 if parity else 1e-5))[0]
            projection = rand((layers, rows, pw), torch.bfloat16)
            conv = rand((n, layers, 3, channels), torch.bfloat16)
            state = rand((n, 2, layers, nv, 128, 128), torch.float32, .02)
            weights = rand((layers, channels, 4), torch.bfloat16)
            alog = rand((layers, nv), torch.float32)
            bias = rand((layers, nv), torch.float32)
            norm = rand((layers, 128), torch.bfloat16, .02, 1)
            cfg = SimpleNamespace(nk=nk, nv=nv)
            w = SimpleNamespace(cfg=cfg, device=torch.device('cuda'),
                                layers=[SimpleNamespace(linear=True) for _ in range(layers)])
            sc = gdn_multi.Scratch(w, capacity); sc.parity = parity
            sc.q.view(torch.uint8).fill_(0xa5)
            sc.k.copy_(rand(sc.k.shape, torch.float32))
            sc.v.copy_(rand(sc.v.shape, torch.bfloat16))
            sc.g.copy_(rand(sc.g.shape, torch.float32, .015, .9))
            sc.beta.copy_(rand(sc.beta.shape, torch.float32, .015, .5))
            pending = []
            for s in range(n):
                held = [] if pending_mode == 'none' or (pending_mode == 'mixed' and s % 2) else (
                    [capacity - 1, 0] if s % 2 == 0 else [3, 1, 3])
                pending.append(held)
            segs = []; selected = []; base = 0
            for s, length in enumerate(lengths):
                cur = [(s + li + parity) % 2 for li in range(layers)]; selected.extend(cur)
                st = SimpleNamespace(conv=conv[s], rec=state[s], cur=cur)
                segs.append((st, base, base + length)); base += length
            t = gdn_multi.Tables(w, sc, segs, pending)
            ints = torch.cat((t.sid.flatten(), t.win.flatten(), t.plan.entries.flatten(),
                              t.plan.starts.flatten(), t.held.flatten(), t.held_counts.flatten()))
            selectors = torch.tensor(lengths + selected, dtype=torch.int32, device='cuda')
            y = torch.empty((layers, rows, nv, 128), dtype=torch.bfloat16, device='cuda')
            out = torch.empty((layers, rows, nv * 128), dtype=torch.bfloat16, device='cuda')
            xs = torch.empty((layers, rows, nv * 4), dtype=torch.float32, device='cuda')
            for tensor in (y, out, xs): tensor.view(torch.uint8).fill_(0xa5)
            fields = [projection, conv, state, weights, alog, bias, norm, sc.q,
                      sc.k, sc.v, sc.g, sc.beta, y, out, xs, ints, selectors]
            stream.synchronize(); initial = [raw(v) for v in fields]
            original_io = gdn_multi.gdn_io
            current_layer = [0]

            def capture_back(yy, pp, nw, epsilon, output, sums):
                original_io.back(yy, pp, nw, epsilon, output, sums)
                y[current_layer[0]].copy_(yy)

            try:
                gdn_multi.gdn_io = SimpleNamespace(front=original_io.front, back=capture_back)
                for li in range(layers):
                    current_layer[0] = li
                    g = SimpleNamespace(conv=weights[li], a_log=alog[li], dt_bias=bias[li], norm=norm[li])
                    gdn_multi.block(g, li, t, projection[li], eps, out[li], xs[li], nk)
            finally:
                gdn_multi.gdn_io = original_io
            stream.synchronize(); final = [raw(v) for v in fields]
            header = [1, rows, n, layers, nk, nv, capacity, parity,
                      struct.unpack('<I', struct.pack('<f', eps))[0], t.held.shape[1]]
            name = f'case-{index:03}'
            # Stream packet writes avoid concatenating multiple complete state banks.
            path = a.output / (name + '.bin')
            with path.open('xb') as handle:
                handle.write(b'LIEGMU1\0' + struct.pack('<10I', *header))
                for before, after in zip(initial, final):
                    assert len(before) == len(after)
                    handle.write(struct.pack('<Q', len(before))); handle.write(before); handle.write(after)
            record['fixture_manifest'][path.name] = {
                'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            numerical = a.output / (name + '-original.bin')
            with numerical.open('xb') as handle:
                for field in final: handle.write(field)
            expected_bytes = sum(map(len, final)); expected_sha = hashlib.sha256(numerical.read_bytes()).hexdigest()
            record['fixture_manifest'][numerical.name] = {'bytes': expected_bytes, 'sha256': expected_sha}
            record['cases'].append({'index': index, 'params': header, 'lengths': lengths,
                'pending': pending, 'pending_mode': pending_mode, 'layers': layers,
                'selected_banks': selected, 'expected_bytes': expected_bytes, 'sha256': expected_sha,
                'field_bytes': [len(v) for v in final], 'all_buffers_included': True})
            save()
            del initial, final, fields, sc, t, w, conv, state, projection, weights, alog, bias, norm, y, out, xs
    witness('suite.txt', b'34\n')
    record.update(case_count=34, original_source_unmodified=True, complete_model_qualified=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    save()
print(json.dumps({k: v for k, v in record.items() if k not in ('cases', 'fixture_manifest')}), flush=True)
raise SystemExit(record['exit_code'])
