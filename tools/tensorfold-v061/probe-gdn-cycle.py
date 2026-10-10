# SPDX-License-Identifier: MIT
"""Actual C17 cycle/event/commit GPU comparison with original Tables/block/keep.

Private numerical/ownership qualification only. No selected-model, full context,
performance, graph-owner, hardware-fault or CPU model-forward acceptance.
"""
import argparse
import ctypes as c
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

import torch


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


abi = module('cycle_gpu_abi', Path(__file__).with_name('gdn-cycle-ctypes.py'))
VALIDATOR = None


def span(tensor):
    return abi.Span(tensor.data_ptr(), tensor.numel() * tensor.element_size())


def host(value):
    return abi.Span(c.addressof(value), c.sizeof(value))


def raw(tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def original_sources(root):
    source = root / 'third_party/tensorfold-v061-path'
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['source_pin'] != '17c73e189f5e6a5304cda7ea37f086f9c49b4788':
        raise RuntimeError('Frozen original pin differs')
    names = ['src/tensorfold/families/qwen4_exp/cuda/gdn_multi.py',
             'src/tensorfold/families/qwen4_exp/cuda/gdn_io.py',
             'src/tensorfold/cuda/kernels/gdn.py', 'src/tensorfold/cuda/build.py',
             'src/tensorfold/families/qwen4_exp/cuda/forward.py']
    fields = {}
    for name in names:
        value = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if manifest['files'][name] != value:
            raise RuntimeError('Frozen complete original source differs: ' + name)
        fields[name] = value
    return fields


def geometry(nv, layers, streams, capacity):
    if streams == 3:
        lengths = [[1, 2, 3], [2, 3, 1], [31, 1, 33], [63, 65, 2], [3, 2, 1],
                   [31, 1, 33], [2, 3, 1], [1, 2, 3], [33, 31, 1]]
    elif capacity == 2048:
        lengths = [[x] for x in (1, 33, 65, 2048, 33, 65, 1, 2048, 3)]
    elif layers == 36:
        lengths = [[x] for x in range(1, 10)]
    else:
        lengths = [[x] for x in (1, 2, 3, 31, 33, 63, 65, 2, 3)]
    return lengths


class Case:
    def __init__(self, args, report, index, nv, layers, streams, capacity, shared, original_io, multi, shift):
        self.args, self.report, self.index = args, report, index
        self.nv, self.nk, self.layers, self.streams, self.capacity = nv, nv // 3, layers, streams, capacity
        self.shared, self.original_io, self.multi, self.shift = shared, original_io, multi, shift
        self.lib, self.error = abi.bind(args.native_library.resolve()), abi.Error()
        self.host_callback_type = c.CFUNCTYPE(None, c.c_void_p)
        self.launch_host = self.lib.cudaLaunchHostFunc
        self.launch_host.argtypes = (c.c_void_p, self.host_callback_type, c.c_void_p)
        self.launch_host.restype = c.c_int
        self.gates = []
        self.options = abi.Options(streams, capacity, layers, 1024 * 1024)
        self.layout, self.core, self.cycle = abi.Layout(), c.c_void_p(), c.c_void_p()
        self.call('lie_cuda_gdn_cycle_layout_plan', c.byref(self.options), self.nk, nv, c.byref(self.layout))
        self.stream = torch.cuda.Stream()
        self.generator = torch.Generator(device='cuda').manual_seed(614913 + index)
        self.arena = torch.empty((self.layout.sizes.device_bytes,), dtype=torch.uint8, device='cuda')
        self.arena.fill_(0x7e)
        self.call('lie_pending_rows_create', c.byref(self.options), c.byref(self.core))
        self.call('lie_cuda_gdn_cycle_create', self.core, self.nk, nv, span(self.arena), self.stream.cuda_stream,
                  self.layout.sizes.metadata_bytes, self.layout.sizes.pinned_bytes, c.byref(self.cycle))
        for i in range(streams):
            self.call('lie_pending_rows_add', self.core, 101 + i)
        self.channels = (2 * self.nk + nv) * 128
        self.pw = self.channels + nv * 128 + 2 * nv
        self.w = NS(cfg=NS(nk=self.nk, nv=nv), device=torch.device('cuda'), layers=[NS(linear=True) for _ in range(layers)])
        self.sc = multi.Scratch(self.w, capacity)
        self.native = {}
        shapes = {'q': ((capacity, self.nk, 128), torch.float32),
                  'k': ((2, layers, capacity, self.nk, 128), torch.float32),
                  'v': ((2, layers, capacity, nv, 128), torch.bfloat16),
                  'g': ((2, layers, capacity, nv), torch.float32),
                  'beta': ((2, layers, capacity, nv), torch.float32),
                  'projection': ((layers, capacity, self.pw), torch.bfloat16),
                  'y': ((capacity, nv, 128), torch.bfloat16),
                  'out': ((capacity, nv * 128), torch.bfloat16),
                  'xs': ((capacity, nv * 4), torch.float32)}
        for name, (shape, dtype) in shapes.items():
            count = 1
            for dim in shape:
                count *= dim
            size = count * torch.empty((), dtype=dtype).element_size()
            self.native[name] = self.arena.narrow(0, getattr(self.layout, name), size).view(dtype).view(shape)
            self.native[name].view(torch.uint8).fill_(0xa5)
            if hasattr(self.sc, name):
                getattr(self.sc, name).view(torch.uint8).fill_(0xa5)
        self.conv = self.rand((streams, layers, 3, self.channels), torch.bfloat16)
        self.rec = self.rand((streams, 2, layers, nv, 128, 128), torch.float32, .02)
        self.native_conv, self.native_rec = self.conv.clone(), self.rec.clone()
        self.conv_w = self.rand((layers, self.channels, 4), torch.bfloat16)
        self.alog, self.bias = self.rand((layers, nv), torch.float32), self.rand((layers, nv), torch.float32)
        self.norm = self.rand((layers, 128), torch.bfloat16, .02, 1)
        self.projection = torch.empty((layers, capacity, self.pw), dtype=torch.bfloat16, device='cuda')
        self.projection.view(torch.uint8).fill_(0xa5)
        self.output, self.original_output = {}, {}
        for name, dtype, tail in (('y', torch.bfloat16, (nv, 128)), ('out', torch.bfloat16, (nv * 128,)),
                                  ('xs', torch.float32, (nv * 4,))):
            self.output[name] = torch.empty((layers, capacity, *tail), dtype=dtype, device='cuda')
            self.original_output[name] = torch.empty_like(self.output[name])
        self.guard = torch.ones((1,), dtype=torch.int32, device='cuda')
        self.status_word = torch.zeros((1,), dtype=torch.int32, device='cuda')
        self.cstates, self.rstates = [], []
        selected = []
        originals = []
        for i in range(streams):
            cur = [(i + li) % 2 for li in range(layers)]
            originals.append(NS(conv=self.conv[i], rec=self.rec[i], cur=cur))
            self.cstates.append((abi.Span * layers)(*(span(self.native_conv[i, li]) for li in range(layers))))
            self.rstates.append((abi.Span * layers)(*(span(self.native_rec[i, cur[li], li]) for li in range(layers))))
            selected.append(abi.State(101 + i, host(self.cstates[-1]), host(self.rstates[-1])))
        self.states, self.original_states = (abi.State * streams)(*selected), originals
        self.pending = {101 + i: [] for i in range(streams)}
        self.rounds = []
        self.accepted = 0
        self.poll_not_ready = 0
        self.completed_events = 0
        self.fields = 0
        self.exact_bytes = 0
        torch.cuda.synchronize()

    def rand(self, shape, dtype, scale=.05, center=0):
        # Private GPU fixture initialization only; all reference numerics use
        # the complete unchanged original functions/kernels.
        return (torch.randn(shape, generator=self.generator, device='cuda') * scale + center).to(dtype)

    def call(self, name, *args, expected=0):
        self.error.message = b''
        code = getattr(self.lib, name)(*args, c.byref(self.error))
        if code != expected:
            raise RuntimeError(name + ' returned ' + str(code) + ': ' + self.error.message.decode(errors='replace'))
        return code

    def refused(self, name, *args):
        code = getattr(self.lib, name)(*args, c.byref(self.error))
        if not code:
            raise RuntimeError('Unexpected admission: ' + name)

    def snapshot(self):
        value = abi.Status()
        self.call('lie_pending_rows_snapshot', self.core, c.byref(value))
        return {name: getattr(value, name) for name, _ in value._fields_}

    def gate(self):
        if self.args.event_observer=='api-synchronized':
            # The separately frozen micro-probe proves initcheck's pinned D2H
            # synchronization. Keep every numerical check; omit only the
            # asynchronous host callback which would block its own releaser.
            release,expired=threading.Event(),threading.Event();release.set()
            return release,expired
        # Diagnostic only: a CUDA runtime host callback holds this borrowed
        # stream until the creator has observed the actual event NotReady.
        # No numerical source, production worker, stream or event is replaced.
        release, expired = threading.Event(), threading.Event()
        def wait(_):
            if not release.wait(60):
                expired.set()
        callback = self.host_callback_type(wait)
        self.gates.append((release, expired, callback))
        code = self.launch_host(self.stream.cuda_stream, callback, None)
        if code:
            release.set()
            raise RuntimeError('Private CUDA host gate admission failed: ' + str(code))
        return release, expired

    def pending_gate(self, name, ticket, gate):
        if self.args.event_observer=='api-synchronized':
            return  # Actual event is still queried by poll/rejected-commit loop.
        release, expired = gate
        try:
            done = c.c_uint32(0xffffffff)
            self.call(name, self.cycle, ticket, c.byref(done))
            if done.value or expired.is_set():
                raise RuntimeError('Actual CUDA frontier completed before private gate release')
            self.poll_not_ready += 1
        finally:
            release.set()

    def poll(self, name, ticket, gate):
        self.pending_gate(name, ticket, gate)
        start = time.monotonic()
        polls = 1
        while True:
            done = c.c_uint32(0xffffffff)
            self.call(name, self.cycle, ticket, c.byref(done))
            if done.value:
                self.completed_events += 1
                return polls
            polls += 1
            self.poll_not_ready += 1
            if time.monotonic() - start > 60:
                raise RuntimeError('Actual CUDA event did not retire within the private probe deadline')
            time.sleep(.001)

    def compare(self, label, native, original):
        a, b = raw(native), raw(original)
        if a != b:
            (self.args.output / (label + '-native.bin')).write_bytes(a)
            (self.args.output / (label + '-original.bin')).write_bytes(b)
            raise RuntimeError('Complete original/native cycle field differs: ' + label)
        item = {'bytes': len(a), 'sha256': hashlib.sha256(a).hexdigest()}
        if self.args.frozen_witness:
            old = self.frozen_fields.get(label)
            if old != item:
                raise RuntimeError('Frozen equal-input witness differs across controls: ' + label)
        else:
            name = label + '-equal.bin.gz'
            with gzip.GzipFile(filename=str(self.args.output / name), mode='wb', compresslevel=1, mtime=0) as handle:
                handle.write(a)
            item['archive'] = name
            item['archive_sha256'] = hashlib.sha256((self.args.output / name).read_bytes()).hexdigest()
        self.report.setdefault('fields', {})[label] = item
        self.fields += 1
        self.exact_bytes += len(a)
        return item

    def retain_input(self, label, tensor):
        data = raw(tensor)
        item = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        if self.args.frozen_witness:
            old = self.frozen_inputs.get(label)
            if old != item:
                raise RuntimeError('Frozen complete input differs across controls: ' + label)
        else:
            name = label + '-input.bin.gz'
            with gzip.GzipFile(filename=str(self.args.output / name), mode='wb', compresslevel=1, mtime=0) as handle:
                handle.write(data)
            item.update(archive=name, archive_sha256=hashlib.sha256((self.args.output / name).read_bytes()).hexdigest())
        self.report.setdefault('inputs', {})[label] = item

    def validation(self, pairs):
        if VALIDATOR is not None:
            self.status_word.zero_()
            for native, original in pairs:
                left, right = native.contiguous(), original.contiguous()
                size = left.numel() * left.element_size()
                if size != right.numel() * right.element_size() or not size:
                    raise RuntimeError('Complete diagnostic byte size differs')
                code = VALIDATOR(left.data_ptr(), right.data_ptr(), size,
                                 self.status_word.data_ptr(), self.stream.cuda_stream)
                if code:
                    raise RuntimeError('Diagnostic whole-byte GPU validation failed: ' + str(code))
            return
        mismatch = torch.zeros((), dtype=torch.bool, device='cuda')
        for native, original in pairs:
            mismatch.logical_or_(native.contiguous().view(torch.uint8).ne(original.contiguous().view(torch.uint8)).any())
        self.status_word.copy_(mismatch.to(torch.int32).view(1))

    def run(self):
        actions = ('full', 'mixed', 'suppressed', 'discard', 'zero', 'tail', 'one', 'full', 'commit-failed')
        original_back = self.original_io.back
        source_module = self.multi.gdn_io
        current_layer = [0]
        rows_now = [0]
        def capture_back(y, p, w, epsilon, output, xs):
            original_back(y, p, w, epsilon, output, xs)
            self.original_output['y'][current_layer[0], :rows_now[0]].copy_(y)
        self.multi.gdn_io = NS(front=self.original_io.front, back=capture_back)
        if self.args.frozen_witness:
            old = json.loads((self.args.frozen_witness / 'result.json').read_text())
            self.frozen_fields = {name: {k: item[k] for k in ('bytes', 'sha256')} for name, item in old['fields'].items()}
            self.frozen_inputs = {name: {k: item[k] for k in ('bytes', 'sha256')} for name, item in old['inputs'].items()}
        prefix = f'case-{self.index:02}-initial'
        for name, native, original in [('conv', self.native_conv, self.conv), ('recurrent', self.native_rec, self.rec),
                *((name, self.native[name], getattr(self.sc, name)) for name in ('q', 'k', 'v', 'g', 'beta'))]:
            self.compare(prefix + '-' + name, native, original)
        weights_before = {name: hashlib.sha256(raw(getattr(self, name))).hexdigest()
                          for name in ('conv_w', 'alog', 'bias', 'norm')}
        for name in weights_before:
            self.retain_input(prefix + '-' + name, getattr(self, name))
        failed = False
        try:
            for ri, (action, lengths) in enumerate(zip(actions, geometry(self.nv, self.layers, self.streams, self.capacity))):
                query_before=self.poll_not_ready
                ordered = list(range(self.streams))
                if ri % 2:
                    ordered = ordered[1:] + ordered[:1]
                ids = [101 + i for i in ordered]
                inputs = (abi.Input * self.streams)(*(abi.Input(i, n) for i, n in zip(ids, lengths)))
                ticket = abi.Ticket()
                self.call('lie_pending_rows_begin', self.core, inputs, self.streams, c.byref(ticket))
                self.call('lie_cuda_gdn_cycle_begin', self.cycle, ticket, host(self.states))
                before = self.snapshot()
                rows = sum(lengths)
                rows_now[0] = rows
                segs, at = [], 0
                for i, length in zip(ordered, lengths):
                    segs.append((self.original_states[i], at, at + length))
                    at += length
                with torch.no_grad(), torch.cuda.stream(self.stream):
                    table = self.multi.Tables(self.w, self.sc, segs, [self.pending[i] for i in ids])
                    original_ints = torch.cat((table.sid.flatten(), table.win.flatten(), table.plan.entries.flatten(),
                                               table.plan.starts.flatten(), table.held.flatten(), table.held_counts.flatten()))
                    native_ints = self.arena.narrow(0, self.layout.integers, original_ints.numel() * 4).view(torch.int32)
                    for value in (*self.output.values(), *self.original_output.values()):
                        value.view(torch.uint8).fill_(0xa5)
                    if action != 'suppressed':
                        self.projection.copy_(self.rand(self.projection.shape, torch.bfloat16))
                        self.native['projection'].copy_(self.projection)
                    for li in range(self.layers):
                        weights = abi.Weights(span(self.conv_w[li]), span(self.alog[li]), span(self.bias[li]), span(self.norm[li]), 1e-6)
                        args = abi.Round()
                        self.call('lie_cuda_gdn_cycle_layer', self.cycle, ticket, li, c.byref(weights), c.byref(args))
                        if action != 'suppressed':
                            current_layer[0] = li
                            g = NS(conv=self.conv_w[li], a_log=self.alog[li], dt_bias=self.bias[li], norm=self.norm[li])
                            self.multi.block(g, li, table, self.projection[li, :rows], float(weights.epsilon),
                                             self.original_output['out'][li, :rows], self.original_output['xs'][li, :rows], self.nk)
                        self.call('lie_cuda_gdn_cycle_enqueue', self.cycle, ticket, li, c.byref(args),
                                  span(self.guard) if action == 'suppressed' else abi.Span())
                        if action != 'suppressed':
                            for name in self.output:
                                self.output[name][li, :rows].copy_(self.native[name][:rows])
                    if action != 'suppressed':
                        self.validation([(self.native_conv, self.conv), (self.native_rec, self.rec),
                            *((self.native[name], getattr(self.sc, name)) for name in ('q', 'k', 'v', 'g', 'beta')),
                            *((self.output[name], self.original_output[name]) for name in self.output)])
                    gate = self.gate()
                    self.call('lie_cuda_gdn_cycle_seal', self.cycle, ticket,
                              span(self.guard if action == 'suppressed' else self.status_word),
                              1 if action == 'suppressed' else 0)
                dummy_counts = (c.c_int32 * self.streams)(*lengths)
                commit = abi.Commit()
                self.refused('lie_cuda_gdn_cycle_accept_begin', self.cycle, ticket, dummy_counts, self.streams, c.byref(commit))
                self.refused('lie_cuda_gdn_cycle_close', c.byref(self.cycle))
                polls = self.poll('lie_cuda_gdn_cycle_poll', ticket, gate)
                numerical_not_ready=self.poll_not_ready-query_before
                commit_query_before=self.poll_not_ready
                ready = self.snapshot()
                if ready['current_parity'] != self.sc.parity or ready['accepted_rounds'] != self.accepted:
                    raise RuntimeError('Numerical event published acceptance early')
                label = f'case-{self.index:02}-round-{ri:02}'
                fields = {}
                for name, native, original in [('conv-before-commit', self.native_conv, self.conv), ('recurrent-both-banks', self.native_rec, self.rec),
                    *((name, self.native[name], getattr(self.sc, name)) for name in ('q', 'k', 'v', 'g', 'beta')),
                    ('projection', self.native['projection'], self.projection),
                    *((name, self.output[name], self.original_output[name]) for name in self.output),
                    ('integer-tables', native_ints, original_ints)]:
                    fields[name] = self.compare(label + '-' + name, native, original)
                if action in ('suppressed', 'discard'):
                    if action == 'discard':
                        self.call('lie_pending_rows_cancel', self.core, ticket)
                        self.pending = {i: [] for i in self.pending}
                    self.call('lie_cuda_gdn_cycle_discard', self.cycle, ticket)
                    after = self.snapshot()
                    commit_polls = 0
                else:
                    kept = [length if action in ('full', 'commit-failed') else min(1, length) if action == 'one' else
                            max(0, length - 1) if action == 'tail' else 0 if action == 'zero' else min(i % 3, length)
                            for i, length in enumerate(lengths)]
                    caller_counts = (c.c_int32 * self.streams)(*kept)
                    self.call('lie_cuda_gdn_cycle_accept_begin', self.cycle, ticket, caller_counts, self.streams, c.byref(commit))
                    admitted = self.snapshot()
                    if admitted['phase'] != 5 or admitted['current_parity'] != before['current_parity']:
                        raise RuntimeError('Commit admission published scratch parity')
                    for i in range(self.streams):
                        caller_counts[i] = 0
                    self.refused('lie_pending_rows_cancel', self.core, ticket)
                    self.refused('lie_cuda_gdn_cycle_discard', self.cycle, ticket)
                    self.refused('lie_cuda_gdn_cycle_close', c.byref(self.cycle))
                    with torch.no_grad(), torch.cuda.stream(self.stream):
                        for si, (st, first, last) in enumerate(segs):
                            self.shift(st.conv, self.projection[:, first:last], kept[si], self.channels)
                        self.call('lie_cuda_gdn_cycle_accept_convolution', self.cycle, ticket)
                        self.refused('lie_cuda_gdn_cycle_accept_convolution', self.cycle, ticket)
                        self.validation([(self.native_conv, self.conv)])
                        if action == 'commit-failed':
                            # Deliberate device validation rejection after the
                            # real in-place commit; not a hardware CUDA fault.
                            self.status_word.bitwise_or_(1)
                        commit_gate = self.gate()
                        self.call('lie_cuda_gdn_cycle_accept_seal', self.cycle, ticket, span(self.status_word))
                    if action == 'commit-failed':
                        self.pending_gate('lie_cuda_gdn_cycle_accept_poll', ticket, commit_gate)
                        start = time.monotonic()
                        commit_polls = 1
                        while True:
                            done = c.c_uint32(0xffffffff)
                            code = self.lib.lie_cuda_gdn_cycle_accept_poll(self.cycle, ticket, c.byref(done), c.byref(self.error))
                            if code:
                                if code != 5 or done.value != 1:
                                    raise RuntimeError('Actual validation rejection scope differs')
                                self.completed_events += 1
                                break
                            if done.value:
                                raise RuntimeError('Rejected commit was accepted')
                            commit_polls += 1
                            self.poll_not_ready += 1
                            if time.monotonic() - start > 60:
                                raise RuntimeError('Rejected commit event did not retire')
                            time.sleep(.001)
                        after = self.snapshot()
                        if after['phase'] != 4 or after['current_parity'] != before['current_parity'] or after['accepted_rounds'] != self.accepted:
                            raise RuntimeError('Rejected commit published or rolled back metadata')
                        self.refused('lie_cuda_gdn_cycle_accept_convolution', self.cycle, ticket)
                    else:
                        commit_polls = self.poll('lie_cuda_gdn_cycle_accept_poll', ticket, commit_gate)
                        prefixes = self.multi.keep(table, kept)
                        for i, values in zip(ids, prefixes):
                            self.pending[i] = values
                        self.accepted += 1
                        after = self.snapshot()
                        if after['phase'] or after['current_parity'] != self.sc.parity or after['accepted_rounds'] != self.accepted:
                            raise RuntimeError('Completed frozen acceptance differs from original keep')
                    fields['conv-after-commit'] = self.compare(label + '-conv-after-commit', self.native_conv, self.conv)
                    fields['integer-tables-after-commit'] = self.compare(label + '-integer-tables-after-commit', native_ints, original_ints)
                for name, expected in weights_before.items():
                    if hashlib.sha256(raw(getattr(self, name))).hexdigest() != expected:
                        raise RuntimeError('Cycle changed immutable weight input: ' + name)
                self.rounds.append({'round': ri, 'action': action, 'ids': ids, 'lengths': lengths,
                                    'actual_not_ready_polls': numerical_not_ready, 'actual_commit_not_ready_polls': self.poll_not_ready-commit_query_before,
                                    'numerical_poll_count':polls,'commit_poll_count':commit_polls,
                                    'before': before, 'after': after, 'fields': fields})
                print(json.dumps({'case': self.index, 'round': ri, 'action': action, 'fields_exact': len(fields)}), flush=True)
        except BaseException as error:
            failed = True
            self.report['errors'].append({'phase': 'actual-cycle-case', 'case': self.index,
                                          'type': type(error).__name__, 'message': str(error)})
            raise
        finally:
            self.multi.gdn_io = source_module
            for release, _, _ in self.gates:
                release.set()
            try:
                self.stream.synchronize()
                if any(expired.is_set() for _, expired, _ in self.gates):
                    raise RuntimeError('Private CUDA host gate exceeded its deadline')
                if self.cycle:
                    self.call('lie_cuda_gdn_cycle_close', c.byref(self.cycle))
                if self.core:
                    self.call('lie_pending_rows_close', c.byref(self.core))
            except BaseException as error:
                self.report['errors'].append({'phase': 'actual-cycle-cleanup', 'case': self.index,
                                              'type': type(error).__name__, 'message': str(error)})
                if not failed:
                    raise
        if self.completed_events!=16 or len(self.rounds) != 9 or (self.args.event_observer=='asynchronous' and not self.poll_not_ready):
            raise RuntimeError('Complete sequence/nonblocking event coverage missing')
        return {'case': self.index, 'nv': self.nv, 'layers': self.layers, 'streams': self.streams,
                'capacity_rows': self.capacity, 'rounds': self.rounds, 'fields_exact': self.fields,
                'exact_bytes': self.exact_bytes, 'actual_not_ready_polls': self.poll_not_ready,
                'completed_event_frontiers': self.completed_events,
                'device_bytes': self.layout.sizes.device_bytes, 'pinned_bytes': self.layout.sizes.pinned_bytes}


def main():
    global VALIDATOR
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('original-root', 'native-library', 'window-probe', 'abi-witness', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--frozen-witness', type=Path)
    p.add_argument('--case', type=int, choices=range(8), help='Run one complete geometry in a fresh diagnostic process')
    p.add_argument('--validation-library', type=Path, help='Use fixed-storage diagnostic whole-byte GPU validation')
    p.add_argument('--event-observer',choices=('asynchronous','api-synchronized'),default='asynchronous')
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    report = {'scope': __doc__, 'started_ns': time.time_ns(), 'exit_code': 125, 'errors': [], 'cases': [], 'fields': {},
              'event_observer': args.event_observer, 'private_host_gate': args.event_observer=='asynchronous',
              'numerical_coverage_reduced': False, 'production_callbacks_changed': False,
              'production_model_selection': False, 'complete_conversion_accepted': False, 'performance_accepted': False}
    report['case_selection'] = args.case
    try:
        if args.validation_library is not None:
            library = c.CDLL(str(args.validation_library.resolve()))
            VALIDATOR = library.lie_probe_compare_bytes
            VALIDATOR.argtypes = [c.c_void_p, c.c_void_p, c.c_uint64, c.c_void_p, c.c_void_p]
            VALIDATOR.restype = c.c_int
            report['diagnostic_validation'] = 'fixed-storage-complete-bytes'
            report['diagnostic_validation_sha256'] = hashlib.sha256(args.validation_library.read_bytes()).hexdigest()
        if abi.schema() != json.loads(args.abi_witness.read_text()):
            raise RuntimeError('Actual compiled C17 ABI differs from private ctypes representation')
        report['original_sources_sha256'] = original_sources(args.original_root)
        sys.path.insert(0, str(args.original_root / 'third_party/tensorfold-v061-path/src'))
        from tensorfold.cuda.kernels import gdn
        from tensorfold.families.qwen4_exp.cuda import gdn_io, gdn_multi
        windows = module('original_cycle_windows', args.window_probe)
        shift = windows.original(args.original_root)
        for name, extension in (('tree', gdn._ext()), ('io', gdn_io._ext())):
            path = Path(extension.__file__)
            flags = (path.parent / 'build.ninja').read_bytes()
            if b'--fmad=false' not in flags or b'compute_121' not in flags:
                raise RuntimeError('Original numerical build flags differ')
            report.setdefault('original_compiler', {})[name] = {'extension_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                                              'flags_sha256': hashlib.sha256(flags).hexdigest()}
        geometries = [(nv, layers, streams, capacity) for nv in (24, 48)
                      for layers, streams, capacity in ((1, 1, 65), (2, 3, 132), (36, 1, 9), (2, 1, 2048))]
        for index, (nv, layers, streams, capacity) in enumerate(geometries):
            if args.case is not None and args.case != index:
                continue
            case = Case(args, report, index, nv, layers, streams, capacity, gdn, gdn_io, gdn_multi, shift)
            report['cases'].append(case.run())
            (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
            del case
        torch.cuda.synchronize()
        if report['original_sources_sha256'] != original_sources(args.original_root):
            raise RuntimeError('Original source changed during comparison')
        report['exit_code'] = 0
    except BaseException as error:
        report['errors'].append({'type': type(error).__name__, 'message': str(error)})
    report.update(case_count=len(report['cases']), rounds=sum(len(v['rounds']) for v in report['cases']),
                  fields_exact=sum(v['fields_exact'] for v in report['cases']),
                  exact_bytes=sum(v['exact_bytes'] for v in report['cases']), ended_ns=time.time_ns())
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('cases', 'fields')}), flush=True)
    raise SystemExit(report['exit_code'])


if __name__ == '__main__':
    main()
