# SPDX-License-Identifier: MIT
"""Thin binding to the complete imported engine; no replacement model forward."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import math
import sys
import threading
import time


class PathEngine:
    def __init__(self, root, model, context, slots, depth, confidence, kv):
        root = Path(root).resolve(strict=True)
        vendor = root / 'third_party/tensorfold-path'
        manifest = json.loads((vendor / 'manifest.json').read_text())
        if manifest['source_pin'] != '191188075bca56a7c71074a79375eb4c1cb22e1c':
            raise ValueError('Unexpected TensorFold source identity')
        for name, digest in manifest['files'].items():
            if hashlib.sha256((vendor / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Imported source changed: ' + name)
        self.source = vendor / 'src'
        sys.path.insert(0, str(self.source))
        from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine
        from tensorfold.engine.exact_sampling import Sampling
        self.Sampling = Sampling
        self.slots = slots
        self.failed = False
        started = time.monotonic_ns()
        self.engine = FlashNextEngine(Path(model), depth=depth, confidence=confidence,
                                      max_len=context, context_explicit=True, streams=slots,
                                      prefetch=False, graphs=True, ple_on_ssd=True, kv_dtype=kv)
        modules = {}
        for name, module in list(sys.modules.items()):
            filename = getattr(module, '__file__', None)
            if name == 'tensorfold' or name.startswith('tensorfold.'):
                if filename is None:
                    continue
                path = Path(filename).resolve(strict=True)
                if not path.is_relative_to(self.source):
                    raise RuntimeError('Engine module escaped imported source: ' + name)
                modules[name] = {'path': str(path.relative_to(vendor)),
                                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        self.header = json.dumps({'event': 'loaded', 'schema': 'synapse-lie.tensorfold-path.v1',
                                 'backend': 'complete-upstream-in-process', 'load_ns': time.monotonic_ns() - started,
                                 'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
                                 'patches': [{'path': p['path'], 'sha256': p['sha256']} for p in manifest['patches']],
                                 'context': self.engine.context_window, 'cache_slots': self.engine.max_len,
                                 'slots': slots, 'depth': depth, 'confidence': confidence, 'kv': kv,
                                 'prefill_rows': self.engine.multi.pbuf.rows if self.engine.multi else self.engine.e.prefill_rows,
                                 'graphs': bool(self.engine.e and self.engine.e.graphs),
                                 'capacity_plan': self.engine.capacity_plan, 'modules': modules}, separators=(',', ':'))

    def run(self, prompt, count, concurrency, temperature, top_k, top_p, seed, draft):
        if self.failed:
            raise RuntimeError('Imported engine failed; inference retry is prohibited')
        if not 1 <= concurrency <= self.slots or not prompt or count < 1:
            raise ValueError('Invalid complete-path request geometry')
        if not math.isfinite(temperature) or not math.isfinite(top_p) or not 0 <= top_p <= 1 or top_k < 0:
            raise ValueError('Invalid sampling configuration')
        sampling = None if temperature <= 0 else self.Sampling(seed, temperature, top_k, top_p)
        barrier = threading.Barrier(concurrency) if concurrency > 1 else None
        def request(index):
            tokens, notices = [], []
            if barrier:
                barrier.wait()
            start = time.monotonic_ns()
            def emitted(new):
                now = time.monotonic_ns() - start
                tokens.extend(new)
                notices.extend([now] * len(new))
                return False
            stats = self.engine.generate(list(prompt), count, sampling, emitted, draft=bool(draft))
            elapsed = time.monotonic_ns() - start
            if not tokens or len(tokens) > count:
                raise RuntimeError('Invalid completed token sequence')
            inter = notices[-1] - notices[0]
            return {'request': index, 'prompt_tokens': len(prompt), 'outputs': len(tokens),
                    'ids': tokens, 'token_ns': notices, 'wall_ns': elapsed,
                    'prefill_to_sample_ns': notices[0], 'prefill_to_sample_tps': len(prompt) * 1e9 / notices[0],
                    'inter_output_ns': inter, 'inter_output_tps': (len(tokens) - 1) * 1e9 / inter if inter else None,
                    'upstream_stats': stats}
        start = time.monotonic_ns()
        try:
            if concurrency == 1:
                rows = [request(0)]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    rows = list(pool.map(request, range(concurrency)))
            return json.dumps({'event': 'trial', 'concurrency': concurrency, 'draft': bool(draft),
                               'temperature': temperature, 'top_k': top_k, 'top_p': top_p, 'seed': seed,
                               'wall_ns': time.monotonic_ns() - start, 'requests': rows}, separators=(',', ':'))
        except BaseException:
            self.failed = True
            raise

    def close(self):
        # Upstream Scheduler is a process-lifetime daemon. Its pinned engine and
        # pools must remain alive until this experimental process terminates.
        # Reopening/interpreter finalization is deliberately unsupported here.
        self.failed = True

