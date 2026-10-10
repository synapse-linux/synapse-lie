# SPDX-License-Identifier: MIT
"""Thin binding to the complete imported engine; no replacement model forward."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import math
import os
import sys
import threading
import time


def prefill_geometry(engine, version):
    """Report chunk geometry without confusing converged scratch padding."""
    workspace = engine.multi.pbuf.rows if engine.multi else engine.e.pbuf.rows
    if version == 'v0.6.1':
        rows = engine.prefill_rows
    elif version == 'v0.3.6.3':
        rows = workspace if engine.multi else engine.e.prefill_rows
    else:
        raise ValueError('Unknown prefill geometry version')
    return rows, workspace


class PathEngine:
    def __init__(self, root, model, context, slots, depth, confidence, kv,
                 version='v0.6.1', vision=True, source_root=None):
        root = Path(root).resolve(strict=True)
        sources = {'v0.6.1': ('tensorfold-v061-path', '17c73e189f5e6a5304cda7ea37f086f9c49b4788'),
                   'v0.3.6.3': ('tensorfold-path', '191188075bca56a7c71074a79375eb4c1cb22e1c')}
        if version not in sources or vision not in (False, True):
            raise ValueError('Invalid complete-path source/profile selection')
        source_root = Path(source_root or root).resolve(strict=True)
        directory, pin = sources[version]
        vendor = (source_root / 'third_party' / directory).resolve(strict=True)
        manifest = json.loads((vendor / 'manifest.json').read_text())
        if manifest['source_pin'] != pin:
            raise ValueError('Unexpected TensorFold source identity')
        profile = None
        if version == 'v0.6.1':
            profile = json.loads((root/'adapters/tensorfold/profile-v061.json').read_text())
            if profile['source_pin'] != pin or profile['recipe_pin'] != manifest['recipe_pin'] or profile['official_patch_sha256'] != manifest['patches'][0]['sha256']:
                raise ValueError('Complete-path profile does not match imported engine/recipe')
            for key,value in profile['environment'].items():
                os.environ.setdefault(key,value)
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
        self.reactive = None
        self.version = version
        started = time.monotonic_ns()
        self.engine = FlashNextEngine(Path(model), depth=depth, confidence=confidence,
                                      max_len=context, context_explicit=True, streams=slots,
                                      prefetch=version == 'v0.6.1', graphs=True, ple_on_ssd=True, kv_dtype=kv,
                                      vision=bool(vision))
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
        prefill_rows, workspace_rows = prefill_geometry(self.engine, version)
        self.header = json.dumps({'event': 'loaded', 'schema': 'synapse-lie.tensorfold-path.v1',
                                 'backend': 'complete-upstream-in-process', 'load_ns': time.monotonic_ns() - started,
                                 'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
                                 'source_version': version, 'source_root': str(source_root),
                                 'vision': bool(vision), 'c_boundary_abi': 2,
                                 'profile_id': profile['id'] if profile else 'historical-v0363-explicit-control',
                                 'profile_environment': {key:os.environ.get(key) for key in profile['environment']} if profile else {},
                                 'patches': [{'path': p['path'], 'sha256': p['sha256']} for p in manifest['patches']],
                                 'context': self.engine.context_window, 'cache_slots': self.engine.max_len,
                                 'slots': slots, 'depth': depth, 'confidence': confidence, 'kv': kv,
                                 'prefill_rows': prefill_rows,
                                 'prefill_workspace_rows': workspace_rows,
                                 'graphs': bool(self.engine.e and self.engine.e.graphs),
                                 'capacity_plan': self.engine.capacity_plan, 'modules': modules}, separators=(',', ':'))

    def enable_reactive(self, library, credit=8, hold_ms=0):
        if self.reactive is not None or self.version != 'v0.6.1':
            raise ValueError('Reactive numerical core requires a fresh v0.6.1 binding')
        from lie_tensorfold_reactive import Reactive
        self.reactive=Reactive(self.engine,library,credit,hold_ms)
        header=json.loads(self.header)
        header['reactive_core']={'library':self.reactive.binding.identity,'initial_credit':credit,
                                 'hold_ms':hold_ms,'quantum':self.engine.depth+2,
                                 'selection':'whole-upstream-batch','data_owner':'shared-c17-flow',
                                 'numerical_owner':'complete-upstream'}
        self.header=json.dumps(header,separators=(',',':'))

    def run(self, prompt, count, concurrency, temperature, top_k, top_p, seed, draft,
            stagger_after_first_output=False):
        if self.failed:
            raise RuntimeError('Imported engine failed; inference retry is prohibited')
        if not 1 <= concurrency <= self.slots or not prompt or count < 1:
            raise ValueError('Invalid complete-path request geometry')
        if not math.isfinite(temperature) or not math.isfinite(top_p) or not 0 <= top_p <= 1 or top_k < 0:
            raise ValueError('Invalid sampling configuration')
        if stagger_after_first_output and (concurrency < 2 or count < 2 or self.reactive is not None):
            raise ValueError('Staggered arrivals require two ordinary requests with at least two outputs')
        sampling = None if temperature <= 0 else self.Sampling(seed, temperature, top_k, top_p)
        if self.reactive is not None:
            try:
                rows,wall=self.reactive.run(prompt,count,concurrency,sampling,draft)
                return json.dumps({'event':'trial','concurrency':concurrency,'draft':bool(draft),
                                   'temperature':temperature,'top_k':top_k,'top_p':top_p,'seed':seed,
                                   'wall_ns':wall,'requests':rows},separators=(',',':'))
            except BaseException:
                self.failed=True
                raise
        barrier = threading.Barrier(concurrency) if concurrency > 1 and not stagger_after_first_output else None
        arrival = threading.Event() if stagger_after_first_output else None
        def request(index):
            tokens, notices = [], []
            if barrier:
                barrier.wait()
            if arrival is not None and index:
                arrival.wait()
            start = time.monotonic_ns()
            def emitted(new):
                now = time.monotonic_ns() - start
                tokens.extend(new)
                notices.extend([now] * len(new))
                if arrival is not None and index == 0 and tokens:
                    arrival.set()
                return False
            try:
                stats = self.engine.generate(list(prompt), count, sampling, emitted, draft=bool(draft))
            finally:
                if arrival is not None and index == 0:
                    arrival.set()  # A failed first request cannot leave other workers blocked.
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
                               'arrival_schedule': 'after-first-output' if arrival is not None else 'all-at-start',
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
