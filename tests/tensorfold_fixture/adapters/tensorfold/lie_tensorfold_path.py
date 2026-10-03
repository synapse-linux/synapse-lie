# SPDX-License-Identifier: MIT
"""CPU-only ownership fixture: no TensorFold import, device or model forwarding."""
import json


class PathEngine:
    def __init__(self, root, model, context, slots, depth, confidence, kv,
                 version='v0.6.1', vision=True, source_root=None):
        assert context == 64 and slots == 2 and depth in (0, 6) and confidence == .6 and kv == 'int8'
        assert version in ('v0.6.1', 'v0.3.6.3') and vision in (False, True) and source_root == root
        self.header = json.dumps({'fixture': 'CPU_ONLY_NO_MODEL', 'context': context,
                                  'source_version': version, 'vision': bool(vision)})

    def run(self, prompt, count, concurrency, temperature, top_k, top_p, seed, draft):
        if prompt == [3]:
            raise RuntimeError('Fixture completion failed')
        assert prompt == [1, 2] and count == 4 and concurrency == 2
        assert temperature == 1 and top_k == 20 and top_p == .95 and seed == 18446744073709551615 and draft in (0, 1)
        return json.dumps({'fixture': 'CPU_ONLY_NO_MODEL', 'ids': [1, 2], 'seed': seed, 'draft': bool(draft)})

    def close(self):
        pass
