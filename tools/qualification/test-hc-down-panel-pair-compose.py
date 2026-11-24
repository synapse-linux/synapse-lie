# SPDX-License-Identifier: MIT
"""Source/control inverse, independent panel schedule and source-byte ledger."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    numerical = load('hc_panel_numerical', HERE / 'hc-down-panel-pair-compose.py')
    protocol = load('hc_panel_protocol', HERE / 'hc-down-panel-pair-fixture-compose.py')
    raw = (ROOT / 'kernels/hip/qwen_flash/hc_down_f16_body.inc').read_bytes()
    body, proof = numerical.compose(raw)
    assert proof['inverse_native_exact'] and proof['retained_K16_chains_per_panel'] == 2
    assert proof['native_source_changed'] is False
    assert body.count(b'__shared__ __align__(16)') == 2
    assert body.count(b'__builtin_amdgcn_wmma_f32_16x16x16_f16_w32') == 4
    assert body.count(b'asm volatile("" : "+v"(value))') == 4
    assert b'paired_ra[i] = *(const HcDownVector4*)(ap[i] + BM * ldw + ks * BK);' in body
    assert body.count(b'if (paired) {') == 3
    assert body.count(b'__syncthreads();') == raw.count(b'__syncthreads();') + 2
    assert b'half2' not in body and b'mtp' not in body.lower()

    refused = 0
    for anchor in [b'BK + 8', b'K / BK', b'__syncthreads();', b'kk += 16',
                   b'(kk & 16) == 0', b'value * scale', b'__float2half_rn(value)',
                   b'"+v"(value)', b'm0 = blockIdx.x * BM']:
        assert anchor in raw
        wrong = raw.replace(anchor, anchor + b'/* changed */', 1)
        try:
            numerical.compose(wrong)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Changed numerical/control source accepted')
    for wrong in [raw + b'\0', raw + b'\n', body]:
        try:
            numerical.compose(wrong)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Changed/already-composed numerical source accepted')

    protocols = []
    for kind, name in [('fixture', 'hc-down-chain-gpu.cpp'),
                       ('reader-base', 'review-hc-down-chain.py'),
                       ('entry-test', 'test-hc-down-buffer-entry.cpp')]:
        source = (HERE / name).read_bytes()
        product, note = protocol.compose(kind, source)
        assert note['inverse_native_exact']
        if kind == 'reader-base':
            def functions(text):
                return {n.name: ast.dump(n, include_attributes=False)
                        for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
            before, after = functions(source), functions(product)
            assert all(before[n] == after[n] for n in protocol.ORACLES)
        anchor = protocol.EDITS[kind][0][0].encode()
        for wrong in [source.replace(anchor, b'/* missing */', 1),
                      source + b'\n' + anchor, source + b'\0', product]:
            try:
                protocol.compose(kind, wrong)
            except ValueError:
                refused += 1
            else:
                raise AssertionError('Changed/already-composed protocol accepted')
        protocols.append(note)

    # Pure coordinate/order accounting; no CPU matrix arithmetic or inference.
    native = [(m, t) for m in range(5) for t in range(64)]
    groups = [2, 2, 1]
    candidate = [(2*g+p, t) for g, count in enumerate(groups)
                 for p in range(count) for t in range(64)]
    assert len(candidate) == len(set(candidate)) == 320
    assert set(candidate) == set(native)
    native_chains = [[k for k in range(0, 10240, 16) if (k//16)%2 == parity]
                     for parity in range(2)]
    for count in groups:
        chains = [[[], []] for _ in range(count)]
        for stage in range(40):
            for panel in range(count):
                for k in range(0, 256, 16):
                    chains[panel][(k//16)%2].append(stage*256+k)
        assert all(state == native_chains for state in chains)
    native_A = len(native) * 40 * 64 * 256 * 2
    native_B = len(native) * 40 * 32 * 256 * 2
    paired_A = sum(groups) * 64 * 40 * 64 * 256 * 2
    paired_B = len(groups) * 64 * 40 * 32 * 256 * 2
    assert native_A == paired_A == 419430400
    assert native_B == 209715200 and paired_B == 125829120
    print(json.dumps(dict(passed=True, CPU_only=True, GPU_compiled=False, GPU_used=False,
        composition=proof, protocol_compositions=protocols, negative_controls=refused,
        native_tiles=320, exact_two_chain_K16_orders_preserved=True,
        barriers_per_CTA=dict(native=81, paired=161, last_single_panel=81),
        logical_requests=dict(native_A=native_A, candidate_A=paired_A,
                              native_B=native_B, candidate_B=paired_B,
                              saved=native_B-paired_B),
        resource_and_numerical_GPU_qualification_pending=True)))


if __name__ == '__main__':
    main()
