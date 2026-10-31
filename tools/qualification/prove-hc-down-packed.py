# SPDX-License-Identifier: MIT
"""Integer ownership/order proof over the original geometry proof, no GPU."""
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_geometry', H/'prove-hc-down-tokens.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def prove():
    native = m.tile(64, 32, 16, 16, 256)
    matched = m.tile(64, 32, 16, 16, 256)
    wide = m.tile(64, 64, 16, 32, 256)
    # This proof uses the canonical output/global-packet/K16 coordinates.
    # The actual C17 mapper is exercised exhaustively in its own CTest.
    for record in (matched, wide):
        record['source_LDS_bytes'] = (record['BM'] + record['BN']) * record['BK'] * 2
        assert record['source_LDS_bytes'] <= 65536
        assert record['ordered_K16_chains'] == native['ordered_K16_chains']
        assert record['dynamic_barriers_per_CTA'] == native['dynamic_barriers_per_CTA'] == 81
        record['LDS_packet_permutation'] = 'row*256 + (column XOR ((row AND 7)*8))'
    W, X = 320 * 10240 * 2, 2048 * 10240 * 2
    budgets = {}
    for name, record in (('native', native), ('matched', matched), ('wide', wide)):
        gx, gy = 5, 2048 // record['BN']
        budgets[name] = dict(grid=[gx, gy], source_weight_bytes=W*gy,
            source_activation_bytes=X*gx, source_operand_bytes=W*gy+X*gx,
            unique_weight_bytes=W, unique_activation_bytes=X,
            dynamic_CTA_barriers=gx*gy*81,
            wave_WMMA_operations=gx*gy*8*record['WTM']//16*(record['WTN']//16)*640)
    assert budgets['native']['source_operand_bytes'] == 629145600
    assert budgets['wide']['source_operand_bytes'] == 419430400
    assert budgets['native']['wave_WMMA_operations'] == budgets['wide']['wave_WMMA_operations'] == 1638400
    assert [x['source_LDS_bytes'] for x in (native, matched, wide)] == [50688, 49152, 65536]
    return dict(passed=True, GPU_used=False, numerical_GPU_qualified=False,
        performance_assessed=False, native=native, matched=matched, wide=wide,
        original_K16_chains_and_all_barriers=True, budgets=budgets,
        byte_counts_are_source_requests_not_physical_DRAM=True,
        private_runtime_envelope=dict(rows=2048, m=320, k=10240),
        tail_coordinates_are_CPU_only=True, new_quantization=False)


if __name__ == '__main__':
    record = prove()
    print(json.dumps({k: v for k, v in record.items() if k not in ('native', 'matched', 'wide')}, sort_keys=True))
