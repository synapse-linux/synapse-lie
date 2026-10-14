#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Count source-level WMMA index operand requests for aligned GLM prompts."""

import argparse
import hashlib
import json
from pathlib import Path


SOURCE = Path('src/models/glm53/index_scores_wmma.hip.inc')
LAUNCHER = Path('src/models/glm53/dsa_batch.hip.inc')
DSA_LAYERS = 11
CHUNK = 2048
QUERY_TILE = 16
KEY_TILE = 16
LANES = 32
HEADS = 32
DIMENSIONS = 128
VECTOR_HALVES = 16


def audit(prompt):
    if prompt < 2 * CHUNK or prompt % CHUNK:
        raise ValueError('Prompt must contain aligned sparse 2048-token chunks')
    active = launched = 0
    for chunk in range(2, prompt // CHUNK + 1):
        position = (chunk - 1) * CHUNK
        pools = (position + CHUNK) // 4
        x_tiles = (pools + KEY_TILE - 1) // KEY_TILE
        for query_tile in range(CHUNK // QUERY_TILE):
            visible_max = position + (query_tile + 1) * QUERY_TILE
            active_x = (visible_max // 4 + KEY_TILE - 1) // KEY_TILE
            launched += x_tiles
            active += min(active_x, x_tiles)
    launched *= DSA_LAYERS
    active *= DSA_LAYERS
    # Each lane loads a 16-half vector for high and low query terms at all
    # eight 16-element K slices of every head. The two half-lanes repeat a
    # token's query vector. Keys are loaded once before the head loop.
    query_bytes_per_cta = LANES * HEADS * (DIMENSIONS // VECTOR_HALVES) * 2 * VECTOR_HALVES * 2
    key_bytes_per_cta = LANES * (DIMENSIONS // VECTOR_HALVES) * VECTOR_HALVES * 2
    return {
        'prompt_tokens': prompt,
        'launched_ctas': launched,
        'ctas_passing_coarse_causal_guard': active,
        'query_source_request_bytes_per_active_cta': query_bytes_per_cta,
        'key_source_request_bytes_per_active_cta': key_bytes_per_cta,
        'query_source_request_tib': active * query_bytes_per_cta / 2**40,
        'key_source_request_gib': active * key_bytes_per_cta / 2**30,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = SOURCE.read_text()
    launcher = LAUNCHER.read_text()
    required = (
        'using index_v16h = _Float16 __attribute__((ext_vector_type(16)))',
        'unsigned lane=threadIdx.x,sub=lane&15,half=lane>>4;',
        'unsigned t0=blockIdx.y*16,row0=blockIdx.x*16;',
        'unsigned t=t0+sub;',
        'for(unsigned h=0;h<32;++h)',
        'for(unsigned d=0;d<8;++d)',
        '__builtin_memcpy(&qhi,query+at,sizeof(index_v16h));',
        '__builtin_memcpy(&qlo,query+query_count+at,sizeof(index_v16h));',
        'high=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32',
        'low=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32',
    )
    if any(item not in source for item in required):
        raise ValueError('WMMA source no longer matches counted load geometry')
    if ('dim3(((position+tokens)/4+15)/16,(tokens+15)/16),dim3(32)' not in
            launcher):
        raise ValueError('Untiled WMMA launch grid no longer matches geometry')
    report = {
        'schema': 'synapse-lie.glm53-index-wmma-query-traffic.v1',
        'SPDX-License-Identifier': 'MIT',
        'scope': 'Source-level operand requests, not ISA loads, cache misses, DRAM bytes or elapsed time',
        'source': str(SOURCE),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'launcher': str(LAUNCHER),
        'launcher_sha256': hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
        'aligned_chunk_tokens': CHUNK,
        'dsa_layers': DSA_LAYERS,
        'tile': {'query_tokens': QUERY_TILE, 'pooled_keys': KEY_TILE, 'lanes': LANES},
        'duplicate_query_load_factor_from_half_lanes': 2,
        'rows': [audit(p) for p in (16384, 131072, 262144)],
        'limits': [
            'Compiler coalescing, caches and memory transaction sizes are not measured.',
            'The source request count includes query vectors for lanes whose score store is causally masked inside an active tile.',
            'A wider key tile can reuse query operands only if its register and occupancy costs are acceptable.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'rows': len(report['rows']), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
