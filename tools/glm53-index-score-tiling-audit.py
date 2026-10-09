#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit bounded GLM DSA score backing without executing a model or GPU."""

import argparse
import hashlib
import json
from pathlib import Path


CONTEXTS = (16_384, 131_072, 262_144, 1_048_576)
TILES = (128, 256, 512)
CHUNK = 2_048
SELECTED_ROW = 2_051
INDEX_STAGES_PER_TILE = 6  # query pack, scorer, preview, threshold, refine, final select
SOURCE_FILES = (
    'cmake/glm53/CMakeLists.txt',
    'src/models/glm53/batch_layout.c',
    'src/models/glm53/dsa_batch.hip.inc',
    'src/models/glm53/index_plan.c',
    'src/models/glm53/index_scores_wmma.hip.inc',
    'src/models/glm53/index_select_batch.hip.inc',
    'src/models/glm53/gpu_buffer_checks.hip.inc',
    'src/models/glm53/numeric.hip.inc',
)
SOURCE_CONTRACT = {
    'cmake/glm53/CMakeLists.txt': (
        'option(LIE_GLM53_GPU_SCOPES',
    ),
    'src/models/glm53/batch_layout.c': (
        'p.bytes[GB_SCORES]=(size_t)tokens*(context/4?context/4:1)*4;',
    ),
    'src/models/glm53/index_plan.c': (
        'p.score_stride=context/4?context/4:1;',
        'p.score_bytes=(size_t)tokens*p.score_stride*4;',
        'p.selected_bytes=(size_t)tokens*2051*4;',
    ),
    'src/models/glm53/dsa_batch.hip.inc': (
        'const size_t rows=capacity/4?capacity/4:1;',
        'position,capacity,tokens,e);',
        'position,(unsigned)rows,tokens);',
    ),
    'src/models/glm53/index_scores_wmma.hip.inc': (
        'packed[count+i]=__float2half_rn(v-__half2float(high));',
        'const size_t query_count=(size_t)tokens*4096;',
        'query+query_count+at',
    ),
    'src/models/glm53/numeric.hip.inc': (
        'if (rc==hipSuccess && !g->submission_scope) rc=hipStreamSynchronize(g->stream);',
        'b->next=g->buffers; g->buffers=b; *out=b; return LIE_OK;',
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_tile(position, tokens, capacity, tile):
    """Prove absolute query/visibility/selection slots survive tile rebasing."""
    rows = max(1, capacity // 4)
    seen = bytearray(tokens)
    for offset in range(0, tokens, tile):
        count = min(tile, tokens - offset)
        require(offset % 16 == 0, 'WMMA 16-query grid would change grouping')
        require(count * rows * 4 <= tile * rows * 4,
                'Score tile exceeds its proposed allocation')
        for local in range(count):
            source = offset + local
            absolute = position + source
            require(not seen[source], 'Query is selected twice')
            seen[source] = 1
            require(position + offset + local == absolute,
                    'Causal position changed')
            require((position + offset + local + 1) // 4 ==
                    (position + source + 1) // 4,
                    'Visible pooled rows changed')
            require((offset + local) * SELECTED_ROW ==
                    source * SELECTED_ROW,
                    'Selected output slot changed')
            require(local * rows * 4 < tile * rows * 4,
                    'Rebased score row exceeds tile')
    require(all(seen), 'Query coverage is incomplete')
    return (tokens + tile - 1) // tile


def strategy(end):
    pools = end // 4
    if end <= 2_048:
        return 'dense'
    if pools <= 8_192:
        return 'radix8192'
    if pools <= 16_384:
        return 'radix16384'
    if pools <= 32_768:
        return 'radix32768'
    return 'stream'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite index tiling audit')
    root = Path(__file__).resolve().parents[1]
    source_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                     for name in SOURCE_FILES}
    for name, snippets in SOURCE_CONTRACT.items():
        source = (root / name).read_text()
        for snippet in snippets:
            require(snippet in source, 'Source geometry contract changed: ' + name)
    contexts = {}
    for capacity in CONTEXTS:
        full_bytes = CHUNK * (capacity // 4) * 4
        full_chunks = capacity // CHUNK
        sparse_chunks = full_chunks - 1  # First 2K chunk takes dense MHA.
        selected_bytes = CHUNK * SELECTED_ROW * 4
        alternatives = {}
        for tile in TILES:
            tiles_per_chunk = audit_tile(CHUNK, CHUNK, capacity, tile)
            # Include the first and last sparse chunk, and a ragged request.
            require(audit_tile(capacity - CHUNK, CHUNK, capacity, tile) ==
                    tiles_per_chunk, 'Last sparse chunk differs')
            audit_tile(CHUNK + 3, CHUNK - 7, capacity, tile)
            bounded_bytes = tile * (capacity // 4) * 4
            canonical_strategy_changes = sum(
                strategy(position + offset + tile) != strategy(position + CHUNK)
                for position in range(CHUNK, capacity, CHUNK)
                for offset in range(0, CHUNK, tile))
            require(canonical_strategy_changes == 0,
                    'Canonical full chunk crosses a selector strategy')
            alternatives[str(tile)] = {
                'score_backing_bytes': bounded_bytes,
                'score_backing_saved_bytes': full_bytes - bounded_bytes,
                'selected_output_bytes_unchanged': selected_bytes,
                'packed_query_tile_bytes': tile * 4096 * 2 * 2,
                'tiles_per_full_sparse_chunk': tiles_per_chunk,
                'canonical_tiles_with_different_selector_strategy':
                    canonical_strategy_changes,
                'additional_pack_and_index_launches_over_full_prompt':
                    sparse_chunks * 11 * (tiles_per_chunk - 1) * INDEX_STAGES_PER_TILE,
            }
        contexts[str(capacity)] = {
            'full_batch_score_backing_bytes': full_bytes,
            'full_2048_token_chunks': full_chunks,
            'sparse_chunks_per_dsa_layer': sparse_chunks,
            'dsa_layers': 11,
            'tile_alternatives': alternatives,
        }
    report = {
        'schema': 'synapse-lie.glm53-index-score-tiling-audit.v1',
        'scope': 'Source-derived DSA score-buffer/launch geometry only; no GPU or model run',
        'source_sha256': source_hashes,
        'geometry': {'chunk_tokens': CHUNK, 'selected_slots_per_token': SELECTED_ROW,
                     'score_stride_floats': 'capacity/4, unchanged',
                     'pack_and_index_stages_repeated_per_tile': INDEX_STAGES_PER_TILE},
        'contexts': contexts,
        'required_invariants': [
            'Store every tile output in the original full-batch selected slot.',
            'Pack each tile into contiguous high-then-low halves; rebasing the full-chunk packed pointer reads the wrong low half.',
            'Rebase original F32 query, head-weight and selected-ID views to tile start while keeping absolute causal position.',
            'Compute pooled-key maximum once at the original whole-batch horizon and keep it outside reused per-tile threshold slots.',
            'Keep the original full-batch selector strategy even when an early tile crosses a strategy threshold.',
            'Reuse scores only after scorer, preview, threshold, exact refinement and final selection for that tile complete in one stream.',
            'Avoid persistent GPU-view handles per tile and preserve submission scope to avoid a synchronization for each tile.',
            'Do not tile the dense MHA path or change the one-token decode score buffer.',
        ],
        'limits': [
            'Tiling saves allocated score backing, not score cells or packed-weight traffic.',
            'The launch estimate counts one query pack plus five index stages per tile; it excludes one whole-batch key maximum and sparse attention.',
            'More launches and different cache behavior can regress PP; no speedup or 1M memory fit is predicted.',
            'Source geometry and causal slot equality do not prove bitwise GPU results or lifetime safety.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(args.output),
                      'one_million_old_score_bytes': contexts['1048576']['full_batch_score_backing_bytes'],
                      'one_million_tile512_score_bytes': contexts['1048576']['tile_alternatives']['512']['score_backing_bytes']}))


if __name__ == '__main__':
    main()
