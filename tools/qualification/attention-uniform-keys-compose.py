# SPDX-License-Identifier: MIT
"""Reversible wave-uniform integer tile state over the selected attention body."""
import hashlib,json
from pathlib import Path
import sys

Q=Path(__file__).resolve().parent
SOURCE_SHA256='c3bae420e92678a22b568549f3e45887040ffd0566cbbaff9512a40ab5c72384'
DENSE_SOURCE_SHA256='26987aca99b6046b344a374c2aec91add0daa0b860f4b16116386115e838e216'
STEM='WmmaTaggedUniformKeysKernel'
HELPER='''  // All lanes reach both gather calls with the same cursor and shared list.
  // Broadcast integer metadata inside each full wave; retain every ID/flag.
  const auto wave_uniform_tile = [](Tile& tile) {
#pragma unroll
    for (unsigned i = 0; i < kBlocksPerTile; ++i)
      tile.block[i] = __builtin_amdgcn_readfirstlane(tile.block[i]);
    tile.count = __builtin_amdgcn_readfirstlane(tile.count);
    tile.query_flags = __builtin_amdgcn_readfirstlane(tile.query_flags);
  };
'''
EDITS=(
 ('WmmaCausalAttentionKernel(',STEM+'('),
 ('  // Key position of tile row `r` (0..15), or context_end past the tile.',
  HELPER+'  // Key position of tile row `r` (0..15), or context_end past the tile.'),
 ('  std::uint32_t cursor = gather_tile(0, cur);',
  '  std::uint32_t cursor = gather_tile(0, cur);\n  wave_uniform_tile(cur);'),
 ('    cursor = gather_tile(cursor, pre);',
  '    cursor = gather_tile(cursor, pre);\n    wave_uniform_tile(pre);'),
)


def qualified_sparse_source(source):
    # Restore the R780 sparse signature and exact body from the source that
    # also instantiates ordered dense PP2048. Keep both source digests pinned.
    if hashlib.sha256(source).hexdigest()==DENSE_SOURCE_SHA256:
        signature = b'kMaskCapacity = kWmmaMaxMaskWords,\n         bool kOrderedDenseK16 = false>'
        assert source.count(signature)==1
        source=source.replace(signature,b'kMaskCapacity = kWmmaMaxMaskWords>',1)
        for dense in (
            b'  static_assert(!kOrderedDenseK16 || (!kPackHeads && !kLateV &&\n'
            b'                kQueryRows == 16 && kKeys == 16));\n',
            b'    if constexpr (kOrderedDenseK16) {\n'
            b'      // The admission plan selects a complete first PP2048 chunk.\n'
            b'      // Each 16-query group ends at a complete, consecutive K16 tile.\n'
            b'      tile.block[0] = b;\n'
            b'      tile.count = b < n_blocks ? kBlocksPerTile : 0;\n'
            b'      return b + tile.count;\n'
            b'    }\n',
            b'    if constexpr (kOrderedDenseK16) {\n'
            b'      return tile.block[0] * ratio + r;\n'
            b'    }\n',
        ):
            assert source.count(dense)==1
            source=source.replace(dense,b'',1)
    assert hashlib.sha256(source).hexdigest()==SOURCE_SHA256,'Selected attention changed'
    return source


def compose(source):
    source=qualified_sparse_source(source)
    before=source.decode();text=before
    for old,new in EDITS:
        assert text.count(old)==1 and new not in text,old
        text=text.replace(old,new,1)
    back=text
    for old,new in reversed(EDITS):
        assert back.count(new)==1
        back=back.replace(new,old,1)
    assert back==before
    assert text.count('__syncthreads()')==before.count('__syncthreads()')
    assert text.count('Wmma(')==before.count('Wmma(')
    return text


def renamed(source):
    pairs=(('attention-chunk2048','attention-uniform-keys'),
           ('lie_diag_attention_chunk2048','lie_diag_attention_uniform_keys'),
           ('WmmaTaggedChunk2048Kernel',STEM))
    text=source
    for old,new in pairs:text=text.replace(old,new)
    restored=text
    for old,new in reversed(pairs):restored=restored.replace(new,old)
    assert restored==source
    return text


def generate():
    root=Q.parents[1]
    files={'attention-uniform-keys-body.hpp':compose((root/'kernels/hip/qwen_flash/attention_wmma.hpp').read_bytes())}
    for name in ('attention-chunk2048.h','attention-chunk2048-plan.c',
                 'attention-chunk2048-entry.inc','test-attention-chunk2048-entry.cpp'):
        files[name.replace('attention-chunk2048','attention-uniform-keys')]=renamed((Q/name).read_text())
    return files


if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);files=generate()
    for n,text in files.items():(out/n).write_text(text)
    (out/'composition.json').write_text(json.dumps(dict(passed=True,source_sha256=SOURCE_SHA256,
        axis='Wave-uniform key IDs,count and visibility flags after each gather',
        source_reverse_projection_exact=True,FP_arithmetic_mask_order_barriers_unchanged=True,
        logical_KV_bytes_changed=False,full_32_lane_collective_required=True,
        generated_sha256={n:hashlib.sha256(s.encode()).hexdigest()for n,s in files.items()},
        GPU_used=False,performance_measured=False,normal_default_changed=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_used=False,files=len(files))))
