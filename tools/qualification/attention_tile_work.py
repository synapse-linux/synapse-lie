# SPDX-License-Identifier: MIT
"""CPU source-work pricing for native four-query sparse attention; no forward."""
import hashlib
import struct
import numpy as np

QUERY_ROWS, HEADS_PER_KV, ROW_BLOCKS, BLOCKS_PER_TILE = 4, 12, 3, 4
ROW_QUERIES = tuple(tuple(sorted({(rb*16+r)//12 for r in range(16)})) for rb in range(3))
assert ROW_QUERIES == ((0,1),(1,2),(2,3))


def validate(mask,start):
    if not __debug__:
        raise RuntimeError('Source-work qualification requires enabled assertions')
    assert isinstance(mask,np.ndarray) and mask.dtype==np.dtype('<u4') and mask.ndim==2
    assert type(start)is int and start>=0
    rows,pitch=mask.shape
    assert 0<rows<=2048 and start+rows<=262144
    assert (start+rows+127)//128<=pitch<=2050
    return rows,pitch


def union_blocks(mask,start,first):
    rows,pitch=mask.shape
    end=start+rows
    visible_end=min(end,start+first+4)
    nblocks=(visible_end+3)//4
    tail=(start+first+1)//4
    bits=0
    for row in range(first,min(first+4,rows)):
        bits|=int.from_bytes(mask[row].tobytes(),'little')
    bits|=((1<<(nblocks-tail))-1)<<tail
    bits&=(1<<nblocks)-1
    words=(nblocks+7)//8
    expanded=np.unpackbits(np.frombuffer(bits.to_bytes(words,'little'),dtype=np.uint8),bitorder='little')
    selected=np.flatnonzero(expanded[:nblocks]).astype('<u4')
    return selected,nblocks


def price(mask,start):
    rows,pitch=validate(mask,start)
    blocks=tiles=prunable=0
    by_rb=[0,0,0]
    signature=hashlib.sha256()
    histogram=[0,0,0,0]
    for first in range(0,rows,4):
        selected,nblocks=union_blocks(mask,start,first)
        signature.update(struct.pack('<III',first,nblocks,len(selected)))
        signature.update(selected.tobytes())
        blocks+=len(selected)
        nt=(len(selected)+3)//4
        tiles+=nt
        if nt==0:
            continue
        padded=np.full(nt*4,nblocks,dtype=np.uint32)
        padded[:len(selected)]=selected
        # Any live key in a four-token selection block is enough for a row
        # tile. Padding never becomes a valid query/key pair.
        clipped=np.minimum(padded,nblocks-1)
        query_live=np.zeros((nt*4,4),dtype=bool)
        for q in range(4):
            if first+q>=rows:
                continue
            pos=start+first+q
            old=((mask[first+q,clipped//32]>>(clipped%32))&1)!=0
            query_live[:,q]=(padded<nblocks)&(padded*4<=pos)&(old|(padded>=(pos+1)//4))
        tile_queries=np.any(query_live.reshape(nt,4,4),axis=1)
        live=np.column_stack([np.any(tile_queries[:,qs],axis=1)for qs in ROW_QUERIES])
        missing=np.sum(~live,axis=1)
        for n in range(4):histogram[n]+=int(np.count_nonzero(missing==n))
        for rb in range(3):by_rb[rb]+=int(np.count_nonzero(~live[:,rb]))
        prunable+=int(np.sum(missing))
    native=64*3*tiles
    saved_one_phase=32*prunable
    return dict(rows=rows,start=start,pitch=pitch,CTA_count=2*((rows+3)//4),
        gathered_blocks_per_KV=blocks,key_tiles_per_KV=tiles,
        native_row_tiles_per_KV=3*tiles,fully_masked_row_tiles_per_KV=prunable,
        masked_row_tiles_by_rb=by_rb,tiles_by_masked_row_tile_count=histogram,
        native_source_WMMA_calls=native,QK_only_source_WMMA_calls=native-saved_one_phase,
        PV_only_source_WMMA_calls=native-saved_one_phase,
        QK_and_PV_source_WMMA_calls=native-2*saved_one_phase,
        logical_KV_request_bytes=8192*blocks,candidate_logical_KV_request_ratio=1.0,
        QK_predicate_mask_read_upper_bound_bytes=128*tiles,
        ordered_union_blocks_sha256=signature.hexdigest(),
        QK_only_total_WMMA_delta_percent=-100*saved_one_phase/native if native else 0,
        QK_and_PV_total_WMMA_delta_percent=-200*saved_one_phase/native if native else 0)


def scalar(mask,start):
    """Independent tiny-fixture oracle: enumerate every query/head-row/key."""
    rows,pitch=validate(mask,start)
    all_blocks=all_tiles=missing=0
    per_rb=[0,0,0];signature=hashlib.sha256()
    for first in range(0,rows,4):
        limit=(min(start+rows,start+first+4)+3)//4
        selected=[]
        for block in range(limit):
            chosen=block>=(start+first+1)//4
            for row in range(first,min(first+4,rows)):
                chosen|=bool((int(mask[row,block//32])>>(block%32))&1)
            if chosen:selected.append(block)
        signature.update(struct.pack('<III',first,limit,len(selected)))
        signature.update(struct.pack('<'+'I'*len(selected),*selected))
        all_blocks+=len(selected)
        for offset in range(0,len(selected),4):
            all_tiles+=1
            keys=[4*b+k for b in selected[offset:offset+4]for k in range(4)]
            for rb in range(3):
                seen=False
                for local in range(16):
                    query=first+(rb*16+local)//12
                    if query>=rows:continue
                    pos=start+query
                    for key in keys:
                        if key>pos:continue
                        old=bool((int(mask[query,(key//4)//32])>>((key//4)%32))&1)
                        if key>=((pos+1)//4)*4 or old:seen=True;break
                    if seen:break
                if not seen:missing+=1;per_rb[rb]+=1
    return dict(gathered_blocks_per_KV=all_blocks,key_tiles_per_KV=all_tiles,
        fully_masked_row_tiles_per_KV=missing,masked_row_tiles_by_rb=per_rb,
        ordered_union_blocks_sha256=signature.hexdigest())
