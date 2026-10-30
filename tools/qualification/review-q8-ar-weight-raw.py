# SPDX-License-Identifier: MIT
"""Independent integer byte/address oracle; never evaluates half patterns as FP."""
import gzip
import struct
import numpy as np

G,ROWS,COUNT=16,1025,328000

def check_packets(source,m,base,packets,indices):
    assert m in (16384,13312) and base in (32,34,38,46)
    assert len(source)==m*80*34+128
    indices=np.asarray(indices,dtype=np.uint64)
    packets=np.asarray(packets)
    assert indices.ndim==1 and len(indices)>0 and np.all(indices<COUNT)
    assert np.all(indices[1:]>indices[:-1]) and packets.shape==(len(indices),4)
    row_slot=indices//320
    thread=(indices//5)%64
    row=np.where(row_slot<1024,row_slot,m-1)
    block=(thread%32)//4+(thread//32+(indices%5)*2)*8
    offsets=(row*80+block)*34
    assert np.all(offsets+34<=m*80*34)
    raw=np.frombuffer(source,dtype=np.uint8)
    at=base+offsets
    scale=raw[at].astype(np.uint32)|(raw[at+1].astype(np.uint32)<<8)
    code=at+2+4*(2*(thread%4))
    def word(p):
        return sum(raw[p+i].astype(np.uint32)<<(i*8)for i in range(4))
    assert np.array_equal(packets[:,0],offsets)
    assert np.array_equal(packets[:,1],scale)
    assert np.array_equal(packets[:,2],word(code))
    assert np.array_equal(packets[:,3],word(code+4))
    return scale

def check(path):
    records=0
    with gzip.open(path,'rb')as stream:
        def take(n):
            data=stream.read(n);assert len(data)==n,'Short raw archive';return data
        assert take(8)==b'LIEQ8A01'
        for case in range(8):
            ordinal,m,base,nsource,count,noutput,guard,flags=struct.unpack('<8Q',take(64))
            assert ordinal==case and m==(16384 if case<4 else 13312)and base==(32,34,38,46)[case%4]
            assert nsource==m*80*34+128 and count==COUNT and noutput==COUNT+2*G and guard==G and flags==0
            source=take(nsource)
            assert source[:base]==bytes([0xa5])*base and source[base+m*80*34:]==bytes([0xa5])*(128-base)
            out=np.frombuffer(take(noutput*16),dtype='<u4').reshape(noutput,4)
            assert np.all(out[:G]==0xcdcdcdcd)and np.all(out[G+COUNT:]==0xcdcdcdcd)
            scale=check_packets(source,m,base,out[G:G+COUNT],np.arange(COUNT,dtype=np.uint64))
            assert np.array_equal(np.unique(scale),np.arange(65536,dtype=np.uint32))
            records+=COUNT
        assert not stream.read(1),'Trailing raw archive data'
    return dict(passed=True,cases=8,integer_packets=records,code_words=records*2,
        scale_encodings_per_case=65536,integer_transport_only=True,numerical_equivalence_assessed=False)
