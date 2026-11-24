# SPDX-License-Identifier: MIT
"""Read three already qualified full banks; never generate an oracle from the candidate."""
import gzip,hashlib,json,struct
from pathlib import Path

def sha_file(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def extract(path,expected):
    assert sha_file(path)==expected,'Qualified reference archive differs'
    banks=[];normal=timed=0
    with gzip.open(path,'rb')as f:
        assert f.read(8)==b'LIEHCX01'
        for record in range(60):
            header=f.read(64);assert len(header)==64
            ident,n,kind,ref,wn,xn,count,flags=struct.unpack('<8Q',header)
            assert ident==record and 0<n<=2049 and kind<=2 and flags==1
            assert count==2049*320+32
            if kind==2:assert wn==xn==0 and ref in [15,16,17]
            else:assert wn==320*10240+32 and xn==n*10240+32
            sizes=[wn*2,xn*2,count*4,count*4,count*2,count*2]
            arrays=[]
            for size in sizes:
                raw=f.read(size);assert len(raw)==size;arrays.append(raw)
            if kind==1:
                assert record==15+ref and n==2048 and ref==len(banks)
                assert arrays[2]==arrays[3]and arrays[4]==arrays[5]
                banks.append(dict(bank=ref,rows=n,weight_words=wn,input_words=xn,output_words=count,
                    weights_sha256=hashlib.sha256(arrays[0]).hexdigest(),
                    input_sha256=hashlib.sha256(arrays[1]).hexdigest(),
                    reference_f32_sha256=hashlib.sha256(arrays[2]).hexdigest(),
                    reference_half_sha256=hashlib.sha256(arrays[4]).hexdigest()))
            if kind==0:normal+=1
            if kind==2:timed+=1
        assert not f.read(1),'Trailing qualified reference bytes'
    assert len(banks)==3 and normal==15 and timed==42
    assert len({x['weights_sha256']+x['input_sha256']for x in banks})==3
    return dict(schema='synapse-lie.hc-calibration-reference.v1',passed=True,
        source_archive_sha256=expected,banks=banks,source_records=60,
        source_numerical_qualification='R456 full120pairs/216FP64, exact frozen CPU replay',
        model_inference=False,new_GPU_work=False)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=extract(a.archive,a.sha256)
    with a.output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(passed=True,reference_banks=3,new_GPU_work=False)))
