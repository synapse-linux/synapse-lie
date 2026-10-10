# SPDX-License-Identifier: MIT
"""Independent original Torch mask/control source capsule; no build/install/GPU."""
import datetime,hashlib,json,urllib.request
from pathlib import Path
PIN='9186a08b2c12b534aa935ca92e3f94834939c06a'
FILES=('LICENSE','aten/src/ATen/native/TensorAdvancedIndexing.cpp','aten/src/ATen/native/PadNd.cpp','aten/src/ATen/AccumulateType.h')
root=Path(__file__).resolve().parents[2];out=root/'third_party/pytorch-9186a08b2c-grammar-mask';out.mkdir()
record={'schema':1,'upstream':'pytorch/pytorch','commit':PIN,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'files':{},'complete':False,'errors':[],'scope':'Original masked_fill clone/constant padding/control; source only'}
try:
    for name in FILES:
        url=f'https://raw.githubusercontent.com/pytorch/pytorch/{PIN}/{name}'
        req=urllib.request.Request(url,headers={'User-Agent':'Synapse-LIE-source-provenance'})
        with urllib.request.urlopen(req,timeout=45) as response:
            data=response.read(2097153)
            if response.status!=200 or len(data)>2097152:raise ValueError('Invalid or oversized official source')
        p=out/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        record['files'][name]={'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    record['complete']=True
except Exception as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)});raise
finally:out.joinpath('source.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'source_files':len(record['files']),'complete':record['complete'],'source_only':True}))
