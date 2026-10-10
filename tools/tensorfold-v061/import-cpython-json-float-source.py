# SPDX-License-Identifier: MIT
"""Independent original CPython JSON number source; no interpreter/build/install/GPU."""
import datetime,hashlib,json,urllib.request
from pathlib import Path
PIN='f6650f9ad73359051f3e558c2431a109bc016664'
FILES=('LICENSE','Python/dtoa.c','Python/pystrtod.c','Include/internal/pycore_dtoa.h','Include/internal/pycore_pystate.h','Modules/_json.c','Include/pystrtod.h','Include/pymath.h','Include/internal/pycore_pymath.h','Objects/floatobject.c')
root=Path(__file__).resolve().parents[2];out=root/'third_party/cpython-f6650f9ad7-json-float';out.mkdir()
record={'schema':1,'upstream':'python/cpython','commit':PIN,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'files':{},'complete':False,'errors':[],'scope':'Original CPython3.12.3 JSON shortest-number serialization; source only'}
try:
    for name in FILES:
        url=f'https://raw.githubusercontent.com/python/cpython/{PIN}/{name}'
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
