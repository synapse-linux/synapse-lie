# SPDX-License-Identifier: MIT
"""Keep large exact transcripts compressed in git; original files remain untouched."""
import base64,hashlib,json,zlib
from pathlib import Path
H=Path(__file__).resolve().parent
p=H/'retained-result-inventory.json';x=json.loads(p.read_text());small=[];packed=[]
for row in x['files']:
    if row['path']=='result-large-texts.compressed.raw.json':continue
    path=H/row['path'];data=path.read_bytes()
    assert len(data)==row['bytes']and hashlib.sha256(data).hexdigest()==row['sha256']
    if len(data)>500000:
        compressed=zlib.compress(data,3)
        assert zlib.decompress(compressed)==data
        packed.append(dict(original=row['path'],bytes=len(data),sha256=row['sha256'],compression='zlib',encoding='base64',base64=base64.b64encode(compressed).decode()))
    else:small.append(row)
payload=H/'result-large-texts.compressed.raw.json'
payload.write_text(json.dumps(dict(files=packed,reason='Exact large original JSON/JSONL evidence; zlib/base64 reduces repository size, original files stay local/remote.'),indent=2)+'\n')
for path in [payload,H/'retain-result.py']:
 small.append(dict(path=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
x['files']=small;x['large_texts_retained_in_exact_compressed_transport']=len(packed)
p.write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(dict(passed=True,large_texts=len(packed),original_bytes=sum(a['bytes']for a in packed),compressed_transport_bytes=payload.stat().st_size,original_bytes_unchanged=True)))
