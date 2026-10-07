# SPDX-License-Identifier: MIT
"""Independently retain original optional grammar sources, refusing overwrite.

No build, installation, model or GPU operation. Frozen source files and
licenses are byte-identical. This candidate pin is not installed reference
identity. Receipts belong in a persistent project-owned evidence directory.
"""
import argparse, hashlib, io, json, tarfile, urllib.request
from pathlib import Path

XGRAMMAR='97787376faee5ed8466cfad57c99855e4ce2f6aa'
DLPACK='bbd2f4d32427e548797929af08cfe2a9cbb3cf12'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--destination',type=Path,required=True)
p.add_argument('--evidence',type=Path,required=True)
a=p.parse_args()
if a.destination.exists():raise SystemExit('Frozen original grammar destination already exists')
a.evidence.mkdir(parents=True,exist_ok=True)
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Synapse-LIE-source-provenance'}),timeout=45).read()
def retain(repository,pin,destination,expected_hash):
    url=f'https://codeload.github.com/{repository}/tar.gz/{pin}'
    raw=get(url);digest=hashlib.sha256(raw).hexdigest()
    if digest!=expected_hash:raise SystemExit('Official source archive differs from the retained pin')
    with (a.evidence/(repository.split('/')[-1]+'-official-source.tar.gz')).open('xb') as out:out.write(raw)
    destination.mkdir(parents=True,exist_ok=True);inventory=[];prefix=f'{repository.split("/")[-1]}-{pin}/'
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
        for member in tar.getmembers():
            if member.isdir():continue
            if not member.isfile() or not member.name.startswith(prefix):raise SystemExit('Unexpected official archive member')
            rel=Path(member.name[len(prefix):])
            if rel.is_absolute() or '..' in rel.parts:raise SystemExit('Unsafe official source member')
            data=tar.extractfile(member).read();target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as out:out.write(data)
            inventory.append({'path':rel.as_posix(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    record={'repository':f'https://github.com/{repository}','commit':pin,'archive_url':url,'archive_sha256':digest,
            'source_unmodified':True,'inventory':inventory,'compiler_or_runtime_qualified':False}
    destination.joinpath('source.json').write_text(json.dumps(record,indent=2)+'\n')
    print(repository,pin,len(inventory),'original files retained')
tree=get(f'https://api.github.com/repos/mlc-ai/xgrammar/git/trees/{XGRAMMAR}?recursive=1')
with (a.evidence/'official-xgrammar-tree.json').open('xb') as out:out.write(tree)
value=json.loads(tree)
if value.get('truncated'):raise SystemExit('Original git tree discovery was truncated')
link=next(x for x in value['tree'] if x['path']=='3rdparty/dlpack')
if link['type']!='commit' or link['mode']!='160000' or link['sha']!=DLPACK:raise SystemExit('Original DLPack gitlink differs')
retain('mlc-ai/xgrammar',XGRAMMAR,a.destination,'87bc16759aadc535e3585551cfc086d0db704a1c12d0a97a3261650a62731719')
retain('dmlc/dlpack',DLPACK,a.destination/'3rdparty/dlpack','f5dcb30f8a3d1a41d48b5d5b3fe1631dfce11de76f9e7e5bd22c6dc75a758885')
