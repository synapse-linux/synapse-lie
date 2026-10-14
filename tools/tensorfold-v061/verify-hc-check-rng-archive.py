# SPDX-License-Identifier: MIT
"""Verify every downloaded HC private RNG evidence member without extraction."""
from pathlib import Path
import hashlib
import json
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]
COLLECTION=ROOT/'evidence/native-hc-check-rng-collection-r1'
OUT=COLLECTION/'archive';META=COLLECTION/'metadata-r1/raw'
proof={'exit_code':125,'errors':[],'started_ns':time.time_ns(),
       'command':['python3','-B','tools/tensorfold-v061/verify-hc-check-rng-archive.py'],
       'scope':'Every owned HC private RNG tar member SHA-256, size and name; no extraction or model inference'}
try:
    expected=json.loads((META/'verification.json').read_text());post=json.loads((META/'postflight.json').read_text())
    downloaded=json.loads((OUT/'download-receipt.json').read_text())
    if expected['exit_code'] or post['exit_code'] or downloaded['exit_code']:raise RuntimeError('Collection, retirement or transport was not verified')
    archive=OUT/'evidence.tar.gz';h=hashlib.sha256()
    with archive.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    if h.hexdigest()!=expected['archive_sha256'] or h.hexdigest()!=post['archive_sha256'] or h.hexdigest()!=downloaded['archive_sha256'] or archive.stat().st_size!=expected['archive_bytes']:
        raise RuntimeError('Downloaded immutable archive changed')
    seen=set();total=0
    with tarfile.open(archive,'r|gz') as tf:
        for member in tf:
            name=Path(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or member.name in seen or member.name not in expected['files']:
                raise RuntimeError('Unexpected archive member: '+member.name)
            h=hashlib.sha256();size=0
            with tf.extractfile(member) as handle:
                for block in iter(lambda:handle.read(1024*1024),b''):size+=len(block);h.update(block)
            if size!=member.size or h.hexdigest()!=expected['files'][member.name]:raise RuntimeError('Archived member changed: '+member.name)
            seen.add(member.name);total+=size
    if seen!=set(expected['files']) or len(seen)!=expected['files_verified']:raise RuntimeError('Archived coverage differs')
    proof.update(exit_code=0,members_verified=len(seen),uncompressed_bytes=total,
                 archive_sha256=expected['archive_sha256'],archive_bytes=expected['archive_bytes'])
except BaseException as error:proof['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    proof['ended_ns']=time.time_ns()
    with (OUT/'members-verification.json').open('x') as handle:handle.write(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof));raise SystemExit(proof['exit_code'])
