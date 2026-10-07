#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic byte-BPE fixture; no model forward or original tensor access."""
import json
from pathlib import Path
import random
import struct
import subprocess
import sys


def string(s):
    b=s.encode('utf-8'); return struct.pack('<Q',len(b))+b


def alphabet():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
    cs=bs.copy()
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256+len(cs)-188)
    return dict(zip(bs,map(chr,cs)))


def fixture(tokens,types,merges):
    entries=[('tokenizer.ggml.model',8,string('gpt2')),
             ('tokenizer.ggml.pre',8,string('glm4')),
             ('tokenizer.ggml.tokens',9,struct.pack('<IQ',8,len(tokens))+b''.join(map(string,tokens))),
             ('tokenizer.ggml.token_type',9,struct.pack('<IQ',5,len(types))+struct.pack('<'+'i'*len(types),*types)),
             ('tokenizer.ggml.merges',9,struct.pack('<IQ',8,len(merges))+b''.join(map(string,merges)))]
    b=bytearray(struct.pack('<4sIQQ',b'GGUF',3,1,len(entries)))
    for name,kind,val in entries: b+=string(name)+struct.pack('<I',kind)+val
    b+=string('fixture')+struct.pack('<IQIQ',1,1,0,0)
    b+=bytes((-len(b))%32)+bytes(4)
    return b


def main():
    cli, unit, directory=map(Path,sys.argv[1:])
    directory.mkdir(parents=True,exist_ok=True)
    abc=alphabet(); tokens=[abc[b] for b in range(256)]+['ab','abc','<stop>']
    types=[1]*258+[3]; merges=['a b','ab c']; path=directory/'tokenizer.gguf'
    path.write_bytes(fixture(tokens,types,merges))
    subprocess.run([str(unit.resolve()),str(path.resolve())],check=True)
    journal=[]
    for name,tok,typ,mrg in [('duplicate-token',tokens+['a'],types+[1],merges),
             ('missing-byte',tokens[:42]+['xx']+tokens[43:],types,merges),
             ('bad-alphabet',tokens[:42]+['汉']+tokens[43:],types,merges),
             ('duplicate-merge',tokens,types,merges+['a b']),
             ('missing-result',tokens,types,merges+['b c']),
             ('malformed-merge',tokens,types,['a  b']),
             ('unsupported-type',tokens,[2]+types[1:],merges)]:
        bad=directory/(name+'.gguf'); bad.write_bytes(fixture(tok,typ,mrg))
        r=subprocess.run([str(cli.resolve()),str(bad),'a'],capture_output=True,text=True)
        journal.append(dict(case=name,exit_code=r.returncode,stderr=r.stderr))
        assert r.returncode!=0,(name,r.stdout)
    samples=['', 'abc abab abbc', "I'm I'LL can't 's", '123456789', '  a\r\n\t b  ',
             'Ciao, perché? 汉语 العربية १२३۴۵۶ 🙂 e\u0301', '<stop>', '\x01\x7f\u0085\u00a0\u2028']
    rng=random.Random(53)
    samples += [''.join(rng.choice('abcd 123\n!?') for _ in range(100)) for _ in range(20)]
    for text in samples:
        r=subprocess.run([str(cli.resolve()),str(path),text],capture_output=True,text=True)
        assert r.returncode==0,(text,r.stderr)
        data=json.loads(r.stdout)
        assert bytes.fromhex(data['decoded_hex'])==text.encode(),(text,data)
        journal.append(dict(case='roundtrip',text=text,exit_code=r.returncode,tokens=data['tokens']))
    (directory/'results.json').write_text(json.dumps(journal,ensure_ascii=True,indent=2)+'\n')
    print(f'{len(journal)} tokenizer fixture cases pass')

if __name__=='__main__': main()
