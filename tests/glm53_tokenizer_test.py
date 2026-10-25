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


def fixture(tokens,types,merges,pre='glm4',include_types=True,extra_metadata=(),metadata_only=False):
    entries=[('tokenizer.ggml.model',8,string('gpt2')),
             ('tokenizer.ggml.pre',8,string(pre)),
             ('tokenizer.ggml.tokens',9,struct.pack('<IQ',8,len(tokens))+b''.join(map(string,tokens))),
             ('tokenizer.ggml.merges',9,struct.pack('<IQ',8,len(merges))+b''.join(map(string,merges)))]
    if include_types:
        entries.append(('tokenizer.ggml.token_type',9,struct.pack('<IQ',5,len(types))+struct.pack('<'+'i'*len(types),*types)))
    entries.extend(extra_metadata)
    b=bytearray(struct.pack('<4sIQQ',b'GGUF',3,0 if metadata_only else 1,len(entries)))
    for name,kind,val in entries: b+=string(name)+struct.pack('<I',kind)+val
    if not metadata_only:
        b+=string('fixture')+struct.pack('<IQIQ',1,1,0,0)
    b+=bytes((-len(b))%32)
    if not metadata_only:
        b+=bytes(4)
    return b


def main():
    cli, unit, directory=map(Path,sys.argv[1:])
    directory.mkdir(parents=True,exist_ok=True)
    abc=alphabet(); tokens=[abc[b] for b in range(256)]+['ab','abc','<stop>','<frame>','<unused>']
    types=[1]*258+[3,4,5]; merges=['a b','ab c']; path=directory/'tokenizer.gguf'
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
    input_file=directory/'input.txt'
    for text in ('abc abab abbc', '<stop> abc <stop>'):
        input_file.write_text(text)
        for special in (False,True):
            args=[str(cli.resolve()),str(path)] + (['--special'] if special else [])
            positional=subprocess.run(args+[text],capture_output=True,text=True,check=True)
            from_file=subprocess.run(args+['--file',str(input_file)],capture_output=True,text=True,check=True)
            assert json.loads(from_file.stdout)==json.loads(positional.stdout)
            journal.append(dict(case='file-equals-positional',special=special,exit_code=from_file.returncode))
    long_text=('In district 12, team 3 reviews plans.\n'*5000)
    assert len(long_text)>128*1024
    input_file.write_text(long_text)
    result=subprocess.run([str(cli.resolve()),str(path),'--file',str(input_file)],
                          capture_output=True,text=True,timeout=30,check=True)
    data=json.loads(result.stdout)
    assert bytes.fromhex(data['decoded_hex'])==long_text.encode()
    journal.append(dict(case='file-beyond-argv-limit',input_bytes=len(long_text),
                        tokens=len(data['tokens']),exit_code=result.returncode))
    larger_text=long_text*9
    assert 1024*1024<len(larger_text)<2*1024*1024
    input_file.write_text(larger_text)
    result=subprocess.run([str(cli.resolve()),str(path),'--file',str(input_file)],
                          capture_output=True,text=True,timeout=60,check=True)
    data=json.loads(result.stdout)
    assert bytes.fromhex(data['decoded_hex'])==larger_text.encode()
    journal.append(dict(case='file-beyond-old-1mib-limit',input_bytes=len(larger_text),
                        tokens=len(data['tokens']),exit_code=result.returncode))
    alias=directory/'input-link.txt'
    if alias.is_symlink(): alias.unlink()
    elif alias.exists(): raise AssertionError('Unexpected non-symlink fixture path')
    alias.symlink_to(input_file)
    result=subprocess.run([str(cli.resolve()),str(path),'--file',str(alias)],
                          capture_output=True,text=True)
    assert result.returncode!=0 and not result.stdout
    journal.append(dict(case='symlink-rejected',exit_code=result.returncode))
    input_file.write_bytes(b'a'*(8*1024*1024+1))
    result=subprocess.run([str(cli.resolve()),str(path),'--file',str(input_file)],
                          capture_output=True,text=True)
    assert result.returncode!=0 and 'exceeds 8 MiB' in result.stderr and not result.stdout
    journal.append(dict(case='oversize-rejected',exit_code=result.returncode))
    (directory/'results.json').write_text(json.dumps(journal,ensure_ascii=True,indent=2)+'\n')
    print(f'{len(journal)} tokenizer fixture cases pass')

if __name__=='__main__': main()
