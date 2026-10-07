#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare C byte-BPE heap with a separate serial merge reference; metadata only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import regex


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True); p.add_argument('--executable',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args(); root=Path(__file__).resolve().parents[1]
    if Path(args.output).exists():
        raise SystemExit('Tokenizer evidence already exists; choose a new output path')
    expected=json.loads((root/'config/glm53-test-targets.json').read_text())['functional']['catalog']
    fd=os.open(args.model,os.O_RDONLY|os.O_NOFOLLOW|os.O_NOATIME)
    before=os.fstat(fd)
    try: raw=os.pread(fd,expected['bytes_read'],0)
    finally: os.close(fd)
    assert len(raw)==expected['bytes_read'] and hashlib.sha256(raw).hexdigest()==expected['sha256']
    pos=0
    def unpack(fmt):
        nonlocal pos
        val=struct.unpack_from('<'+fmt,raw,pos); pos+=struct.calcsize('<'+fmt)
        return val[0] if len(val)==1 else val
    def string():
        nonlocal pos
        n=unpack('Q'); s=raw[pos:pos+n].decode(); pos+=n; return s
    def value(kind):
        if kind==8: return string()
        if kind==9:
            elem,n=unpack('IQ'); return [value(elem) for _ in range(n)]
        return unpack({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[kind])
    magic,version,nt,nm=unpack('4sIQQ'); assert (magic,version)==(b'GGUF',3)
    meta={}
    for _ in range(nm):
        name=string(); kind=unpack('I'); meta[name]=value(kind)
    vocab={s:i for i,s in enumerate(meta['tokenizer.ggml.tokens'])}
    ranks={tuple(s.split(' ')):i for i,s in enumerate(meta['tokenizer.ggml.merges'])}
    assert all(len(k)==2 for k in ranks)
    kept=list(range(33,127))+list(range(161,173))+list(range(174,256))
    missing=[b for b in range(256) if b not in kept]
    alphabet=dict(zip(kept+missing,[chr(b) for b in kept]+[chr(256+i) for i in range(len(missing))]))
    pattern=regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    specials=sorted((s for i,s in enumerate(meta['tokenizer.ggml.tokens']) if meta['tokenizer.ggml.token_type'][i] in (3,4)),key=len,reverse=True)
    def ordinary(text):
        result=[]
        pieces=pattern.findall(text); assert ''.join(pieces)==text
        for piece in pieces:
            symbols=[alphabet[b] for b in piece.encode()]
            while len(symbols)>1:
                eligible=[(ranks[a,b],i) for i,(a,b) in enumerate(zip(symbols,symbols[1:])) if (a,b) in ranks]
                if not eligible: break
                _,i=min(eligible); symbols[i:i+2]=[symbols[i]+symbols[i+1]]
            result += [vocab[s] for s in symbols]
        return result
    def reference(text, special):
        if not special: return ordinary(text)
        out=[]; start=pos=0
        while pos<len(text):
            match=next((s for s in specials if text.startswith(s,pos)),None)
            if match:
                out+=ordinary(text[start:pos])+[vocab[match]]; pos+=len(match); start=pos
            else: pos+=1
        return out+ordinary(text[start:])
    samples=['','Ciao, quanto fa 2 + 2?', 'Hello world!', "I'm I'LL can't we've 'ſ 'K", '123456789 १२३४५६ Ⅲ² ١٢٣٤',
             '  a\r\n\t b  ', '汉语 العربية русский 日本語 한국어', '🙂👩‍💻 e\u0301 \u200d \u00a0\u0085\u2028',
             'def f(x):\n    return x ** 2\n', 'a'*2048, '<|user|>literal<|assistant|>',
             '[gMASK]<sop><|user|>\nCiao<|assistant|>\n']
    samples+=specials
    journal=[]
    for text in samples:
        for special in (False,True):
            command=[args.executable,args.model]+(['--special'] if special else [])+[text]
            r=subprocess.run(command,capture_output=True,text=True,timeout=60)
            case=dict(text=text,special=special,exit_code=r.returncode,stderr=r.stderr)
            journal.append(case)
            if r.returncode==0:
                data=json.loads(r.stdout); case.update(data)
                case['reference_tokens']=reference(text,special)
                case['pass']=data['tokens']==case['reference_tokens'] and bytes.fromhex(data['decoded_hex'])==text.encode()
            else: case['pass']=False
            Path(args.output).write_text(json.dumps(dict(cases=journal),ensure_ascii=True,indent=2)+'\n')
            assert case['pass'],case
    after=os.stat(args.model)
    fields=['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_atime_ns']
    assert all(getattr(before,f)==getattr(after,f) for f in fields)
    result=dict(schema='synapse-lie.glm53-tokenizer-check.v1',passed=len(journal),cases=journal,
        model=str(Path(args.model)),model_identity={f:getattr(after,f) for f in fields},catalog_sha256=hashlib.sha256(raw).hexdigest(),
        bytes_read=expected['bytes_read'],payload_access=False,model_forward=False,regex_version=regex.__version__,
        executable_sha256=hashlib.sha256(Path(args.executable).read_bytes()).hexdigest())
    Path(args.output).write_text(json.dumps(result,ensure_ascii=True,indent=2)+'\n')
    print(f'{len(journal)} original-vocabulary serial-reference and roundtrip cases pass; no model forward')

if __name__=='__main__': main()
