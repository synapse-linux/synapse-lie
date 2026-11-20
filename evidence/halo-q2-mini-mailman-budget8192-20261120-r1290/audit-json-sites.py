# SPDX-License-Identifier: MIT
"""Locate malformed JSON decisions in the original physical stream. Run only on saved data."""
import bisect
import ctypes as C
import functools
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
e=here.parent
s=here/here.name
docs=e.parent/'docs/development/validation'
sys.path.insert(0,str(e/'mini-regex-repeated-passages-20261119-r1256'))
from history import P, accept, adjust, breakers, create, destroy, ns, prepare, read, sha

original=read(docs/'mini-mailman-budget-r1290-2026-11-21.json')
assert sha(s/'strong-closure.json')==original['budget8192']['receipts']['strong_sha256']
checks=read(s/'strong-closure.json')['artifact_hashes']
def checked(p):
    assert sha(p)==checks[str(p.relative_to(s))]
    return read(p)

p=checked(s/'plan.json')
policy=p['expected_dry_defaults']
assert policy==dict(allowed_length=11,base=1.75,multiplier=5.359375,penalty_last_n=64,sequence_breakers=[':','*','"'])
audit=runpy.run_path(str(here/'audit-budget.py'))
t=next((s/'q2/benchmark/jobs').glob('*/*__*/agent/trajectory.json'))
steps=[step for step in checked(t)['steps'] if step['source']=='agent']
turns=audit['turns'](here,'mailman',original['budget8192']['receipt_sha256'],len(steps))
helper=e/'mini-native-capture-audit-20261112-r919'
decoder,catalog=helper/'token-decode-utf8',helper/'original-catalog.bin'
assert sha(decoder)==original['physical_decoder_sha256'] and sha(catalog)==original['physical_token_catalog_sha256']
tests=[]
format_counts={'explicit_json_requests':0,'requests_with_only_messages_and_model':0}
for f,w,verified in turns:
    request=checked(f.with_name(f.name.replace('.0.witness.json','.request.json')))
    format_counts['requests_with_only_messages_and_model']+=set(request)=={'messages','model'}
    fmt=request.get('response_format') or {}
    format_counts['explicit_json_requests']+=fmt.get('type') in ('json_schema','json_object')
    assert request['messages'][0]['role']=='user' and 'json' in request['messages'][0]['content'].lower()
assert format_counts=={'explicit_json_requests':0,'requests_with_only_messages_and_model':25}
for rejection in original['physical_rejections']:
    turn=rejection['turn']
    step=steps[turn-1]
    assert audit['helpers']['response_evidence'](step,audit['parser'])['native_parser_rejection_recorded']
    f,w,verified=turns[turn-1]
    of=f.with_name(f.name.replace('witness','output'));pf=f.with_name(f.name.replace('witness','prompt'))
    ids=verified(of);prompt=verified(pf)
    assert len(ids)==w['output_tokens'] and len(prompt)==w['prompt_tokens']
    assert sha(of)==rejection['verified_physical_output_sha256'] and not w['forced_reasoning_tokens']
    content=step['message'].encode();lines=content.splitlines(keepends=True)
    assert hashlib.sha256(content).hexdigest()==rejection['visible_content_sha256']
    def line_begin(n):return sum(map(len,lines[:n-1]))
    if turn==6:
        assert lines[4].strip().endswith(lines[5].strip()) and lines[5].strip().startswith(b'5.')
        spans=[('duplicate-field-tail',line_begin(6),line_begin(7))]
        hypothetical=b''.join(lines[:5]+lines[6:])
        edits=['remove duplicated line 6']
    elif turn==8:
        assert lines[2].strip()==lines[3].strip()==b'{'
        assert lines[5].rstrip().endswith(b'"') and lines[6].strip().startswith(b'"commands"')
        spans=[('duplicate-object-opener',line_begin(4),line_begin(5)),('absent-member-comma',
            line_begin(6)+len(lines[5].rstrip())-1,line_begin(7)+lines[6].index(b'"')+1)]
        rest=b''.join(lines[:3]+lines[4:])
        try:json.loads(rest)
        except json.JSONDecodeError as error:assert error.msg=="Expecting ',' delimiter"
        else:raise ValueError('Unexpected single-edit result')
        hypothetical=b''.join(lines[:3]+lines[4:5]+[lines[5].rstrip()+b',\n']+lines[6:])
        edits=['remove duplicated object opener at line 4','insert missing member separator after line 6']
    else:raise ValueError('Unexpected response')
    parsed=json.loads(hypothetical)
    assert isinstance(parsed,dict) and isinstance(parsed['commands'],list)
    # This JSON is only a local syntax check. Its commands are never submitted.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        @functools.lru_cache(None)
        def raw_prefix(n):
            if not n:return b''
            dest=root/f'prefix-{n}'
            inp=root/f'{n}.json';inp.write_text(json.dumps(ids[:n]))
            subprocess.run([decoder,catalog,str(p['model_assets']['qwen']['stat']['bytes']),inp,dest],check=True,capture_output=True)
            return dest.with_suffix('.raw').read_bytes()
        full=raw_prefix(len(ids));assert full.endswith(content) and full[:-len(content)].endswith(b'</think>')
        shift=len(full)-len(content)
        def offset(n):return len(raw_prefix(n))
        out=[]
        for name,begin,end in spans:
            idx=bisect.bisect_right(range(len(ids)+1),shift+begin,key=offset)-1
            stop=bisect.bisect_left(range(len(ids)+1),shift+end,key=offset)
            assert 0<=idx<stop<=len(ids) and offset(idx)<=shift+begin<offset(idx+1) and offset(stop-1)<shift+end<=offset(stop)
            cases=[]
            for mult,onset in [(5.359375,11),(1.0,8)]:
                opt=ns['opts'](mult=mult,allowed=onset,window=64)
                draws=[]
                for pos in range(idx,stop):
                    hist=(prompt+ids[:pos])[-64:];tokens=sorted(set(hist)|{ids[pos]})
                    size=len(tokens);snap=ns['u32'](hist);ptr=P()
                    assert create(C.byref(opt),248320,breakers,len(breakers),16*1024*1024,C.byref(ptr))==0
                    try:
                        assert accept(ptr,snap,len(hist))==0
                        prepare(ptr)
                        actual=[adjust(ptr,token,0) for token in tokens]
                    finally:destroy(ptr)
                    expected=(ns['F']*size)()
                    assert ns['ref_dry']((ns['F']*size)(),size,ns['u32'](tokens),snap,len(hist),C.byref(opt),breakers,len(breakers),expected)==0
                    assert actual==list(expected)
                    draws.append(dict(output_position_one_based=pos+1,emitted=ids[pos],
                        emitted_deduction=-actual[tokens.index(ids[pos])],affected_options=sum(x!=0 for x in actual)))
                cases.append(dict(allowed_length=onset,multiplier=mult,draws=draws))
            out.append(dict(site=name,first_visible_byte_zero_based=begin,last_visible_byte_exclusive=end,policies=cases))
        tests.append(dict(turn=turn,witness_sha256=sha(f),prompt_sha256=sha(pf),output_sha256=sha(of),
            parser_received_sha256=rejection['visible_content_sha256'],local_syntax_edits=edits,
            offline_json_structure_keys=sorted(parsed.keys()),offline_command_count=len(parsed['commands']),sites=out))
report=dict(task='mailman',source_plan_sha256=sha(s/'plan.json'),strong_sha256=sha(s/'strong-closure.json'),
    method='Exact model token offsets from the original GGUF catalog. At each reported position all possible DRY continuations are in the last 64 tokens. The runtime incremental and independent implementations agreed on all of them.',
    request_format_counts=format_counts,production_or_Harbor_changes=False,commands_executed_from_hypothetical_edits=0,model_forwards=0,original_attempts_added=0,tests=tests)
destination=docs/'mini-mailman-json-decisions-r1290-2026-11-21.json'
report['analysis_sha256']=sha(Path(__file__))
destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for test in tests:
    for item in test['sites']:
        print(test['turn'],item['site'],[(c['allowed_length'],len(c['draws']),sum(r['affected_options']>0 for r in c['draws']),max(r['emitted_deduction'] for r in c['draws'])) for c in item['policies']])
