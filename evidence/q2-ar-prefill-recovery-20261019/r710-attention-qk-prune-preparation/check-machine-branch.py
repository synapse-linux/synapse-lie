# SPDX-License-Identifier: MIT
"""Bind the actual conditional region; CPU/static scope, not dynamic counters."""
import hashlib
import json
import re
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def check(text):
    instructions=[]
    for line in text.splitlines():
        match=re.match(r'\s*([a-z][a-z0-9_]*)(.*?)// ([0-9A-Fa-f]+): ([0-9A-Fa-f]{8})(.*)',line)
        if match:
            name,args,address,word,tail=match.groups()
            instructions.append(dict(name=name,args=args.strip(),address=int(address,16),word=int(word,16),tail=tail))
    assert instructions and all(x['address']<y['address']for x,y in zip(instructions,instructions[1:]))
    assert not any(x['name'].startswith('scratch_')for x in instructions)
    assert sum(x['name']=='s_barrier'for x in instructions)==7
    wmma=[x for x in instructions if x['name'].startswith('v_wmma_')];assert len(wmma)==14
    stores=[x for x in instructions if x['address']>wmma[7]['address']and x['name'].startswith('ds_store')]
    assert stores
    gates=[]
    for x in instructions:
        if x['name']!='s_cbranch_execz':continue
        immediate=int(x['args']);assert 0<=immediate<65536
        assert immediate==x['word']&65535
        signed=immediate if immediate<32768 else immediate-65536
        target=x['address']+4+signed*4
        if x['address']<wmma[0]['address']and wmma[7]['address']<target<=stores[0]['address']:
            skipped=[q for q in instructions if x['address']<q['address']<target]
            assert [q for q in skipped if q['name'].startswith('v_wmma_')]==wmma[:8]
            assert not any(q['name'].startswith('ds_store')or q['name']=='s_barrier'for q in skipped)
            assert sum(q['name']=='ds_load_b128'for q in skipped)==16
            gates.append(dict(branch_address=x['address'],target_address=target,encoded_relative_dwords=signed,
                QK_WMMA_sites_skipped=8,K_fragment_LDS128_sites_skipped=16,
                PV_WMMA_sites_outside_gate=6,score_stores_after_gate=True,barriers_inside_gate=0))
    assert len(gates)==1
    return gates[0]

proof={};rejected=[]
for phase in ('early','late'):
    path=H/(phase+'-prune-ISA.txt');text=path.read_text();gate=check(text)
    lines=text.splitlines(keepends=True);wmma=[i for i,s in enumerate(lines)if 'v_wmma_'in s]
    barriers=[i for i,s in enumerate(lines)if re.match(r'\s*s_barrier\s+//',s)]
    branch=next(i for i,s in enumerate(lines)if f"// {gate['branch_address']:012X}:"in s)
    mutants=[]
    for i in wmma+barriers:
        altered=lines.copy();altered[i]=altered[i].replace('v_wmma_','v_wrong_',1).replace('s_barrier','s_nop',1)
        mutants.append(('removed-matrix-or-barrier-'+str(i),''.join(altered)))
    altered=lines.copy();altered[branch]=altered[branch].replace('s_cbranch_execz','s_branch',1)
    mutants.append(('unconditional-score-skip',''.join(altered)))
    altered=lines.copy();altered[branch]=re.sub(r'(s_cbranch_execz\s+)\d+',r'\g<1>0',altered[branch])
    mutants.append(('wrong-encoded-displacement',''.join(altered)))
    altered=lines.copy();altered[branch]=altered[branch].replace('s_cbranch_execz','scratch_load_b32',1)
    mutants.append(('private-memory-regression',''.join(altered)))
    for label,bad in mutants:
        try:check(bad)
        except (AssertionError,ValueError):rejected.append(phase+':'+label)
        else:raise AssertionError('Machine defect accepted: '+label)
    proof[phase]=dict(assembly_sha256=sha(path),gate=gate)
assert len(rejected)==48
record=dict(passed=True,GPU_used=False,actual_machine_conditional_region_checked=True,
    phases=proof,negative_machine_controls=len(rejected),rejected_controls=rejected,
    no_dynamic_WMMA_count_or_speed_claim=True,source_sha256=sha(Path(__file__)))
(H/'machine-branch-proof.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,phases=proof,negative_controls=len(rejected))))
