# SPDX-License-Identifier: MIT
"""Independent saved-output review; no compiler, GPU, or inference invocation."""
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
S=H/'attempt6'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    result=json.loads((S/'verification.json').read_bytes())
    assert result['passed'] and result['CPU_only']
    assert result['source_sha256']==sha(H/'check.py')==sha(S/'check-source.py.exact')
    for path,want in result['source_sha256_map'].items():
        assert sha(ROOT/path)==want,path
    commands=[json.loads(line)for line in(S/'commands.jsonl').read_text().splitlines()]
    assert len(commands)==30
    outputs=[]
    for row in commands:
        match=[p for p in S.glob('*.stdout')if sha(p)==row['stdout_sha256']]
        errors=[p for p in S.glob('*.stderr')if sha(p)==row['stderr_sha256']]
        assert match and errors
        expected=row['expected_exit'];actual=row['actual_exit_code']
        assert actual==expected if expected is not None else actual!=0
        outputs.append(actual)
    assert outputs.count(0)==28 and outputs.count(1)==2
    transport=[]
    for language in ('c','cpp'):
        for hint in (0,1):
            for mode in ('normal','san'):
                path=S/(f'{language}-{hint}-{mode}-execute.stdout')
                value=json.loads(path.read_bytes())
                assert value==dict(passed=True,hint_mode=hint,scale_bit_checks=262144,
                    code_word_checks=2097152,alignments=4,all_65536_scale_patterns=True,model_forward=False)
                transport.append(value)
    entries=[]
    for mode in ('normal','san'):
        value=json.loads((S/f'entry-{mode}-execute.stdout').read_bytes())
        assert value==dict(GPU_used=False,actual_3arg_launches=2,pre_enqueue_refusals=40,sticky_error=True)
        entries.append(value)
    raw_outputs={}
    functions={}
    for hint in (0,1):
        for suffix in ('.ll','.s'):
            p=S/(f'sentinel-{hint}'+suffix);raw_outputs[p.name]=sha(p)
        text=(S/f'sentinel-{hint}.s').read_text()
        functions[hint]={}
        for name in ('lie_q8_hint_code_probe','lie_q8_hint_scale_probe','lie_q8_hint_input_probe'):
            begin=text.index('\n'+name+':')+1
            end=re.search(r'(?m)^\.Lfunc_end\d+:',text[begin:]);assert end
            body=text[begin:begin+end.end()]
            functions[hint][name]=body
            loads=[line for line in body.splitlines()if re.search(r'\b(?:global|flat|buffer)_load_',line)]
            assert len(loads)==1
            wanted=hint==1 and name!='lie_q8_hint_input_probe'
            assert all(('slc'in line and'dlc'in line)==wanted for line in loads)
    assert functions[0]['lie_q8_hint_input_probe']==functions[1]['lie_q8_hint_input_probe']
    thermal=json.loads((H/'attempt6-thermal/result.json').read_bytes())
    assert thermal['child_exit_code']==thermal['exit_code']==0
    assert max(thermal['peak_c'].values())<98
    failures=[]
    for scope in (H,H/'attempt2',H/'attempt3',H/'attempt4'):
        rows=[json.loads(line)for line in(scope/'commands.jsonl').read_text().splitlines()]
        row=rows[-1];assert row['actual_exit_code']!=0 and row['expected_exit']==0
        failures.append(dict(scope=str(scope.relative_to(H))or'.',actual_exit_code=row['actual_exit_code'],
            commands_sha256=sha(scope/'commands.jsonl'),source_sha256=sha(scope/'check-source.py.exact')))
    out=dict(passed=True,saved_output_only=True,verification_sha256=sha(S/'verification.json'),
        actual_commands=len(commands),actual_transport_executions=len(transport),
        scale_bit_checks=sum(v['scale_bit_checks']for v in transport),
        code_word_checks=sum(v['code_word_checks']for v in transport),
        actual_entry_executions=len(entries),host_recorded_launches=sum(v['actual_3arg_launches']for v in entries),
        pre_enqueue_refusals=sum(v['pre_enqueue_refusals']for v in entries),
        complete_local_sentinel_output_sha256=raw_outputs,original_failures=failures,
        peak_local_c=max(thermal['peak_c'].values()),actual_HIP_kernel_compiled=False,
        numerical_GPU_parity=False,performance_measured=False,new_GPU_scope=False,
        Mini_unchanged=True,future_grant=False)
    with(H/'review.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
