# SPDX-License-Identifier: MIT
"""Replay retained model traces and reject miswired diagnostic candidates.

Renamed rows below are CPU mutation fixtures, not actual new GPU launches.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def run(root,small,large,output):
    spec=importlib.util.spec_from_file_location('oracle',root/'tools/qualification/indexer-word-model-trace.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    output.mkdir(parents=True,exist_ok=False);proofs=[];rejected=0
    def reject(call):
        nonlocal rejected
        try:call()
        except(ValueError,AssertionError,KeyError,TypeError):rejected+=1
        else:raise AssertionError('Wrong model trace or wiring was accepted')
    references={}
    for path,depth,tg in((small,8192,4),(large,262144,1)):
        rows=m.load(path);baseline=m.check(rows,depth,tg,False)
        ref=m.reference(baseline);references[str(depth)]=ref
        synthetic=list(rows);native=[];last_prefix=None;prefill=0
        # Find the final prefill interval in actual device timestamp order.
        order=sorted(range(len(rows)),key=lambda i:(int(rows[i]['Start_Timestamp']),int(rows[i]['End_Timestamp'])))
        for i in order:
            row=rows[i]
            if row['Kernel_Name'].startswith(m.EMBED):
                if int(row['Grid_Size_X'])==524288:prefill+=1;last_prefix=prefill
                else:last_prefix=None
            if last_prefix==depth//2048 and row['Kernel_Name']==m.NATIVE:native.append(i)
        assert len(native)==48
        if depth==262144:
            for j in range(3,48,4):
                i=native[j];synthetic[i]={**rows[i],'Kernel_Name':m.WORD}
        candidate=m.check(synthetic,depth,tg,True)
        assert m.check_reference(candidate,ref)
        pair=m.compare(baseline,candidate);assert pair['passed']
        # Every candidate point must remain bound to the original selected work.
        wrong_ref=json.loads(json.dumps(ref));wrong_ref['chunks'][-1]['mark_calls']-=1
        reject(lambda:m.check_reference(candidate,wrong_ref))
        reject(lambda:m.check([],depth,tg,False))
        reject(lambda:m.check_reference(m.check(rows[:-1],depth,tg,False),ref))
        reject(lambda:m.check(rows+[rows[0]],depth,tg,False))
        changed=list(rows);changed[0]={**rows[0],'End_Timestamp':rows[0]['Start_Timestamp']}
        reject(lambda:m.check(changed,depth,tg,False))
        score=next(i for i,row in enumerate(rows)if row['Kernel_Name']==m.SCORER)
        for key,value in [('Kernel_Name',m.SCORER.replace('Carry4','Carry8')),
                          ('Grid_Size_X','65536'),('Workgroup_Size_X','128')]:
            changed=list(rows);changed[score]={**rows[score],key:value}
            reject(lambda:m.check(changed,depth,tg,False))
        # Word work in an unqualified context/earlier subcall or in control.
        changed=list(rows);changed[native[0]]={**rows[native[0]],'Kernel_Name':m.WORD}
        reject(lambda:m.check(changed,depth,tg,True))
        reject(lambda:m.check(changed,depth,tg,False))
        decode=next(i for i,row in enumerate(rows)if row['Kernel_Name']==m.NATIVE and int(row['Grid_Size_X'])==256)
        changed=list(synthetic);changed[decode]={**rows[decode],'Kernel_Name':m.WORD}
        reject(lambda:m.check(changed,depth,tg,True))
        if depth==262144:
            reject(lambda:m.check(rows,depth,tg,True))
            changed=list(synthetic);changed[native[3]]={**rows[native[3]],'Kernel_Name':m.NATIVE}
            reject(lambda:m.check(changed,depth,tg,True))
            changed=list(synthetic);changed[native[3]]={**synthetic[native[3]],'Grid_Size_Y':'2'}
            reject(lambda:m.check(changed,depth,tg,True))
        proofs.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            depth=depth,tg=tg,actual_saved_rows=len(rows),actual_saved_word_calls=baseline['word_calls'],
            synthetic_candidate_word_calls=candidate['word_calls'],
            original_selected_work_reference=True,mutations_are_CPU_fixtures_not_GPU_evidence=True))
    (output/'reference-census.json').write_text(json.dumps(references,indent=2)+'\n')
    result=dict(passed=True,retained_traces=proofs,negative_controls=rejected,
        source_sha256=hashlib.sha256((root/'tools/qualification/indexer-word-model-trace.py').read_bytes()).hexdigest(),
        CPU_only=True,new_GPU_launch_verified=False,performance_assessed=False,future_grant=False)
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--small',type=Path,required=True)
    ap.add_argument('--large',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();run(a.root.resolve(),a.small.resolve(),a.large.resolve(),a.output.resolve())
