# SPDX-License-Identifier: MIT
"""Replay the exact retired task and real C17 cancellation/fault contracts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
R=H.parents[1]
sys.path.insert(0,str(R/'tools/qualification'))
from mini_executor_outcomes import classify


def pin(path):
    raw=path.read_bytes()
    return dict(path=str(path.relative_to(R)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def main():
    assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    read=lambda p:json.loads(p.read_bytes())
    root=H/H.name
    verification=read(H/'collection-verification.json')
    assert verification['passed'] and verification['external_passed'] and verification['artifact_hashes_verified']==308
    assert verification['original_operational_passed'] is False and verification['original_review_passed'] is False
    session=read(root/'q2/session.json')
    native=session['task_results'][0]
    assert len(session['task_results'])==1 and native['task']=='break-filter-js-from-html'
    before_path=root/'q2/break-filter-js-from-html-before.json'
    after_path=root/'q2/break-filter-js-from-html-after.json'
    before,after=read(before_path),read(after_path)
    original_hashes=[pin(p) for p in (H/'task-summary.json',root/'strong-closure.json',root/'release.json')]
    decision=classify(before,after,native)
    assert decision['classification']=='one_decode_cancellation_at_native_agent_timeout'
    assert decision['original_failed_calls']==dict(prefill=0,decode=1)
    assert decision['native_exception_type']=='AgentTimeoutError' and decision['native_passed'] is False
    receipt_path=R/('evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/'
        'lie-q8-weight-hint-normal-build-20261108-r886/workspace/build/build-receipt.json')
    receipt=read(receipt_path)
    workspace=receipt_path.parent.parent
    sources=['src/inference.c','src/sequence_policy.c','src/throughput.c',
        'src/core_decode_dispatch.c','src/core_decode.c','src/core_decode_validate.c',
        'src/core_decode_publish.c','src/core_retire.c']
    for name in sources:
        assert pin(workspace/name)['sha256']==receipt['source_sha256'][name]
    build=H/'native-timeout-C17-build';build.mkdir(exist_ok=False)
    commands=[];outputs=[]
    for mode,sanitizers in (('normal',[]),('sanitized',['-fsanitize=address,undefined','-fno-omit-frame-pointer'])):
        exe=build/('contract-'+mode)
        argv=['clang','-std=c17','-D_GNU_SOURCE','-O1','-g','-UNDEBUG',
              '-ffunction-sections','-fdata-sections','-I'+str(workspace/'include'),
              '-I'+str(workspace/'src'),*sanitizers,
              str(H/'inference-cancellation-contract.c'),str(workspace/'src/inference.c'),
              str(workspace/'src/sequence_policy.c'),str(workspace/'src/throughput.c'),
              '-Wl,--gc-sections','-lm','-o',str(exe)]
        for label,args in ((mode+'-compile',argv),(mode+'-run',[str(exe)])):
            result=subprocess.run(args,cwd=R,capture_output=True,text=True,timeout=120)
            row=dict(name=label,argv=args,actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
            (build/(label+'.json')).write_text(json.dumps(row,indent=2)+'\n');commands.append(row)
            assert result.returncode==0,(label,result.returncode,result.stderr[-2500:])
            if label.endswith('-run'):
                observed=[json.loads(line) for line in result.stdout.splitlines()]
                assert len(observed)==7 and all(x['NOT_INFERENCE'] for x in observed)
                outputs.append(observed)
    assert outputs[0]==outputs[1]
    assert all(x['aggregate_backend_failed'] for x in outputs[0] if 'fault' in x['case'] or 'invalid' in x['case'])
    assert all(x['aggregate_ok'] and x['row_cancelled'] and x['failed_calls']==1
               for x in outputs[0] if x['case'] in ('AR_cancelled','MTP_cancelled'))
    assert original_hashes==[pin(p) for p in (H/'task-summary.json',root/'strong-closure.json',root/'release.json')]
    out=dict(passed=True,source=pin(Path(__file__)),policy=pin(R/'tools/qualification/mini_executor_outcomes.py'),
        policy_controls=pin(R/'tools/qualification/test-mini-executor-outcomes.py'),
        actual_saved_before=pin(before_path),actual_saved_after=pin(after_path),
        original_collection=pin(H/'collection-verification.json'),original_failed_receipts=original_hashes,
        original_failed_receipts_unchanged=True,posthoc_decision=decision,
        qualified_source_pins=[pin(workspace/name)for name in sources],qualified_source_receipt=pin(receipt_path),
        retained_initial_source_check_failure=dict(
            source=pin(H/'qualify-native-timeout-initial.py'),
            thermal=pin(H/'native-timeout-C17-thermal/result.json'),
            reason='Current core_retire.c differs from R886; use the exact retained R886 source/include snapshot, keeping all original source-hash checks'),
        C17_fixture=pin(H/'inference-cancellation-contract.c'),C17_cases=7,
        C17_normal_and_ASan_UBSan_match=True,actual_CTest=False,
        GPU_used=False,model_inference=False,Harbor_modified=False,
        original_task_retried=False,original_quality_outcome_changed=False,
        original_operational_review_rewritten=False,new_GPU_scope_admitted=False,future_grant=False)
    (H/'native-timeout-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=True,actual_saved_case=decision['classification'],
        original_task_passed=False,original_review_stays_failed=True,
        C17_normal_sanitized_cases=7,GPU_used=False)),flush=True)


if __name__=='__main__':
    main()
