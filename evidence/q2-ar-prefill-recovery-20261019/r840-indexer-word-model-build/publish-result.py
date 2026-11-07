# SPDX-License-Identifier: MIT
"""Reconcile the actual masked model build; no workload or promotion."""
import hashlib
import importlib.util
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=read(H/'masked-build-plan.json');want=sha(H/'masked-build-plan.json');root=H/p['label']
    v=read(H/'verification.json');external=read(H/'external-check.json')
    receipt=read(root/'workspace/build/build-receipt.json');review=read(root/'independent-review.json')
    strong,release=read(root/'strong-closure.json'),read(root/'release.json')
    driver=read(H/'actual-masked-build-driver-result.json')
    assert v['passed']and v['external_passed']and external['passed']and review['passed']
    assert read(H/'collect-thermal/result.json')['exit_code']==0
    assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
    assert strong['passed']and release['passed']and not release['future_grant']
    assert want==sha(root/'plan.json')==strong['plan_sha256']==release['plan_sha256']==review['plan_sha256']
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==7539
    for name,digest in strong['artifact_hashes'].items():assert sha(root/name)==digest,name
    assert external['boot_matches']and external['receipts_match']and external['model_metadata_unchanged']
    assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and
        not any(x['groups'].values())for x in external['scans'])
    assert read(H/'external-check-exit.json')['actual_exit_code']==0
    assert receipt['actual_CTests']==review['actual_CTests']==30
    assert review['actual_contract_compile_units']==40 and review['actual_main_compile_units']==3
    assert receipt['scorer']['full_machine_function_exact']and receipt['scorer']['descriptor_except_relocation_exact']
    assert receipt['retained_executor_ABI']['original_strong_symbols']==61
    assert receipt['retained_executor_ABI']['candidate_strong_symbols']==61
    assert not receipt['GPU_used']and not receipt['model_inference']and not receipt['normal_artifact_promoted']
    sources=read(H/'preparation.json')['source_changes']
    for name,digest in sources.items():assert sha(R/name)==digest,name
    peak={}
    for filename in ('build.observations.json','review.observations.json'):
        rows=read(root/filename)
        assert rows and all(not row['kfd_identities']for row in rows)
        for row in rows:
            sensors=row['sensors']
            assert isinstance(sensors,dict)
            for key,value in sensors.items():
                if key.endswith('_input')and '/temp'in key:
                    assert type(value)is int and -20000<value<150000
                    peak[key]=max(peak.get(key,-20000),value)
    assert peak and peak['k10temp/temp1_input']<=100000
    record=dict(passed=True,state='CLOSED_SHARED_MODEL_BUILD_CTEST_ABI_IMAGE_PASS_GPU_ROUTE_PENDING',
        label=p['label'],plan_sha256=want,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        released_at=release['released_at'],artifact_hashes_verified=7539,actual_CTests=30,
        actual_contract_compile_units=40,actual_main_compile_units=3,numerical_GPU_compilations=1,
        qualified_word_object_recompiled=False,scorer=receipt['scorer'],
        retained_executor_strong_symbols=61,unrelated_archive_members_exact=True,
        binaries=receipt['binaries'],complete_source_inverse_exact=True,
        full_shared_model_compiled_and_linked=True,model_launch_verified=False,
        GPU_masked=True,GPU_used=False,model_inference=False,model_performance_assessed=False,
        observed_peak_c={k:v/1000 for k,v in peak.items()},external_retirement_passed=True,
        source_sha256=sources,normal_selected='R757',normal_artifact_promoted=False,
        MTP_optimization_paused=True,owned_CPU_work_remaining=False,owned_GPU_work_remaining=False,
        keeper=None,server=None,active_commands=[],future_grant=False)
    (H/'analysis.json').write_text(json.dumps(record,indent=2)+'\n')
    # The last release is now the model build, not the older R838 GPU operator.
    current=H.parent/'CURRENT.json';d=read(current)
    d.setdefault('previous_latest_release_before_R840',d['latest_release'])
    for key in ('r840','latest_build_attempt','latest_release','latest_actual_release',
                'active_runtime','active_window','active_gpu_window'):
        d[key]=record.copy()
    d['r839']['target_build_follow_up']=dict(experiment='R840',actual_CTests=30,
        full_shared_model_compiled_and_linked=True,GPU_route_pending=True)
    d['next_action']='Use the exact R840 linked shared four-query/word clients and complete image identities for fresh predecessor-bound original-model route diagnostics;prove the last512-query 256K word dispatch and native short-context fallback before the matched PP2048/chunk2048/TG128 warmup/ABBA corpus walk through256K. No model PP/TG gain has been measured;R757 remains normal,MTP optimization paused.'
    current.write_text(json.dumps(d,indent=2)+'\n')
    report=f'''<!-- SPDX-License-Identifier: MIT -->
# R840: shared indexer word model build and actual target qualification

The masked target build,all30actual CTests and independent review pass.
The shared model now links into bench,server and the captured diagnostic client.
No GPU/model request or performance measurement is performed by this scope.

## Actual qualification

- Forty actual CPU contract compile units and30CTest executions,including
  normal,ASan/UBSan/LSan1,actual shared caller composition and provider recipe.
- Three main compile units:one C17mark policy,one common C++20executor and one
  HIP four-query scorer/dual enqueue translation unit. The R830word object is
  imported unchanged;all other numerical archive members remain exact.
- All61original strong executor ABI symbols are retained;the header and full
  three-edit source inverse are exact. The archive has56original members,two
  replaced members and two additions;all other members remain byte-identical.
- The compiled scorer is14980bytes with function SHA256
  `{receipt['scorer']['function_sha256']}`. Every machine-function byte and
  kernel-descriptor bit except the relocated entry offset matches the selected
  four-query reference. Its complete new code-object SHA256 is
  `{receipt['scorer']['image_sha256']}`. The old and new whole-image hashes
  differ;this report does not call the entire scorer image byte-identical.
- Each client contains exactly40complete images:the selected inventory with
  the four-query module replaced and the exact qualified word module added.
  Independent extraction repeats the complete-image check for all three clients.

| Client | Binary SHA256 |
| --- | --- |
'''
    for role,row in receipt['binaries'].items():report+=f"| {role} | `{row['sha256']}` |\n"
    report+=f'''
The native masked build-info/help preflights exit0. They are compilation/link
evidence,not model serving,inference,numerical GPU or performance evidence.
The pre-existing HcProjection size_t-to-uint32 narrowing warning is retained in
`compile-shared-executor.stderr`;its source is outside the three model edits.
No warning is disabled or numerical conversion introduced by this change.

## Closure and remaining model work

All7539artifact hashes verify after collection. Two independent external scans
find owned PID/start/groups absent and KFDempty;boot,model metadata and exact
registry/receipt links match. Observed CPU peak is{peak['k10temp/temp1_input']/1000:g}C
under100C. Owner-waived leases/ports stay empty;no waived check is claimed.
Driver/build/review/collector exit0;the keeper releases at{release['released_at']}.
The initial read-only temperature-summary schema error is preserved separately;
this corrected publication checks the actual dictionary schema and changes no run.

Plan:`{want}`. Strong:`{v['strong_sha256']}`.
Release:`{v['release_sha256']}`.
Evidence:`{H.relative_to(R)}/verification.json`,
`analysis.json` and the collected original build/test/review/strong/release files.

- [x] Shared C17policy and common model caller CPU qualification,R839.
- [x] Actual30target CTests and full shared-model compile/link,R840.
- [x] Exact scorer machine-function/descriptor,retained ABI and full linked images.
- [ ] Actual original-model word dispatch at the final512queries ending at256K.
- [ ] Native short-context/captured/nonordinary fallback route diagnostics.
- [ ] Same-protocol warmup/ABBA PP2048/chunk2048/TG128 walk through256K.
- [ ] Default delivery if supported by model correctness/resource/performance data.

R838's isolated operator latency improvement at256K remains retained. No new
model PP/TG,quality or speedup is claimed. R757 remains the normal selected
artifact;MTP optimization remains paused. There is no active own workload,
reservation,restart or future grant. A next window requires fresh live gates.
'''
    (D/'INDEXER-WORD-MODEL-BUILD-R840.md').write_text(report)
    previous=D/'INDEXER-WORD-MODEL-INTEGRATION-R839.md'
    text=previous.read_text().replace('- [ ] Actual target CTest execution and full shared-model compile/link.',
        '- [x] Actual target CTest execution and full shared-model compile/link,R840.')
    text=text.replace('  linked/loaded image identities.',
        '  linked/loaded image identities. R840 closes compiled/linked checks;actual\n  model loaded-image/dispatch evidence remains pending.')
    previous.write_text(text)
    for file,text in [('docs/PROGRESS.md',f'''\n## 2026-11-07 — R840 actual shared indexer model build qualified\n\nAll30target CTests,40contract compile units,one C17policy/one shared executor/\none HIPscorer compile and independent review pass. All61retained executor ABI\nsymbols and unrelated archive members remain exact;the scorer's14980machine\nbytes and descriptor controls match selected four-query arithmetic. Bench,\nserver and diagnostic client each contain the complete40-image contract.\n\nAll7539hashes and two external retirement scans verify;strong`{v['strong_sha256']}`,\nrelease`{v['release_sha256']}`at{release['released_at']}.\nNo GPU/model forward,new PP/TG,normal default change or future grant. R757\nremains selected;next is actual model route/loaded-image diagnostics,then the\nmatched PP2048/TG128 curve. Report:`{(D/'INDEXER-WORD-MODEL-BUILD-R840.md').relative_to(R)}`.\n'''),
      ('docs/COORDINATION.md',f'''\n## R840 masked model build FINE,external retirement verified\n\nBuild/30CTest/independent review/driver/collector exit0;7539hashes verify.\nStrong`{v['strong_sha256']}`;release`{v['release_sha256']}`\nat{release['released_at']}. Two external owned PID/start/group scans and KFD\nare empty;boot/model-stat/registry links match. CPU peak{peak['k10temp/temp1_input']/1000:g}C<100C.\nAll61retained executor ABI symbols and three complete40-image client contracts\nverify;scorer function/descriptor match the selected four-query body. No GPU/\nmodel forward,owned workload,lease/reservation,restart or future grant remains.\nOwner-waived leases/ports unchanged;next model scope must pin R840 and repeat\nfresh live gates. R757 remains normal;no performance result is implied.\n'''),
      (str((D/'LATEST-EXPERIMENT-TESTS.md').relative_to(R)),'''\n## R840 — actual shared model build,not a throughput result\n\nThirty actual target CTests and independent review pass;the common C17/model\npath links into bench/server/diagnostic clients. The scorer's machine function\nand descriptor controls match selected four-query arithmetic;all61executor ABI\nsymbols and each client's complete40-image inventory verify.7539hashes and\ntwo external retirement scans pass. No model/GPU forward or new PP/TG.\nActual route diagnostics and matched model curve remain pending;normalR757\nunchanged. See[report](INDEXER-WORD-MODEL-BUILD-R840.md).\n''')]:
        with (R/file).open('a')as f:f.write(text)
    files=['masked-build-plan.json','preparation.json','actual-package-check.json',
        'masked-build-method-checks.json','verification.json','external-check.json',
        'actual-masked-build-driver-result.json','analysis.json']
    (H/'final-checks.json').write_text(json.dumps(dict(passed=True,
        inputs={n:sha(H/n)for n in files},source_sha256=sources,
        actual_CTests=30,complete_source_and_image_checks=True,new_GPU_work=False,
        normal_artifact_promoted=False,future_grant=False),indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items()if k not in ('source_sha256','binaries','scorer')}))


if __name__=='__main__':main()
