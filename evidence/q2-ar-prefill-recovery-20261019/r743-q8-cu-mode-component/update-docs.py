# SPDX-License-Identifier: MIT
"""Reconcile the existing roadmap/index with actual terminal component/link results."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report='Q8-CU-MODE-COMPONENT-R743.md'
target='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'+report
brief='''R742one native-body CU-mode compile/eight CTests/702hashes passes.
R743full GPU103pairs/76FP64/guards/graphs/loaded images,31hashes andexact saved
CPU replay pass. Latency191.692to190.092us(-0.834707%) and156.555to155.484us
(-0.684132%);all24pairs andboth orders improve. Retain the small positive.
R744shared C17bench/server/captured link passes13CTest cases and861hashes;
all38selected images plus the exact qualified CU image agree. No numerical
recompile ororiginal archive replacement. Actual model PP2048/TG128 remains
pending;normalR718 unchanged,MTP optimization paused.
'''
p=D/'LATEST-EXPERIMENT-TESTS.md';s=p.read_text();anchor='## R741 complete:';at=s.index(anchor)
s=s[:at]+'''## R743 complete: Q8 CU-mode positive; shared model link tested

| Q8 shape, K2560 | Native us/call | CU candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| M16384 | 191.692372 | 190.092302 | -0.834707% | 12/12 |
| M13312 | 156.555447 | 155.484401 | -0.684132% | 12/12 |

'''+brief+'\n[Complete actual tests andall28pairs]('+report+').\nThe following R741 negative is another geometry axis andstays excluded.\n\n'+s[at:];p.write_text(s)
p=R/'README.md';s=p.read_text();a=s.index('[R741 latest actual Q8 GPU test]');b=s.index('\n[R720 actual normal-artifact model result]',a)
s=s[:a]+'[R743 latest actual Q8 GPU test]('+target+')\n'+brief+s[b:];p.write_text(s)
p=R/'docs/PROGRESS.md';p.write_text('## 2026-11-05 — Q8 CU-mode positive and shared model linkage tested\n\n'+brief+
    '\nOnly the compiler execution mode changes over the canonical native body.\nDescriptors andmode-dependent coherence/barrier instructions are verified;\nall other instruction words match. A local reader equal-offset assumption\nfailed andis retained;the corrected reader accounts for the4byte sequence\ndifference. No candidate rebuild orGPU rerun was used for that reader.\n'+
    '[Tests,samples andremaining model gate](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'+report+').\n\n'+p.read_text())
p=R/'docs/COORDINATION.md';p.write_text('''## 2026-11-05 — R742/R743/R744 terminal and independently released

R742masked CU compile/eight CTests/review0;702hashes. Strong
`83cddf4055bde9838e4c5dd965d3a3e4335e7982a61d1a53d81501eed38a7a51`,
release `092094ad45bc36bede7035f1150756297a5e55e694784dc33d5ad202727bb21e`.

R743synthetic GPU qualification/timings/review/driver0;31hashes andexact saved
CPU replay. Plan `eb9c090d5ef393357a4a708ab762f31aaa80b3978f841fdd4ca228e968e57861`,
strong `f07b8c97ce42e16b1e04a76f6752ce08bef4c44bdf1c53f8490c90647a96405f`,
release `890d8aa3bb760ecf336be0f5463a2007a3d649c511f81e15282fbff5d3b738c9`.
No model inference orpayload access in this synthetic scope.

R744masked shared C17model link/13CTests/review0;861hashes. Plan
`fb3cb7b3a7c2e2e29cc71b111d0d3f76636bd29d76c4d8968486e899a9bc0cff`,
strong `1d4c8a35b70252ed0f699b6d5ac1e74063643c0220b9baf11f8b662e3bdd386b`,
release `e8dcc829c1fb0dd255cfe3ce7b4124b65203bf269fd0528699c11e27ab2efe91`.
No GPU/model forward or numerical recompilation. Original archives andall
38selected images remain exact. This is not normal model admission.

Each scope has two external scans:owned PID/start/groups absent,KFDempty,
unchanged boot/modelstat andexact registry/receipt links. CPU100C,
owner-waived leases=[]/ports=[];no waived-lock orport-scan claim. No owned
job/waiter/reservation/future grant remains. A new model benchmark needs a
fresh frozen admission against R744. No model hash/conversion,install,tuning,
foreign cleanup,deployment ormerge. NormalR718 unchanged,MTPpaused.

'''+p.read_text())
p=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=p.read_text()
anchor='      [Actual GPU timings](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SUBWAVE-PAIRS-COMPONENT-R741.md).'
assert anchor in s
s=s.replace(anchor,anchor+'''
      R742/R743distinct native-body CU-mode compile/GPU gates pass;all24pairs
      improve,latency-0.834707%/-0.684132%. Small positive retained. R744shared
      C17bench/server/captured linkage,13normal/sanitizer/key CTests and861hashes
      pass;all38native+qualifiedCU images exact. Original-model2K..8K PP2048/
      TG128 andlong-context/default gates remain open;no claimed model gain.
      [Complete CU result andremaining checks](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'''+report+''').''',1);p.write_text(s)
p=D/'README.md';p.write_text('[Latest actual Q8 CU-mode result]('+report+'):\nfull correctness pass,all24pairs faster;shared model link tested,model PP/TG pending.\n\n'+p.read_text())
v=R/'docs/development/validation/qwen-q8-cu-mode-component-r743-2026-11-05.json'
qualification=json.loads(v.read_text())
provenance=dict(**{'SPDX-License-Identifier':'MIT'},upstream='gufo-org/gufo and ggml Q8 numerical contract',
    source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',source_notice='third_party/gufo/LICENSE;canonical body notices retained',
    reference_file='kernels/hip/qwen_flash/q8_k_cooperative_body.inc',candidate_file='tools/qualification/q8-cu-mode-probe.hip',
    adaptation='Exact native body,compiler CU mode only;private shared C17model selector.',target='gfx1151 wave32',
    phase='ordinary AR singleton K2560/M16384-or13312',HIP_compiled=True,GPU_numerics_verified=True,
    operator_performance_measured=True,component_positive_retained=True,model_link_built=True,
    model_performance_measured=False,model_selector_automatic=False,default_enabled=False,
    candidate_image_sha256=qualification['exact_loaded_modules']['candidate']['expected_sha256'],
    native_image_sha256=qualification['exact_loaded_modules']['parent']['expected_sha256'],
    actual_runtime_caller='R743lie_qualify_q8_cu_mode;R744shared model wrapper linked,model runtime gate pending',
    qualification=str(v.relative_to(R)),qualification_sha256=hashlib.sha256(v.read_bytes()).hexdigest(),
    normal_selected='R718',MTP_optimization_paused=True,future_grant=False)
(R/'third_party/gufo/qwen-q8-cu-mode.json').write_text(json.dumps(provenance,indent=2)+'\n')
for label,directory in [('R742','r742-q8-cu-mode-build'),('R744','r744-q8-cu-mode-model-build')]:
    h=E/directory;status=json.loads((h/'verification.json').read_text());ctests=8 if label=='R742' else 13
    record=dict(schema='lie.qualification.v1',experiment=label,passed=True,GPU_used=False,actual_CTests=ctests,
        artifact_hashes_verified=status['artifact_hashes_verified'],strong_sha256=status['strong_sha256'],release_sha256=status['release_sha256'],
        external_retirement_passed=True,numerical_objects_recompiled=label=='R742',normal_default_changed=False,
        model_GPU_execution=False,model_performance_measured=False,future_grant=False)
    (R/f'docs/development/validation/qwen-q8-cu-mode-{label.lower()}-2026-11-05.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,existing_roadmap_updated=True,model_rates_unclaimed=True)))
