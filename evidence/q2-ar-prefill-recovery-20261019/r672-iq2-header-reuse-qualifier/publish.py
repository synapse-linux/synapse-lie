# SPDX-License-Identifier: MIT
"""Publish actual qualifier construction, independently of its GPU follow-up."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']and not b['numerical_objects_recompiled']
assert read(H/'build-thermal/result.json')['exit_code']==0
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for pin in [b['fixture'],*b['numerical_objects'].values()]:assert sha(R/pin['path'])==pin['sha256']
for role,image in b['expected_images'].items():assert sha(H/('expected-'+role+'.hsaco'))==image['sha256']
report=D/'IQ2-HEADER-REUSE-QUALIFIER-R672.md'
report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# R672: complete current-IQ2 header-reuse qualifier prepared

The mixed-route fixture now has an explicit header-reuse identity. It links
the exact saved R671 candidate and the actual selected normal R654 wide128
and native64 numerical objects. None is recompiled. The complete three linked
code objects are byte-identical to their expected images and are distinct.
No model caller, normal executable or runtime default changes.

The retained route header is reused only after comparing all 48 current R670
counts, states and maps against its source records and all 24576 literal count
values against the header. This does not relabel an old capture as current.
Numerical operands remain synthetic, with 48 separate encoded-weight/output
banks and the unchanged wide-before-tail order. They are not captured model
activations and cannot establish original-model throughput or task quality.

The explicit protocol reuses the existing full-array/archive/original-IQ2
FP64 oracles and the C17 borrowed-argument graph gate. Each gather requires
435 complete pairs, 1632 FP64 witnesses, one 192-node/191-edge graph with
2304 explicit arguments, three changed-input replays and 21 refused bindings.
Both wide arms retain 128 features; both tails retain native64 ownership.
New variant/graph/build-info labels prevent reading a different numerical
experiment as this one. Previous protocol bodies retain identical preprocessing.

Nine focused CTests pass, including normal/sanitized header transport and graph
checks plus five reader suites. The new suite checks every argument of four
representative graph nodes, wrong symbols/geometries, variant/gather identities
and refusal to report a pass when numerical artifacts are absent. Other reader
functions are AST-identical; only the comparison-protocol allow-list is extended.
These are CPU controls, not fabricated GPU numerical success.

The actual three complete embedded modules, executable digest and masked
build-info pass. Build/test peak CPU is 84.5 C under the 98 C margin, one build
job, GPU visibility masked. Existing normal binaries and source archives remain
unchanged. No new model format, copy, quantization or precision change occurs.

This checkpoint itself has no GPU execution or timing result. R673 is the
separately frozen actual-device follow-up; its outcome must be read separately.
No PP/TG, task-quality, occupancy or bandwidth claim follows from the build.
Normal R654 remains selected; MTP optimization remains paused. The broader
2300 PP / 37 ordinary-AR objective remains open.

[Source and static checks](IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md).
[Current route observation](IQ2-CURRENT-ROUTE-CAPTURE-R670.md).
''')
record=dict(passed=True,CPU_only=True,GPU_used=False,numerical_objects_recompiled=False,
    exact_saved_candidate=True,exact_selected_control_and_tail=True,three_complete_images_exact=True,
    actual_current_routes_rebound=True,nine_CTests_passed=True,normal_default_changed=False,
    build_result_path=str((H/'build-result.json').relative_to(R)),build_result_sha256=sha(H/'build-result.json'),
    report_path=str(report.relative_to(R)),report_sha256=sha(report),
    actual_GPU_qualification_at_this_checkpoint=False,goal_complete=False,future_grant=False)
write(R/'docs/development/validation/qwen-iq2-header-reuse-qualifier-2026-10-31.json',record)
rd=R/'README.md';s=rd.read_text();needle='# Synapse LIE\n\n'
rd.write_text(s.replace(needle,needle+f'''[R672 actual header-reuse qualifier build](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report.name})
links the exact saved R671 candidate and selected current wide128/native64
objects without numerical recompilation. Three full images, all current route
counts/maps and nine focused CPU/sanitizer/reader CTests pass. Actual GPU
qualification belongs to R673; this build itself supplies no timing result.

''',1))
p=R/'docs/PROGRESS.md';p.write_text(f'''## 2026-10-31 — R672 exact-object mixed IQ2 qualifier complete

Explicit header-reuse protocol, same C17 graph and full-array/FP64 oracles;
three exact linked code objects and unchanged normal executables. No numerical
recompile. All48 R670 count/state/maps and 24576 header counts are exact.
Nine CPU/sanitizer/reader CTests and masked build-info pass; old fixture
preprocessing and numerical-reader functions remain unchanged. This checkpoint
has no GPU execution or performance result; separate R673 supplies that gate.
[Actual build and remaining boundary](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report.name}).

'''+p.read_text())
p=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=p.read_text();needle='- [ ] Qualify this exact R671 object in the complete same-feature mixed-route\n'
assert needle in s;s=s.replace(needle,'''- [x] R672 builds the explicit same-feature header-reuse qualifier from exact
      saved numerical objects; three complete images, current48maps and nine
      CPU/sanitizer/reader CTests pass. No numerical recompile or speed claim.
'''+needle,1);p.write_text(s)
p=D/'LATEST-EXPERIMENT-TESTS.md';s=p.read_text();needle='|---|---|---|---|\n';assert needle in s
p.write_text(s.replace(needle,needle+f'| R672 header-reuse qualifier |Nine CPU/sanitizer/reader CTests, exact saved numerical objects/three full images/current48maps, masked preflight|No GPU execution at R672 itself; separate R673 gate|No t/s; [actual build]({report.name})|\n',1))
p=D/'IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md';s=p.read_text();s+=f'\n[R672]({report.name}) now completes qualifier construction; actual-device results remain a separate gate.\n';p.write_text(s)
v=R/'docs/development/validation/qwen-iq2-feature-header-reuse-preparation-2026-10-31.json';q=read(v);q['report_sha256']=sha(p);write(v,q)
print(json.dumps(dict(published=True,GPU_used=False,normal_default_changed=False)))
