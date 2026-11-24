# SPDX-License-Identifier: MIT
"""Publish exact-object complete-chain preparation; GPU fields stay unqualified."""
from pathlib import Path
import base64,hashlib,json,subprocess
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']and not b['numerical_objects_recompiled']
assert b['linked_function_count']==37 and b['all_four_complete_linked_images_exact']
for p in b['objects'].values():assert sha(R/p['path'])==p['sha256']
assert sha(R/b['fixture']['path'])==b['fixture']['sha256']
expected=dict(passed=True,CPU_only=True,refusals=241,raw_argument_values=37,shared_half_arena=True,inplace_inject=True)
assert read(H/'arena-CPU-normal.log')==read(H/'arena-CPU-sanitized.log')==expected
assert read(H/'arena-build-run/result.json')['exit_code']==0
assert read(H/'build-run/result.json')['exit_code']==1
assert read(H/'final-build-run/result.json')['exit_code']==8
assert 'undeclared identifier' in(H/'build.log').read_text()
assert 'ModuleNotFoundError' in(H/'final-CTest.log').read_text()
assert 'Ran 6 tests' in(R/'build/q2-hc-register-chain-qualifier-r541/Testing/Temporary/LastTest.log').read_text()
assert all(row['actual_exit_code']==1 for row in read(H/'build-refusals.json'))
# Raw compiler logs may include authentic trailing spaces. Keep exact local
# bytes and an encoded committed copy; never trim them or relax git checks.
encoded={}
for p in sorted(H.rglob('*.log')):
 raw=p.read_bytes()
 if any(line.rstrip(b' \t')!=line for line in raw.splitlines()):
  encoded[str(p.relative_to(H))]=dict(sha256=sha(p),bytes=len(raw),encoding='base64',payload=base64.b64encode(raw).decode())
put(H/'raw-log-encodings.json',encoded)
sources=['tools/qualification/hc-register-chain.h','tools/qualification/hc-register-chain.cpp','tools/qualification/hc-register-chain-gpu.cpp','tools/qualification/test-hc-register-chain.c','tools/qualification/review-hc-register-chain.py','tools/qualification/test-hc-register-chain-review.py','tools/qualification/hc_register_chain/CMakeLists.txt','tools/qualification/hc_register_chain/symbols.h.in','tools/qualification/hc-fixture-resources.hpp','tools/qualification/capture-loaded-main.cpp','tools/qualification/capture-loaded-hip-code.hpp','tools/qualification/review-hc-mix-parallel.py','tools/qualification/review-hc-q8-register-even.py','tools/qualification/review-hc-q8-norm-view.py','tools/qualification/review-attention-mask-union-run.py']
sourcepins={p:sha(R/p)for p in sources}
report='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-CHAIN-QUALIFIER-R541.md'
(R/report).write_text('''<!-- SPDX-License-Identifier: MIT -->
# Complete deferred HC chain qualifier — R541

Status: local GPU-masked client/CPU qualification complete. No GPU arrays,
model inference, operator timing or default admission yet. R509 and its R520
full256K curve remain selected; MTP remains paused.

## Actual selected chain, not a mixer-only surrogate

The ordinary2048-row deferred route consumes the selected MoE issue-fence
producer, including next F32 injection on its input allocation, then original
F16 down/SiLU and native or private R540 up/mix. The producer prepares injection
for the adjacent mixer, so no duplicate injection launch is added. The same
public C17 producer selector and original down entry are called in both arms;
only the final mixer changes. On an enqueue error, no consumer/retry runs.
This follows retained `Executor::CombinePrepared`/`HcMixPrepared`, current owned
HC enqueues and the C17 inject-ready boundary. It is not the normalized Q8-view
R436 route or a retry of its old parallel mixer.

The complete fixture preserves three actual reuse relationships:

* Producer injection input and next output use the same allocation.
* Down consumes the producer's full normalized F16 arena; mixer writes only
  its mixed-row prefix. The complete arena, including untouched tail, is saved.
* Low F16 occupies the HC-gate prefix; scales live at byte offset2621440,
  beyond its inactive gap. Actual guarded subviews and the whole physical
  backing are saved; no synthetic prefix guard replaces active state.

The first prepared client used separate low/scales allocations. Before GPU,
source reconciliation identified the shared backing; the corrected client
validates the exact offset, rejects other loans in the gap and retains that
entire physical arena. Initial local binaries/specification remain evidence.
No production algorithm or numerical object is changed by this fixture repair.

## Exact compiled objects and meaningful CPU gates

Reuse R540 `candidate.o` verbatim and extract the selected down/activation/Q8
helper objects from R509's model archive. No numerical shader is recompiled.
All four complete linked images and all37contained function/metadata records
match the audited inputs. The three actual selected functions and the private
mixer have separately pinned full function extents and symbols. Runtime must
still bind actual graph functions/arguments and loaded storage.

Five final CTests pass: C17 argument/loan checks in normal and ASan/UBSan/LSan
modes, six new strict reader methods, and both unchanged numerical-oracle test
suites. Each C17 execution rejects241wrong cases and validates37arguments per
chain. Python tests reject missing arrays with real CLIexit1, argument/type/
span/graph errors, corrupt bytes/guards, missing warmups and nonfinite times;
all slow samples remain. Five wrong CMake configurations refuse (architecture,
relative object, incorrect/short digest, incorrect symbol). Local peak80.875C,
GPU masked,nice10,max2jobs. No installation or remote command occurred.

Preserved local failures: first compile1needed the existing down declaration's
feature macro; next CTest8found NumPy absent in Python3.11. Use the already
installed system Python/NumPy and complete the tests. No dependency installed,
no numerical recompilation. A zero-test discovery invocation is explicitly
unqualified; direct CTest scripts execute six actual reader tests. Raw failed
compiler logs retain exact bytes and have base64 committed copies when their
trailing spaces would fail source whitespace checks.

## Frozen numerical/timing requirements for the next GPU scope

Planned archive `LIEHCR03`:34records,272full GPU pairs (including two actual
borrowed subviews and their full HC-gate backing),3128FP64summaries,272bit
corruptions and612common-mode wrong-value controls. Reconstruct normalized F32
only as an independently labelled CPU proof; check every retained F16 tail,
mixed prefix and low-rank rounding. Keep original producer scale/injection
and mixer FP64 helpers; down uses its established FP64 bound. Full archive
uncompressed size10450453528bytes. No original model payload is read.

Three actual graphs must expose24nodes/296arguments/21edges. Changed inputs
replay three times;12invalid enqueues must modify no output. Timing uses three
distinct banks,8conditioning graph replays then32timed replays per arm, in eight
balanced AB/BA rounds (two warm,six measured). Each timed graph contains three
complete chains:24conditioning and96timed chain calls. Save every output after
every warm/measured pair and compare with retained deterministic continuations.

The existing image observer's generic roles map `parent` to the combined HC
image (selected producer plus both mixers), and `candidate` to unchanged down.
These are module labels, not two independent variant modules. Both complete
loaded images and padding must match; all three executed stages are covered.
Activation/Q8 helper images are linked unchanged but are not stages of this
chain. Runtime qualification and independent saved-array replay remain open.
A benefit still needs actual shared bench/server caller delivery and canonical
PP2048/TG128 model comparison through256K with ordinary-AR guards. Static
preparation establishes neither2300PP/37ARnor a broader P05family closure.
''')
peaks=[read(H/p)['peak_c']for p in ['build-run/result.json','final-build-run/result.json','verified-build-run/result.json','arena-build-run/result.json','build-guard-run/result.json']]
planned=read(H/'scope-v2-before-rebuild.json')
receipt=dict(schema='synapse-lie.hc-register-chain-qualifier.v1',date='2026-10-28',passed=True,status='PRIVATE_CLIENT_CPU_LINK_COMPLETE_GPU_UNQUALIFIED',parent_commit='abf2afa83',fixture=b['fixture'],objects=b['objects'],functions=b['functions'],symbols=b['symbols'],source_sha256=sourcepins,numerical_objects_recompiled=False,all_four_complete_images_exact=True,all37_functions_metadata_exact=True,CPU_CTests=5,CPU_graph_refusals_per_mode=241,new_reader_methods_executed=6,raw_argument_values_per_chain=37,ASan_UBSan_LSan_passed=True,wrong_CMake_refusals=5,local_peak_CPU_C=max(max(p.values())for p in peaks),python_interpreter='/usr/bin/python3',numpy_version=np.__version__,first_compile_exit=1,first_reader_CTest_exit=8,zero_test_discovery_unqualified=True,failures_retained=True,shared_half_arena=True,shared_gate_arena=True,inplace_inject=True,planned_numerical_scope=planned,planned_archive_uncompressed_bytes=10450453528,planned_loaded_image_role_map={'parent':'selected producer and native/private mixer','candidate':'unchanged selected down'},evidence_root=str(H.relative_to(R)),build_proof_sha256=sha(H/'build-result.json'),report=report,report_sha256=sha(R/report),GPU_used=False,GPU_numerics_qualified=False,operator_performance_assessed=False,model_inference=False,model_throughput_assessed=False,normal_default_changed=False,new_precision_conversion=False,new_quantization=False,MTP_resumed=False,future_grant=False)
receipt['evidence_sha256']={str(p.relative_to(H)):sha(p)for p in sorted(H.rglob('*'))if p.is_file()and p.name!='preparation-receipt.json'and '__pycache__'not in p.parts}
record='docs/development/validation/qwen-hc-register-chain-qualifier-2026-10-28.json';put(R/record,receipt)
provenance=read(R/'third_party/gufo/qwen-hc-register-epilogue.json');provenance.update(qualifier_record=record,qualifier_record_sha256=sha(R/record),qualifier_source_sha256=sourcepins,actual_model_caller_selected=False,GPU_qualified=False);put(R/'third_party/gufo/qwen-hc-register-epilogue.json',provenance)
state=read(H.parent/'CURRENT.json');state.update(updated_at='2026-10-28',latest_completed_block='R541 exact-object complete HC chain client/CPU qualifier',last_completed_block='R541 exact-object complete HC chain client/CPU qualifier',current_work='R541 built;exact numerical objects and all four images/37functions retained. Next R542 fresh bounded complete-chain GPU scope,not another source-only variant.',next='Freeze/admit R542 complete selected HC producer/injection/down/mix qualification under fresh live checks;retain all arrays/FP64/actual graphs/images/warm/slow/ABBA pairs and exact independent replay.',next_action='Freeze/admit R542 complete selected HC producer/injection/down/mix qualification under fresh live checks;retain all arrays/FP64/actual graphs/images/warm/slow/ABBA pairs and exact independent replay.')
state['last_goal_turn']={'classification':'progress','block':'R541 complete selected HC chain qualifier with actual shared arenas and rejecting CPU gates','receipt':record}
state['hc_register_chain_qualifier']={'receipt':record,'sha256':sha(R/record),'GPU_used':False,'fixture':b['fixture'],'shared_gate_arena':True}
assert state['active_gpu_window']is None and state['owned_gpu_work_remaining']is False
put(H.parent/'CURRENT.json',state)
print(json.dumps(dict(passed=True,receipt=record,receipt_sha256=sha(R/record),fixture=b['fixture'],GPU_used=False)))
