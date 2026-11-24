# SPDX-License-Identifier: MIT
"""Record only the executed CPU/static HC-up fixture preparation gates."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

build, audit = read(H / 'build.json'), read(H / 'binary-audit.json')
assert build['passed'] and audit['passed'] and not build['numerical_objects_recompiled']
for attempt in ['build-thermal', 'audit-thermal', 'reader-v1/thermal', 'reader-v2/thermal', 'reader-v3/thermal']:
    assert read(H / attempt / 'result.json')['exit_code'] == 0, attempt
log = (H / 'reader-v3/thermal/command.log').read_text()
assert '\nRan 15 tests in ' in log and log.rstrip().endswith('OK')
for name, digest in audit['source_sha256'].items():
    assert sha(R / name) == digest, name
assert sha(R / build['binary']['path']) == build['binary']['sha256']
extra = ['tools/qualification/q8-qualification-common.hpp',
         'tools/qualification/capture-loaded-main.cpp',
         'tools/qualification/capture-loaded-hip-code.hpp',
         'tools/qualification/hip_codeobjects.py',
         'tools/qualification/amdgpu_function_isa.py', str(Path(__file__).relative_to(R))]
record = dict(passed=True, CPU_static_preparation_only=True, GPU_used=False,
    actual_GPU_numerics=False, performance_assessed=False, model_inference=False,
    numerical_objects_recompiled=False, exact_selected_native_control=True,
    complete_embedded_images=2, exact_reached_functions=4,
    actual_reader_unit_tests=15, synthetic_complete_archive_reader_executed=True,
    numerical_operator_objects_qualified_by_CPU_test=False,
    synthetic_archive_records=263, encoded_operand_sets=39, distinct_timing_banks=16,
    planned_GPU_FP64_rows_by_destination=[99840, 1480, 215040],
    planned_GPU_timing_rounds=14, declared_warmups=2, measured_pairs=12,
    calls_per_timing_arm=192, changed_input_graph_replays=3,
    full_archive_uncompressed_bytes=292432200,
    source_sha256=audit['source_sha256'] | {name: sha(R / name) for name in extra},
    binary=build['binary'], graph_symbols=audit['graph_symbols'], loaded_images=audit['loaded_images'],
    pending=['frozen reviewer entry/lifecycle mutation qualification',
             'fresh separately bounded GPU admission',
             'actual GPU numerics, graph/image qualification and full-operator timing',
             'shared ordinary-AR model caller and PP/TG if supported'],
    normal_default_changed=False, MTP_optimization_paused=True, future_grant=False)
(H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
V = R / 'docs/development/validation/qwen-hc-up-subwave-qualifier-r717-2026-11-01.json'
V.write_bytes((H / 'preparation.json').read_bytes())
(D / 'HC-UP-SUBWAVE-QUALIFIER-R717.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# R717: compiled HC-up fixture and tested independent saved-data reader

This is CPU/static preparation. No R716/R717 GPU kernel executes and no
operator speed or model PP/TG result is available. Normal R654 is unchanged;
MTP work remains paused. R715's separate original-model window is now closed.

The GPU-masked configure,host build and build-info commands exit0. The fixture
imports the unchanged selected native HC-up object and R716 private object;
no numerical recompilation occurs. Both complete embedded images and all four
normal/witness function bodies match the already audited expected bytes.

Fifteen reader unit tests exit0,including a complete263-record synthetic
archive,all destination bits/guards/disabled outputs,all declared input
families and all rows through an independent FP64 formula. One-bit and signed-
zero corruption,shared wrong outputs,invalid headers,truncation,nonfinite data,
19 graph defects,8 timing defects and9 loaded-image defects are rejected.
These generated CPU arrays discriminate the checker;they do not qualify the
GPU numerical objects. R716 separately retains four CPU/sanitizer schedule and
actual-object entry CTests. The full frozen-reviewer entry/lifecycle gates are
still to be qualified before GPU admission.

The prepared GPU fixture covers23 eager/changed-graph cases at payload origins
4,16,128,all optional injection/witness combinations,extreme finite half values,
half subnormals,sparse inputs,signed zeros and asymmetric/cancellation patterns.
The reader requires39 encoded operand sets,all263 full native/candidate output
pairs,three changed-input graph replays,34 actual kernel nodes/238 arguments/
31 dependencies,and both complete loaded numerical images. FP64 checks would
cover99840 mixed outputs,1480 injection outputs and215040 gate rows. No original
model forward is implemented on the CPU.

Complete-operator timing is prepared over16 distinct original-F16 weight banks:
14 alternating-order pairs,first2 declared warmups then12 measured pairs,
128 equal conditioning graph replays/arm and192 complete calls/event. Every
warmup and slow sample remains. The292432200-byte raw numerical archive and
timing protocol have not yet run on the GPU. Timing copies,archive writes and
CPU oracles remain outside GPU events. Component latency cannot establish a
model throughput gain,physical bandwidth ceiling or task quality.

Remaining:qualify the frozen reviewer/owned lifecycle,freeze a fresh bounded
scope against the latest released registry state,then actual GPU numerical/
graph/image/operator testing. Only supported GPU evidence warrants a shared
C17 ordinary-AR model caller and the canonical PP2048/TG128 model comparison.
There is no remote stage,job,waiter,reservation or future grant from this
preparation. [Original scheduling/source/ISA contract](HC-UP-SUBWAVE-PREPARATION-R716.md).
''')
print(json.dumps(dict(passed=True, CPU_static_only=True, reader_tests=15, GPU_used=False, model_result=False)))
