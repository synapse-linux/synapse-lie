# SPDX-License-Identifier: MIT
"""Publish private counter preparation, with GPU/model gates explicitly open."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = load(H / 'preparation.json')
    obj = load(H / 'compiled-object.json')
    thermal = load(H / 'preparation-thermal-resume/result.json')
    assert p['passed'] and obj['passed'] and not p['GPU_used'] and not obj['GPU_used']
    assert thermal['exit_code'] == 0 and p['CPU_CTests'] == 2
    assert p['ASan_UBSan_LSan'] and p['unchanged_test_binaries']
    assert '11942' in (H / 'CTest-resume.log').read_text()
    for name, want in p['source_sha256'].items():
        assert sha(R / name) == want, name
    assert sha(R / obj['object']) == obj['object_sha256']
    entry = obj['kernel_metadata']
    assert entry['.wavefront_size'] == entry['.max_flat_workgroup_size'] == 32
    assert entry['.group_segment_fixed_size'] == entry['.private_segment_fixed_size'] == 0
    frozen = load(H.parent / 'r421-indexer-query-reuse4-model256k/window-plan.json')
    for name, want in frozen['scope_source_sha256'].items():
        assert sha(R / name) == want, name
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = directory / 'ATTENTION-MASK-UNION-PREPARATION.md'
    assert not report.exists()
    report.write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# Private attention-mask union diagnostic preparation — R423

R422 identifies a conditional sparse-attention grouping tradeoff; actual
model mask overlap is still missing. This block prepares integer counters
to measure it later. It implements no new attention arithmetic or selector.
There is no production linkage, model hook, GPU launch or performance result.
The active R421 model comparison and its frozen sources are unchanged.

One C17 owner validates borrowed read-only masks, separate count buffers,
rows/context/pitch, integer/pointer overflow and aliasing. A shared C17/HIP
word helper preserves native tail insertion and visibility clipping. A
single wave counts four individual selections, two pair unions and one
four-query union per query quad. Records have seven unsigned block counts;
the caller owns their storage. No weights, Q/K/V, outputs or masks are written.
The enqueue boundary allocates nothing, waits for nothing and claims only
enqueue status. A later diagnostic hook must remain explicit and separate
from performance measurement.

Both normal and ASan/UBSan/LeakSanitizer CTests pass 11,942 checks each:
bit-by-bit independent word/count oracles, word/tail/visibility boundaries,
random patterns, short query groups, all seven counter roles and invalid
borrowed bindings. The first sanitized attempt fails because the filesystem
sandbox blocks LeakSanitizer's process inspection; that exit8/log is retained.
The exact same two test binaries pass outside the sandbox, with leak checks
enabled and no suppression. The HIP object is unchanged by this retry.

The isolated C17/HIP C++20 build targets gfx1151 with GPU visibility masked.
Actual counter metadata: wave32, at most32 threads,23 VGPR,90 SGPR, zero LDS
and zero private scratch. This is a compiled private counter, not proof of
device execution, correctness on hardware, occupancy or performance.
Local CPU peak {max(thermal['peak_c'].values()):.3f} C stays below98 C.

Remaining gates are a complete device-counter oracle, actual loaded-module/
argument/launch checks, an opt-in original-model hook, and a fresh bounded
diagnostic window after R421 closes and its delivery decision is made.
Model-prefix inputs, parent output and unchanged numerical images must bind
that diagnostic. Counter synchronization invalidates throughput timings;
collect grouping cardinalities only. Current model overlap remains unmeasured.

No additional narrowing/quantization, attention implementation, normal
selection, MTP resumption, remote build/install/tuning or future grant.

[Conditional grouping source audit](ATTENTION-QUERY-GROUP-AUDIT.md).
[Build, checks and pending qualification](../../../../../development/validation/qwen-attention-mask-union-preparation-2026-10-26.json).
''')
    result = dict(schema='synapse-lie.qwen-attention-mask-union-preparation.v1', passed=True,
        GPU_used=False, model_inference=False, model_performance_assessed=False,
        compiled_private_counter=True, compiled_attention_variant=False,
        production_linkage=False, model_hook_implemented=False, GPU_counter_qualified=False,
        actual_current_model_overlap_measured=False, C17_owner=True, HIP_CXX_standard=20,
        target='gfx1151', counters_per_query_quad=7, CPU_CTests=2, checks_per_mode=11942,
        ASan_UBSan_LSan=True, initial_LSan_sandbox_failure_retained=True,
        unchanged_test_binary_retry=True, kernel_metadata=entry,
        source_sha256=p['source_sha256'], object_sha256=obj['object_sha256'],
        image_sha256=obj['image_sha256'], build=p['build'],
        preparation_sha256=sha(H/'preparation.json'), compiled_object_receipt_sha256=sha(H/'compiled-object.json'),
        CPU_peak_C=max(thermal['peak_c'].values()), source=str(H.relative_to(R)),
        report=str(report.relative_to(R)), report_sha256=sha(report),
        publication_source_sha256=sha(__file__), frozen_R421_sources_unchanged=21,
        normal_default_changed=False, additional_quantization=False, F32_narrowed=False,
        MTP_optimization_paused=True, future_grant=False,
        remaining=p['next'][1:])
    path = R / 'docs/development/validation/qwen-attention-mask-union-preparation-2026-10-26.json'
    assert not path.exists()
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, GPU_used=False, CPU_checks_per_mode=11942,
                         GPU_counter_qualified=False, model_hook_implemented=False)))


if __name__ == '__main__':
    main()
