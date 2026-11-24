# SPDX-License-Identifier: MIT
"""Publish prepared shared delivery separately from pending model qualification."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def main():
    build = read(H / 'build-receipt.json')
    assert build['passed'] and not build['GPU_used']
    assert build['two_query_device_function_and_metadata_exact'] and build['four_query_function_exact_R419']
    assert build['shared_C17_launch_geometry'] and build['shared_arithmetic_body']
    assert build['shared_bench_server_capture_GPU_image'] and build['unchanged_GPU_images'] == 34
    assert build['focused_CTests'] == 10 and build['C17_binding_cases_per_mode'] == 81840
    thermal = read(H / 'preparation-thermal-provider/result.json')
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
    peak = max(thermal['peak_c'].values())
    assert peak < 98
    for name, digest in build['source_sha256'].items():
        assert sha(R / name) == digest, name
    for item in build['binaries'].values():
        assert sha(R / item['path']) == item['sha256']
    assert sha(R / build['numerical_GPU_qualification_receipt']) == build['numerical_GPU_qualification_sha256']
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = directory / 'INDEXER-QUERY-REUSE4-MODEL-PREPARATION.md'
    report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# Shared four-query indexer model preparation — R420

The normal candidate's existing shared float-carry entry now selects the
R419-qualified four-query function. One HIP arithmetic body serves both
widths. The C17 owner centralizes the unchanged borrowed-span validation
and supplies matching score grids: ceil(rows/2) or ceil(rows/4). The original
mark grid, request selector, phase/context bounds and fallbacks are retained.
This candidate is prepared for model comparison; R406 stays selected.

The rebuilt two-query device function and ABI/resource metadata match the
selected R406 control exactly. The four-query device function and metadata
match the R419 GPU-qualified body exactly. The host entry's actual relocation
chain reaches the four-query launch stub and its new C17 plan function.
All other 34 GPU images are byte-identical to the selected model. Bench,
server and capture qualifier contain the same complete GPU image.

Only the float-carry HIP archive member and the selected provider's C17
indexer-plan member change. All other archive members and link inputs remain
exact. An initial checker expected a direct kernel name in text disassembly;
Clang uses an indirect launch handle. Its failure is retained; the corrected
check follows entry -> handle slot -> device stub relocations. The first link
also exposed an old C17 member in the provider archive preceding the updated
application archive. That failure is retained. Final linkage updates the
actual selected provider member; link maps verify the shared owner. No second
validation implementation or per-client algorithm is introduced.

All ten focused CPU tests pass, including normal and ASan/UBSan/LeakSanitizer
executions, shared source composition and unchanged selector refusals. The
binding checks cover 81,840 row/ratio/capacity combinations per mode, all
tail residues, and rejection without output mutation for 27 invalid spans.
CPU checks are not model inference or GPU performance measurements.

Actual model launches, complete output comparisons and matched corpus-walk
PP2048/chunk2048/TG128 C1 AR through256K remain pending. The existing R406
bench/server reference and native HC selection are retained. No new
quantization, F32 narrowing, HTTP deployment, MTP resumption or future grant.

[Qualified component and all timings](INDEXER-QUERY-REUSE4.md).
[Build, linkage and source receipt](../../../../../development/validation/qwen-indexer-query-reuse4-model-preparation-2026-10-26.json).
''')
    result = dict(schema='synapse-lie.qwen-indexer-query-reuse4-model-preparation.v1', passed=True,
        GPU_used=False, model_launch_verified=False, model_performance_assessed=False,
        selected_reference='build/q2-indexer-carry-normal-r406', normal_selected_build_changed=False,
        shared_arithmetic_body=True, shared_C17_borrowed_span_validation=True,
        shared_C17_launch_geometry=True, unchanged_selector_and_fallbacks=True,
        two_query_device_body_and_metadata_exact=True, four_query_device_body_and_metadata_exact_R419=True,
        other_GPU_images_exact=34, total_GPU_images=35, shared_bench_server_capture_image=True,
        host_entry_relocation_chain=build['host_entry_relocation_chain'],
        binaries=build['binaries'], hip_fatbin_sha256=build['hip_fatbin_sha256'],
        changed_HIP_archive=build['sole_changed_HIP_member'], changed_C17_archive=build['sole_changed_C17_member'],
        actual_selected_C17_archive=build['actual_selected_C17_archive'],
        candidate_C17_archive=build['candidate_C17_archive'],
        focused_CTests=10, normal_sanitized_CPU_executions=6, normal_sanitized_C_executions=4,
        normal_sanitized_CXX_executions=2, ASan_UBSan_LSan=True,
        binding_combinations_per_mode=81840, CPU_peak_C=peak,
        initial_disassembly_check_and_mixed_archive_link_failures_retained=True,
        numerical_component_receipt=build['numerical_GPU_qualification_receipt'],
        numerical_component_receipt_sha256=build['numerical_GPU_qualification_sha256'],
        source_sha256=build['source_sha256'], build_receipt_sha256=sha(H / 'build-receipt.json'),
        publication_source_sha256=sha(__file__), report=str(report.relative_to(R)), report_sha256=sha(report),
        MTP_optimization_paused=True, additional_quantization=False, F32_narrowed=False,
        remaining=build['remaining'])
    receipt = R / 'docs/development/validation/qwen-indexer-query-reuse4-model-preparation-2026-10-26.json'
    save(receipt, result)
    keep_path = R/'build/KEEP-CURRENT.json';keep=read(keep_path)
    build_root = 'build/q2-indexer-query-reuse4-model-r420'
    if build_root not in keep['retain_active_candidate_builds']:
        keep['retain_active_candidate_builds'].append(build_root)
    keep['indexer_query_reuse4_model_R420'] = dict(state='CPU_PREPARED_MODEL_GPU_PENDING',
        build=build_root, receipt=str(receipt.relative_to(R)), receipt_sha256=sha(receipt),
        binaries=build['binaries'], GPU_used=False, model_launch_verified=False, normal_reference_changed=False)
    save(keep_path,keep)
    current_path=H.parent/'CURRENT.json';current=read(current_path)
    current.update(latest_completed_block='R420 shared four-query model candidate prepared: exact R419 body, shared C17 validation/launch plan,34other GPU images unchanged,10CPU checks pass. Model PP/TG pending.',
        next='Existing P07: freeze a matched full256K model comparison of selected R406 versus normal R420 after fresh live checks. PP2048/chunk2048/TG128 C1 AR; no MTP or new precision reduction.',
        r420=dict(report=str(receipt.relative_to(R)), model_GPU_qualification_pending=True,
            shared_bench_server_owner=True, normal_reference_changed=False))
    save(current_path,current)
    print(json.dumps(dict(passed=True, GPU_used=False, focused_CTests=10, CPU_peak_C=peak,
        candidate_binary_sha256=build['binaries']['bench']['sha256'], model_performance_pending=True)))


if __name__ == '__main__':
    main()
