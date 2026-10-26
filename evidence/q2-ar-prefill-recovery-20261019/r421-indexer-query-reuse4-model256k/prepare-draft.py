# SPDX-License-Identifier: MIT
"""Bind the measured two/four-query model pair and original retained witnesses."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
E = H.parent
R = H.parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert not (H / 'draft.json').exists()
    prior = E / 'r407-indexer-carry-normal256k'
    base = load(E / 'r416-hc-moe-rounded-sums-model256k/window-plan.json')
    prior_plan = load(prior / 'window-plan.json')
    prep = E / 'r420-indexer-query-reuse4-model-preparation'
    build = load(prep / 'build-receipt.json')
    receipt_path = R / 'docs/development/validation/qwen-indexer-query-reuse4-model-preparation-2026-10-26.json'
    receipt = load(receipt_path)
    component_path = R / 'docs/development/validation/qwen-indexer-query-reuse4-component-2026-10-26.json'
    component = load(component_path)
    assert build['passed'] and receipt['passed'] and component['passed']
    assert receipt['focused_CTests'] == 10 and receipt['ASan_UBSan_LSan']
    assert component['accept_shared_model_preparation']
    for name, digest in build['source_sha256'].items():
        assert sha(R / name) == digest, name
    oldbuild = load(E / 'r406-indexer-carry-normal-preparation/build-receipt.json')
    control, candidate = oldbuild['binaries']['captured'], build['binaries']['captured']
    for item in (control, candidate):
        assert sha(R / item['path']) == item['sha256']
    sys.path.insert(0, str(R / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    symbols = {role:build['bindings'][key]['symbol'] for role,key in
               [('parent','selected_pair'),('candidate','reuse_four')]}
    images, all_images = {}, {}
    for role, item in [('parent',control),('candidate',candidate)]:
        paths = extract_codeobjects(R / item['path'], H / (role + '-code'))
        image = next(path for path in paths if symbols[role].encode() in path.read_bytes())
        shutil.copyfile(image, H / ('expected-' + role + '.hsaco'))
        images[role] = dict(sha256=sha(image), bytes=image.stat().st_size)
        all_images[role] = sorted(sha(path) for path in paths if path != image)
    assert len(all_images['parent']) == 34 and all_images['parent'] == all_images['candidate']
    assert images['parent']['sha256'] != images['candidate']['sha256']
    assert images['candidate']['sha256'] == build['bindings']['reuse_four']['image_sha256']
    shutil.copyfile(prior / 'created-storage.json', H / 'created-storage.json')
    two = prior_plan['candidate_score']
    four = two.replace('IndexerQueryFloatCarryScore', 'IndexerQueryFloatCarry4Score')
    assert four != two
    binding = dict(passed=True, control_binary_sha256=control['sha256'], candidate_binary_sha256=candidate['sha256'],
        build_receipt_sha256=sha(prep / 'build-receipt.json'),
        two_query_function_and_metadata_exact_R406=build['two_query_device_function_and_metadata_exact'],
        four_query_function_and_metadata_exact_R419=build['four_query_function_exact_R419'],
        unchanged_other_GPU_images=34, shared_bench_server_image=build['shared_bench_server_capture_GPU_image'],
        unchanged_composed_executor=True, shared_C17_launch_geometry=build['shared_C17_launch_geometry'],
        shared_arithmetic_body=build['shared_arithmetic_body'], new_precision_reduction=False,
        expected_image=images, control_score=two, candidate_score=four,
        capture_role_semantics='Both role files identify the single selected scoring module in that arm. Actual trace proves which function and launch grid ran.',
        component_receipt_sha256=sha(component_path), preparation_receipt_sha256=sha(receipt_path))
    (H / 'binding.json').write_text(json.dumps(binding, indent=2) + '\n')
    run = prior / prior_plan['label']
    verified, strong = load(prior / 'verification.json'), load(run / 'strong-closure.json')
    assert verified['passed'] and verified['external_passed']
    assert sha(run / 'strong-closure.json') == verified['strong_sha256']
    witness = run / '7-candidate-warmup-case-review.json'
    assert sha(witness) == strong['artifact_hashes'][witness.name]
    (H / 'reference-frontiers.json').write_text(json.dumps(dict(source_run=prior_plan['label'],
        source_role='candidate-warmup', source_strong_sha256=verified['strong_sha256'],
        source_case_review_sha256=sha(witness), timings_reused=False, points=load(witness)['points']), indent=2) + '\n')
    p = copy.deepcopy(base)
    for key in list(p):
        if key.startswith(('predecessor_', 'pending_predecessor', 'scope_source_')):
            p.pop(key)
    for key in ('native_hc_kernel', 'candidate_hc_kernel', 'hc_calls_per_chunk', 'hc_geometry'):
        p.pop(key, None)
    p.update(schema='synapse-lie.indexer-query-reuse4-model256k.v1',
        label='lie-q2-indexer-query-reuse4-model256k-20261026-r421', method_only_draft=True,
        pending_predecessor_label=component['label'], predecessor_requires_completed_R419=True,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        parent_binary_sha256=control['sha256'], control_binary_sha256=control['sha256'], candidate_binary_sha256=candidate['sha256'],
        parent_hip_fatbin_sha256=oldbuild['hip_fatbin_sha256'], hip_fatbin_sha256=build['hip_fatbin_sha256'],
        build_receipt_sha256=sha(prep / 'build-receipt.json'), loaded_module_audit_sha256=sha(H / 'binding.json'),
        component_verification_sha256=sha(component_path), expected_image=images,
        control_score=two, candidate_score=four, query_reuse_by_arm={'OFF':2,'ON':4},
        candidate_requires_no_hc_override=True, carry_environment=None, control_carry_environment=None,
        loaded_image_scope_by_arm={'OFF':['parent','candidate'],'ON':['parent','candidate']},
        normal_selected_runtime_unchanged=receipt['selected_reference'],
        expected_counts_provenance='Selected R406 R407/R416 normal profiles: native96 score calls below8K,48carry calls per later chunk and matching original marks; unchanged early IQ2/native-late. Four-query source and C17 plan bind512rows/128score workgroups. No old timing reused.',
        reference_output_contract='All128 R407 selected-R406 warmup vectors, same original physical inputs, capacity and checkpoint protocol. No task-quality claim.')
    p['current_source_sha256'] = {name:sha(R/name) for name in sorted(set(base['current_source_sha256']) | set(build['source_sha256']))}
    p['source_sha256'] = p['current_source_sha256']
    p['candidate_policy'] = 'Selected normal R406 two-query carry versus R420 four-query carry with the same ordered F32 score, native rank/mark and unchanged request guard. Native HC and all other34 numerical images remain exact. C17 owns both launch plans; no diagnostic override or new precision reduction.'
    p['qualification'] = dict(scope='Six paired8K/16K/256K TG1 profiles, two full256K process warmups and four full256K ABBA walks;774frontiers/768full128output vectors. C1 AR/noMTP PP2048/chunk2048/TG128;capacity262273/YaRN2;RAM0/liveOFF/SSD0;fixed temporary checkpoint protocol.',
        numerics='All physical prefixes and complete output vectors compared with the hash-bound selected R406 witness and fresh control. R419 exact component arrays already passed; original precision/task quality stay separate.',
        launch='Exact selected whole scoring image and actual two/four launch grids at every512-query panel. Native score/mark below8K, unchanged mark, all unrelated kernel counts/geometry, early/native-late IQ2 and ordinary decode verified.',
        decision='Publish all128 cells, both paired signs and slow/warm samples, complete signed score+mark/other-kernel/overlap/gap/span ledgers. No minimum-gain veto, fitted cutoff or automatic default promotion.',
        limits='No new precision reduction, heavyweight model hash/copy/mutation, remote build/install/tuning/foreign cleanup, MTP resumption, deployment or future grant.',
        preparation='CPU draft; fresh R419 predecessor and live gates required before freeze/stage.')
    p['base_preparation_receipt'] = dict(path=str(receipt_path.relative_to(R)), sha256=sha(receipt_path))
    p['base_acceptance_receipt'] = dict(path=str(component_path.relative_to(R)), sha256=sha(component_path))
    files = {'qwen-control':control['path'], 'qwen-candidate':candidate['path'], 'tokens.json':base['local_inputs']['tokens.json']}
    for name in ('window_progress.py','expected-parent.hsaco','expected-candidate.hsaco','review.py','core-case.py',
                 'binding.json','reference-frontiers.json','storage-inspect.py','created-storage.json','walk-review.py','profile-review.py'):
        files[name] = str((H/name).relative_to(R))
    assert len(files) == 14
    p.update(local_inputs=files, staged_sha256={name:sha(R/path) for name,path in files.items()},
        runner_source_sha256=sha(H/'window-runner.py'), launcher_sha256=sha(H/'launch-window.py'),
        local_driver_sha256=sha(H/'drive-window.py'), external_checker_sha256=sha(H/'external-check.py'))
    (H/'draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(CPU_draft=True, frozen=False, admitted=False, control=control['sha256'], candidate=candidate['sha256'], cases=12)))


if __name__ == '__main__':
    main()
