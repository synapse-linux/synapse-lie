# SPDX-License-Identifier: MIT
"""Verify the activated HC source/receipts and rerun the immutable ancestor audit."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

CHANGES = sorted(['CMakeLists.txt', *['include/lie/cuda_' + n + '.h' for n in ('attn_layer', 'head', 'linear_layer', 'qwen_graph')],
                  *['src/cuda_' + n + '.c' for n in ('attn_layer', 'attn_layer_contract', 'head', 'head_contract',
                                                    'linear_contract', 'linear_layer', 'qwen_graph', 'qwen_graph_contract')]])
ADDITIONS = sorted(['include/lie/cuda_hc_check_rng.h', 'include/lie/cuda_hc_prompt.h',
                    'kernels/cuda/hc_check_rng.cu', 'kernels/cuda/hc_selfcheck.cu',
                    'src/cuda_hc_check_rng_contract.c', 'src/cuda_hc_prompt.c',
                    'src/cuda_hc_prompt_contract.c', 'src/cuda_hc_selfcheck.c', 'src/cuda_hc_selfcheck_internal.h'])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime(name):
    return name.startswith(('src/', 'include/', 'kernels/')) or name in ('CMakeLists.txt', 'tools/cuda-bench.c')


def validate_selfcheck(collection, witnesses, frozen):
    labels = {'tiled-words', 'scales', 'biases', 'act', 'normed'} | {
        'store-' + str(store) + '-' + side + '-' + output
        for store in (0, 1) for side in ('released', 'fused') for output in ('up', 'mixed', 'sums')
        if store or output != 'up'}
    if len(witnesses) != 180 or set(collection['comparison_reports']) != {'ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck'}:
        raise RuntimeError('Complete original self-check witness scope differs')
    for suffix, report in collection['comparison_reports'].items():
        fields = report['fields']
        if len(fields) != 30 or {(v['rows'], v['name']) for v in fields} != {(r, n) for r in (17, 32) for n in labels}:
            raise RuntimeError('Original self-check field coverage differs')
        for field in fields:
            name = 'fields-' + suffix + '/rows-' + str(field['rows']) + '-' + field['name'] + '.bin'
            original = frozen['fixture_manifest']['rows-' + str(field['rows']) + '-' + field['reference'] + '.bin']
            witness = witnesses[name]
            if (not field['exact'] or field['first_mismatch'] != field['bytes'] or field['bytes'] != original['bytes']
                    or (witness['bytes'], witness['sha256']) != (original['bytes'], original['sha256'])):
                raise RuntimeError('Actual HC self-check bytes differ from unchanged original')
            if collection['files']['native-hc-prompt-qualification-r2/' + name] != original['sha256']:
                raise RuntimeError('Actual self-check raw bytes are unbound')
        complete = report['completion']
        decision = report['qualification']
        if (complete['exit_code'], complete['fields_exact'], complete['private_draws'], complete['comparison_rounds'], complete['guard_cases']) != (0, 30, 7, 4, 6) or not complete['device_decision_cached']:
            raise RuntimeError('Original preparation/cache completion differs')
        if (decision['passed'], decision['checked'], decision['cached'], decision['mismatch'], decision['backend_failed'], decision['unequal']) != (1, 1, 0, 0, 0, 0):
            raise RuntimeError('Original self-check decision differs')
        guards = report['guards']
        if len(guards) != 6 or {(v['rows'], v['value']) for v in guards} != {(r, v) for r in (512, 2048) for v in (1, 8, 2147483648)} or any(v['outputs_untouched'] != 9 or not v['operands_uninitialized'] or not v['guard_preserved'] for v in guards):
            raise RuntimeError('Actual production guard coverage differs')


def validate_controls(q, capture, fields, outputs, control, created, final):
    order = ['cpu-debug', 'cpu-release', 'cpu-asan', 'cuda-build', 'asan-driver-build',
             *['original-selfcheck-' + v for v in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck')]]
    if q['exit_code'] or [v['name'] for v in q['arms']] != order or any(v['exit_code'] for v in q['arms']):
        raise RuntimeError('Complete HC qualification arms differ')
    if (q['preceding_runtime_files_verified'], q['production_files_verified'], q['original_selfcheck_fields_exact'],
            q['guard_cases_passed'], q['raw_witnesses_verified']) != (183, 192, 30, 6, 180):
        raise RuntimeError('HC qualification coverage differs')
    if q['runtime_changes'] != CHANGES or q['runtime_additions'] != ADDITIONS:
        raise RuntimeError('HC runtime boundary differs')
    for key in ('actual_selfcheck_passed', 'process_device_cache_passed', 'original_numerical_kernels_preserved',
                'reactive_runtime_preserved', 'sources_and_artifacts_preserved'):
        if not q[key]:
            raise RuntimeError('HC qualification gate differs: ' + key)
    for value, order in ((capture, ['observer-build', 'native', 'original-v061']), (control, ['native', 'original-v061'])):
        if value['exit_code'] or [v['name'] for v in value['arms']] != order or any(v['exit_code'] for v in value['arms']):
            raise RuntimeError('Complete model controls differ')
        if (value['physical_prompt_tokens'], value['context_capacity'], value['chunk_limit'], value['output_tokens'],
                value['concurrency'], value['kv_bits'], value['native_io_workers']) != (131072, 262144, 2048, 256, 1, 8, 16):
            raise RuntimeError('Frozen physical workload differs')
        if value['compiled_runtime_files_identical'] != 192 or value['compiled_source_manifest_sha256'] != q['compiled_source_manifest_sha256']:
            raise RuntimeError('Model compiled source differs')
        if value['qualified_artifacts_sha256'] != q['artifacts_sha256'] or value['native_executable_sha256'] != q['artifacts_sha256']['synapse-lie-bench']:
            raise RuntimeError('Model executable/artifact binding differs')
        if not value['prefill_upmix_model_selected'] or not value['sources_and_qualified_artifacts_preserved'] or not value['reactive_runtime_preserved']:
            raise RuntimeError('Model selection or preservation differs')
    if not capture['model_fusion_activation_qualified'] or capture['upmix_submissions'] != 6144:
        raise RuntimeError('Actual model activation coverage differs')
    for report, count in ((created, 0), (final, 6144)):
        if (report['passed'], report['checked'], report['cached'], report['mismatch'], report['backend_failed'], report['upmix_submissions']) != (1, 1, 0, 0, 0, count):
            raise RuntimeError('Model owner decision differs')
    if not capture['pending_last_recurrent_row_excluded'] or (capture['prefill_state_frontier'], capture['decode_input_frontier'],
            capture['decode_cache_frontier'], capture['captured_logit_vectors']) != (131072, 131326, 131327, 256):
        raise RuntimeError('Equivalent state/logit frontier differs')
    if (capture['fields_compared'], capture['exact_fields']) != (548, 548) or not all(capture[k] for k in ('all_fields_exact', 'all256_logits_equal', 'all256_outputs_equal')):
        raise RuntimeError('Complete model equality differs')
    rows = fields['fields']
    if len(rows) != 548 or len({v['name'] for v in rows}) != 548 or not fields['all_fields_exact'] or not fields['byte_equality_gate']:
        raise RuntimeError('Raw field coverage differs')
    if any(not v['exact'] or v['first_byte_mismatch'] is not None or v['native_sha256'] != v['original_sha256'] for v in rows):
        raise RuntimeError('A computed field differs')
    if outputs['count'] != 256 or not outputs['exact'] or any(len(outputs[k]) != 256 for k in ('native_ids', 'original_ids', 'device_selected_ids', 'retained_ids')):
        raise RuntimeError('Complete output coverage differs')
    if not outputs['native_ids'] == outputs['original_ids'] == outputs['device_selected_ids'] == outputs['retained_ids']:
        raise RuntimeError('Full generated token witnesses differ')
    if control['full_output_witnesses'] != 2 or not control['all_full_ids_equal'] or (control['warmups'], control['repetitions'],
            control['temperature'], control['seed'], control['top_k'], control['top_p']) != (0, 1, 0, 1234, 20, .95):
        raise RuntimeError('Uninstrumented AR control differs')
    for value in (q, capture, control):
        if value['errors'] or not value['ended_ns'] or not all(value[k] for k in ('gpu_free', 'reference_stopped', 'reference_configuration_preserved')):
            raise RuntimeError('Campaign completion/postflight differs')


def historical_audit(root, preceding, blobs):
    """No current-file exemptions: restore each ancestor byte in a separate view."""
    out = Path(tempfile.mkdtemp(prefix='native-hc-prompt-audit-history-', dir=root / 'evidence'))
    view = out / 'view'
    view.mkdir()
    ancestor = lambda name: subprocess.run(['git', 'show', '0867fc5:' + name], cwd=root, check=True, capture_output=True).stdout
    for name, expected in preceding.items():
        raw = blobs[name].encode() if name in blobs else (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raw = ancestor(name)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError('Cannot reconstruct the complete ancestor source: ' + name)
        target = view / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    rng = json.loads((root / 'docs/benchmarks/2026-10-04/dgx-hc-check-rng/source.json').read_text())
    for name, expected in rng['manifest'].items():
        if sha(root / name) != expected:
            raise RuntimeError('Qualified private RNG source differs: ' + name)
        target = view / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    for name in ('CMakeLists.txt', 'tools/tensorfold-execution-audit.py'):
        (view / name).write_bytes(ancestor(name))
    build = json.loads((root / 'docs/benchmarks/2026-10-04/dgx-hc-check-rng/build-definition.json').read_text())
    if sha(view / 'CMakeLists.txt') != build['current_sha256'] or sha(view / 'tools/tensorfold-execution-audit.py') != 'aa07cc4715367474f41b250476ae0b42bc18a89f0b52ac206c1a3b18304929a9':
        raise RuntimeError('Immutable ancestor build/auditor differs')
    def link_missing(source, target):
        for path in source.iterdir():
            destination = target / path.name
            if not destination.exists():
                destination.symlink_to(path, target_is_directory=path.is_dir())
            elif destination.is_dir() and not destination.is_symlink():
                link_missing(path, destination)
    for name in ('tools', 'tests', 'third_party'):
        link_missing(root / name, view / name)
    for name in ('docs', 'evidence'):
        (view / name).symlink_to(root / name, target_is_directory=True)
    argv = ['python3', '-B', str(view / 'tools/tensorfold-execution-audit.py'), '--hc-check-rng', '--output', str(out / 'audit.json')]
    run = subprocess.run(argv, capture_output=True)
    (out / 'stdout.log').write_bytes(run.stdout)
    (out / 'stderr.log').write_bytes(run.stderr)
    receipt = dict(exit_code=run.returncode, command=argv, ancestor_commit='0867fc5',
                   preceding_source_files_reconstructed=len(preceding), preceding_runtime_files_reconstructed=183,
                   ancestor_auditor_sha256=sha(view / 'tools/tensorfold-execution-audit.py'))
    (out / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if run.returncode:
        raise RuntimeError('Complete historical gate failed; inspect ' + str(out / 'stderr.log'))
    return json.loads((out / 'audit.json').read_text()), dict(receipt, result_sha256=sha(out / 'result.json'), audit_sha256=sha(out / 'audit.json'))


def verify(root):
    d = root / 'docs/benchmarks/2026-10-04/dgx-hc-prompt'
    load = lambda name: json.loads((d / name).read_text())
    bindings = load('receipt-bindings.json')
    if bindings['exit_code']:
        raise RuntimeError('HC receipt bindings failed')
    for name, expected in bindings['files_sha256'].items():
        if sha(d / name) != expected:
            raise RuntimeError('HC receipt differs: ' + name)
    q = load('qualification.json')
    previous = json.loads((root / 'docs/benchmarks/2026-10-04/dgx-hc-tiled-loader/compiled-source.json').read_text())
    compiled = dict(previous)
    sources = [json.loads((root / 'docs/benchmarks/2026-10-04/dgx-hc-check-rng/source.json').read_text()), load('test-source.json'), load('source.json')]
    for source, count in zip(sources, (7, 9, 20)):
        capsule = hashlib.sha256(json.dumps(source['manifest'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]
        if len(source['manifest']) != count or source['capsule'] != capsule:
            raise RuntimeError('HC source capsule scope differs')
        for name, expected in source['manifest'].items():
            if sha(root / name) != expected:
                raise RuntimeError('Qualified source differs: ' + name)
        compiled.update(source['manifest'])
    if compiled != load('compiled-source.json') or len(compiled) != 421 or sha(d / 'compiled-source.json') != q['compiled_source_manifest_sha256']:
        raise RuntimeError('Complete compiled source binding differs')
    for name, expected in compiled.items():
        if sha(root / name) != expected:
            raise RuntimeError('Current compiled source differs: ' + name)
    old_runtime = {n for n in previous if runtime(n)}
    new_runtime = {n for n in compiled if runtime(n)}
    if (len(old_runtime), len(new_runtime)) != (183, 192) or sorted(n for n in old_runtime if previous[n] != compiled[n]) != CHANGES or sorted(new_runtime - old_runtime) != ADDITIONS:
        raise RuntimeError('Complete runtime boundary differs')
    blobs = load('preceding-runtime-blobs.json')
    if set(blobs) != set(CHANGES) or any(hashlib.sha256(raw.encode()).hexdigest() != previous[name] for name, raw in blobs.items()):
        raise RuntimeError('Preceding runtime reconstruction differs')
    capture = load('capture.json')
    control = load('128k-control.json')
    validate_controls(q, capture, load('field-comparison.json'), load('output-comparison.json'), control, load('hc-created.json'), load('hc-final.json'))
    if control['activation_report_sha256'] != sha(d / 'capture.json') or capture['hc_created_report_sha256'] != sha(d / 'hc-created.json') or capture['hc_final_report_sha256'] != sha(d / 'hc-final.json'):
        raise RuntimeError('Same-binary activation gate differs')
    frozen_path = root / 'docs/benchmarks/2026-10-04/dgx-prefill-upmix/primitive.json'
    if q['frozen_original_report_sha256'] != sha(frozen_path) or q['field_manifest_sha256'] != sha(d / 'selfcheck-field-manifest.json'):
        raise RuntimeError('Frozen original self-check binding differs')
    validate_selfcheck(load('qualification-collection.json'), load('selfcheck-field-manifest.json'), json.loads(frozen_path.read_text()))
    activation = load('activation-manifest.json')
    if len(activation) != 1352:
        raise RuntimeError('Complete raw activation coverage differs')
    archives = {side: load(side + '-collection.json')['files'] for side in ('native', 'original')}
    for field in load('field-comparison.json')['fields']:
        for side in ('native', 'original'):
            name = side + '-activations/' + field['name']
            if activation[name] != field[side + '_sha256'] or archives[side]['native-hc-prompt-state-logits-r1/' + name] != activation[name]:
                raise RuntimeError('Computed field raw witness is unbound')
    for name in ('model-source.json', 'collector-source.json'):
        for path, expected in load(name)['manifest'].items():
            if sha(root / path) != expected:
                raise RuntimeError('Qualification observer/controller differs: ' + path)
    members = 0
    for arm in ('qualification', 'native', 'original', 'performance'):
        collection, post, transport, local = [load(arm + '-' + n + '.json') for n in ('collection', 'postflight', 'download', 'members')]
        if any(v['exit_code'] for v in (collection, post, transport, local)) or collection['production_files_verified'] != 192 or collection['compiled_source_manifest_sha256'] != q['compiled_source_manifest_sha256']:
            raise RuntimeError('Archive qualification/source binding differs')
        if any(v['archive_sha256'] != collection['archive_sha256'] or v['archive_bytes'] != collection['archive_bytes'] for v in (post, transport, local)) or local['members_verified'] != collection['files_verified']:
            raise RuntimeError('Every-member archive binding differs')
        if collection['qualified_artifacts_sha256'] != q['artifacts_sha256'] or post['qualified_artifacts_sha256'] != q['artifacts_sha256']:
            raise RuntimeError('Archive executable binding differs')
        if not all(post[k] for k in ('gpu_free', 'reference_stopped', 'reference_configuration_preserved')) or post['owned_identities_absent'] != collection['owned_identities_absent'] + 1:
            raise RuntimeError('Independent process retirement differs')
        members += local['members_verified']
    historical, history_receipt = historical_audit(root, previous, blobs)
    for entry in historical['entries']:
        if entry['component'] == 'prefill-hc-upmix':
            entry.update(status='original-selfcheck-selected-full128k-byte-qualified', observation='Actual6144 upmix submissions; all548 state/logit fields and256 outputs exact. Remaining original execution branches and performance acceptance stay open.')
        if entry['component'] == 'hc-private-selfcheck-inputs':
            entry.update(status='original-inputs-and-model-preparation-qualified', observation='Original private inputs feed the activated once-per-device self-check with released fallback; no inference wait, allocation or new thread.')
    historical.update(native_qualification='hc-prompt-activated-model128k', native_compiled_source_files_verified=192,
                      current_compiled_source_files_verified=421, runtime_changes_since_hc_loader=CHANGES, runtime_additions_since_hc_loader=ADDITIONS,
                      native_runtime_files_unchanged_since_hc_loader=170,
                      complete_historical_gate=history_receipt, hc_prompt_receipt_sha256=bindings['files_sha256'],
                      archived_members_verified=members, conversion_one_to_one_accepted=False, performance_accepted=False)
    historical['current_numerical_gates'].update(prefill_upmix_model_selected=True, prefill_upmix_performance_measured=True)
    historical['current_numerical_gates']['hc_prompt'] = dict(selfcheck_fields_exact=30, guard_cases_passed=6, private_draws=7,
                                                            model_upmix_submissions=6144, fields_exact=548, logits_exact=256, output_ids_exact=256,
                                                            current_performance_control=load('timing-summary.json'))
    return historical
