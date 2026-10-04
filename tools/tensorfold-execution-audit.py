# SPDX-License-Identifier: MIT
"""Audit the frozen conversion against source and saved GPU execution receipts."""
from pathlib import Path
import argparse
import hashlib
import json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qsa64', action='store_true', help='Audit the qualified QSA64 restoration and actual128K numerical failure gate')
    parser.add_argument('--router', action='store_true', help='Audit the subsequent original router rounding and actual4K recapture')
    parser.add_argument('--state-logits', action='store_true', help='Audit full256 logits and equivalent128K state frontiers after router restoration')
    parser.add_argument('--prefill-upmix', action='store_true', help='Also audit the independently qualified dormant prefill HC primitive and its explicit CMake additions')
    parser.add_argument('--hc-tiled-loader', action='store_true', help='Also verify the qualified HC tiled/fragment loader and its complete rebuilt source binding')
    args = parser.parse_args()
    args.prefill_upmix = args.prefill_upmix or args.hc_tiled_loader
    args.state_logits = args.state_logits or args.prefill_upmix
    args.router = args.router or args.state_logits
    args.qsa64 = args.qsa64 or args.router
    root = Path(__file__).resolve().parents[1]
    original = root / 'third_party/tensorfold-v061-path'
    manifest = json.loads((original / 'manifest.json').read_text())
    if manifest['source_pin'] != '17c73e189f5e6a5304cda7ea37f086f9c49b4788':
        raise RuntimeError('Original engine pin differs')
    if manifest['recipe_pin'] != '4c0dea8ebe93a1d445d6a716b5a38995ff6e9362':
        raise RuntimeError('Original recipe pin differs')
    for name, expected in manifest['files'].items():
        if digest(original / name) != expected:
            raise RuntimeError('Complete original source differs: ' + name)
    native_manifest = root / ('evidence/native-qsa-layout-r1/capsule/source-manifest.json' if args.qsa64 else 'evidence/native-qmm-frontier-r1/capsule/source-manifest.json')
    qualified = json.loads(native_manifest.read_text())
    router_gate = None
    if args.router:
        router_root = root / 'docs/benchmarks/2026-10-04/dgx-router-rounding'
        router_gate = json.loads((router_root / 'qualification.json').read_text())
        if router_gate['exit_code'] or len(router_gate['arms']) != 13 or any(v['exit_code'] for v in router_gate['arms']) or router_gate['runtime_changes'] != ['kernels/cuda/moe.cu']:
            raise RuntimeError('Router arithmetic qualification differs')
        source = json.loads((root / 'evidence/native-router-qualification-r1/source.json').read_text())
        if router_gate['source_files_verified'].get(source['capsule']) != 3:
            raise RuntimeError('Router source capsule binding differs')
        qualified['kernels/cuda/moe.cu'] = source['manifest']['kernels/cuda/moe.cu']
    preceding_runtime = [name for name in qualified if name.startswith(('src/', 'include/', 'kernels/'))
                         or name in ('CMakeLists.txt', 'tools/cuda-bench.c')]
    loader_changes = []
    if args.hc_tiled_loader:
        loader_root = root / 'docs/benchmarks/2026-10-04/dgx-hc-tiled-loader'
        bindings = json.loads((loader_root / 'receipt-bindings.json').read_text())
        if bindings['exit_code']:
            raise RuntimeError('HC loader receipt bindings were not verified')
        for name, expected in bindings['files_sha256'].items():
            if digest(loader_root / name) != expected:
                raise RuntimeError('HC loader receipt changed: ' + name)
        loader = json.loads((loader_root / 'qualification.json').read_text())
        loader_source = json.loads((loader_root / 'source.json').read_text())
        candidate_source = json.loads((root / 'docs/benchmarks/2026-10-04/dgx-prefill-upmix/source.json').read_text())
        loader_changes = sorted(('CMakeLists.txt', 'include/lie/weights.h', 'include/lie/qwen_hc_weights.h',
                                 'include/lie/cuda_qwen_weights.h', 'src/models/qwen_hc_weights.c',
                                 'src/models/qwen_model_weights.c', 'src/cuda_qwen_weights.c'))
        if loader['exit_code'] or len(loader['arms']) != 14 or any(v['exit_code'] for v in loader['arms']):
            raise RuntimeError('HC layout qualification arms differ')
        if loader['runtime_changes'] != loader_changes or loader['preceding_runtime_files_verified'] != 179 or loader['production_files_verified'] != 183:
            raise RuntimeError('HC loader runtime boundary differs')
        if len(loader_source['manifest']) != 14 or not loader['capsule'].endswith('/' + loader_source['capsule']) or loader['source_files_verified'].get(loader['capsule']) != 14:
            raise RuntimeError('HC loader source capsule differs')
        if loader['preceding_artifacts_sha256'] != router_gate['artifacts_sha256'] or loader['prefill_upmix_model_selected'] or not loader['sources_and_artifacts_preserved']:
            raise RuntimeError('HC loader artifact or selection binding differs')
        compiled = dict(qualified)
        compiled.update(candidate_source['manifest'])
        compiled.update(loader_source['manifest'])
        compiled_path = loader_root / 'compiled-source.json'
        if compiled != json.loads(compiled_path.read_text()) or digest(compiled_path) != loader['compiled_source_manifest_sha256']:
            raise RuntimeError('Full rebuilt HC loader source differs')
        if sorted(name for name in preceding_runtime if compiled[name] != qualified[name]) != loader_changes:
            raise RuntimeError('Unexpected preceding runtime modification')
        added_runtime = {name for name in compiled if name not in qualified and name.startswith(('src/', 'include/', 'kernels/'))}
        if added_runtime != {'src/affine4_tiled.c', 'src/cuda_hc_prefill_contract.c', 'include/lie/cuda_hc_prefill.h', 'kernels/cuda/hc_prefill_upmix.cu'}:
            raise RuntimeError('Unexpected added runtime source')
        for name, expected in loader_source['manifest'].items():
            if digest(root / name) != expected:
                raise RuntimeError('Qualified HC loader source differs: ' + name)
        qualified = compiled
    runtime = [name for name in qualified if name.startswith(('src/', 'include/', 'kernels/'))
               or name in ('CMakeLists.txt', 'tools/cuda-bench.c')]
    reconstructed_build_files = []
    for name in runtime:
        if digest(root / name) != qualified[name]:
            if not args.prefill_upmix or name != 'CMakeLists.txt':
                raise RuntimeError('Qualified native runtime differs: ' + name)
            # Accept only these exact additive, unlinked candidate targets.
            # Reconstruct and hash the entire preceding qualified build file;
            # this is not a wildcard exemption for source/build differences.
            additions = (
                'add_library(lie_cuda_hc_prefill_contract STATIC src/cuda_hc_prefill_contract.c)\n'
                'target_include_directories(lie_cuda_hc_prefill_contract PUBLIC include)\n',
                '  # Independently qualified candidate; the model executor does not select it.\n'
                '  add_library(lie_cuda_hc_prefill_candidate STATIC kernels/cuda/hc_prefill_upmix.cu)\n'
                '  set_target_properties(lie_cuda_hc_prefill_candidate PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES 121)\n'
                '  target_compile_options(lie_cuda_hc_prefill_candidate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)\n'
                '  target_include_directories(lie_cuda_hc_prefill_candidate PRIVATE include kernels/cuda)\n'
                '  target_link_libraries(lie_cuda_hc_prefill_candidate PUBLIC lie_cuda_hc_prefill_contract CUDA::cudart)\n',
                '  add_executable(test-hc-prefill-upmix-contract tests/test_hc_prefill_upmix_contract.c)\n'
                '  target_link_libraries(test-hc-prefill-upmix-contract PRIVATE lie_cuda_hc_prefill_contract)\n'
                '  add_test(NAME hc-prefill-upmix-contract-cpu COMMAND test-hc-prefill-upmix-contract)\n',
            )
            text = (root / name).read_text()
            for addition in additions:
                if text.count(addition) != 1:
                    raise RuntimeError('Exact isolated candidate build additions differ')
                text = text.replace(addition, '', 1)
            if hashlib.sha256(text.encode()).hexdigest() != qualified[name]:
                raise RuntimeError('Preceding production build reconstruction differs')
            reconstructed_build_files.append(name)
    evidence = root / ('evidence/native-qsa-layout-collection-r2/raw' if args.qsa64 else 'evidence/native-qmm-policy-collection-r1/raw')
    current_gates = {}
    if args.qsa64:
        qsa = json.loads((evidence / 'native-qsa-layout-r1/result.json').read_text())
        if qsa['exit_code'] or len(qsa['arms']) != 20 or any(arm['exit_code'] for arm in qsa['arms']) or qsa['production_changes'] != ['kernels/cuda/qsa_score.cu']:
            raise RuntimeError('QSA64 qualification differs')
        capture = json.loads((evidence / 'native-qsa-capture-r2/result.json').read_text())
        replay = json.loads((root / 'evidence/native-qsa-equal-input-collection-r2/raw/native-qsa-equal-input-r2/result.json').read_text())
        if replay['exit_code'] or replay['actual_score_values_per_arm'] != 393216 or not replay.get('selection_replayed') or any(arm['exit_code'] for arm in replay['arms']):
            raise RuntimeError('Actual-input score replay is incomplete')
        current_gates = {'qsa64_operator_exit_code': qsa['exit_code'], 'actual_equal_input_scores': replay['actual_score_values_per_arm'], 'actual_equal_input_selection_ids': 12 * 2048, 'actual_model_capture_exit_code': capture['exit_code'], 'actual_model_fields_exact': capture.get('all_fields_exact', False), 'actual_model_fields_compared': capture.get('fields_compared', 0)}
    if args.router:
        current_gates = {'preceding_qsa64_gates': current_gates}
        recapture = json.loads((router_root / 'prefix-after.json').read_text())
        if recapture['exit_code'] or not recapture['all_fields_exact'] or recapture['fields_compared'] != 921 or any(v['exit_code'] for v in recapture['arms']):
            raise RuntimeError('Actual4K router recapture differs')
        current_gates.update(router_operator_exit_code=router_gate['exit_code'],
                             actual_equal_input_router_weights=router_gate['actual_weights_compared_per_arm'],
                             actual_4k_fields_exact=True, actual_4k_fields_compared=921,
                             actual_4k_model_capture_exit_code=0)
        long_capture = json.loads((router_root / '128k-after.json').read_text())
        if long_capture['exit_code'] or not long_capture['all_fields_exact'] or long_capture['fields_compared'] != 72 or any(v['exit_code'] for v in long_capture['arms']):
            raise RuntimeError('Actual128K router recapture differs')
        full_control = json.loads((router_root / '128k-control.json').read_text())
        if full_control['exit_code'] or not full_control['all_full_ids_equal'] or full_control['full_output_witnesses'] != 2 or any(v['exit_code'] for v in full_control['arms']):
            raise RuntimeError('Fresh128K256-output control differs')
        current_gates.update(actual_128k_fields_exact=True, actual_128k_fields_compared=72,
                             actual_128k_model_capture_exit_code=0, actual_128k_all_256_output_ids_equal=True)
    if args.state_logits:
        state_root = root / 'docs/benchmarks/2026-10-04/dgx-state-logits'
        bindings = json.loads((state_root / 'receipt-bindings.json').read_text())
        if bindings['exit_code']:
            raise RuntimeError('State/logits receipt bindings were not verified')
        for name, expected in bindings['files_sha256'].items():
            if digest(state_root / name) != expected:
                raise RuntimeError('State/logits receipt changed: ' + name)
        gate = json.loads((state_root / 'capture.json').read_text())
        fields = json.loads((state_root / 'field-comparison.json').read_text())['fields']
        activation_manifest = json.loads((state_root / 'activation-manifest.json').read_text())
        source = json.loads((root / 'evidence/native-state-logits-upload-r1/source.json').read_text())
        if gate['exit_code'] or len(gate['arms']) != 3 or any(v['exit_code'] for v in gate['arms']):
            raise RuntimeError('Complete state/logits capture arms differ')
        if gate['compiled_runtime_files_identical'] != 179 or gate['production_files_changed'] or not gate['sources_and_qualified_artifacts_preserved']:
            raise RuntimeError('Read-only state/logits source binding differs')
        if gate['source_files_verified'].get(source['capsule']) != 3:
            raise RuntimeError('State/logits diagnostic capsule binding differs')
        for name, expected in source['manifest'].items():
            if digest(root / name) != expected:
                raise RuntimeError('Captured diagnostic source differs: ' + name)
        if gate['qualified_artifacts_sha256'] != router_gate['artifacts_sha256'] or gate['compiled_source_manifest_sha256'] != router_gate['compiled_source_manifest_sha256']:
            raise RuntimeError('State/logits qualification differs')
        if len(fields) != 548 or len(activation_manifest) != 1352 or not gate['all_fields_exact'] or not gate['all256_logits_equal'] or not gate['all256_outputs_equal']:
            raise RuntimeError('Full state/logits exact gate differs')
        expected_names = {f'logits-{i:03d}.bin' for i in range(256)}
        for kind in ('prefill', 'decode-input'):
            for layer in range(48):
                if layer % 4 != 3:
                    expected_names.update(f'{kind}-layer-{layer:02d}-{field}.bin' for field in ('recurrent', 'conv'))
        for kind in ('prefill', 'decode'):
            for layer in range(3, 48, 4):
                expected_names.update(f'{kind}-layer-{layer:02d}-{field}.bin' for field in ('k', 'v', 'ks', 'vs', 'ikc', 'pooled'))
            expected_names.update((kind + '-ple-tail.bin', kind + '-history.bin'))
        if {row['name'] for row in fields} != expected_names:
            raise RuntimeError('State/logits field coverage differs')
        for row in fields:
            if not row['exact'] or row['first_byte_mismatch'] is not None or row['native_sha256'] != row['original_sha256']:
                raise RuntimeError('Captured field is not exact: ' + row['name'])
            for side in ('native', 'original'):
                if activation_manifest[side + '-activations/' + row['name']] != row[side + '_sha256']:
                    raise RuntimeError('Captured field manifest binding differs')
        if (gate['prefill_state_frontier'], gate['decode_input_frontier'], gate['decode_cache_frontier']) != (131072, 131326, 131327) or not gate['pending_last_recurrent_row_excluded'] or gate['timings_usable']:
            raise RuntimeError('Equivalent state-frontier or timing scope differs')
        for side in ('native', 'original'):
            collection = json.loads((state_root / (side + '-collection.json')).read_text())
            postflight = json.loads((state_root / (side + '-postflight.json')).read_text())
            download = json.loads((state_root / (side + '-download.json')).read_text())
            members = json.loads((state_root / (side + '-members.json')).read_text())
            if any(value['exit_code'] for value in (collection, postflight, download, members)):
                raise RuntimeError('State/logits archival verification differs')
            if collection['arm'] != side or postflight['arm'] != side or collection['activation_files_verified'] != 1352 or postflight['owned_identities_absent'] != collection['owned_identities_absent'] + 1:
                raise RuntimeError('State/logits archive scope or retirement differs')
            if len({value['archive_sha256'] for value in (collection, postflight, download, members)}) != 1 or members['members_verified'] != collection['files_verified']:
                raise RuntimeError('State/logits archive transport/member binding differs')
            if collection['qualified_artifacts_sha256'] != gate['qualified_artifacts_sha256'] or not postflight['gpu_free'] or not postflight['reference_configuration_preserved']:
                raise RuntimeError('State/logits artifact/reference postflight differs')
        current_gates.update(actual_128k_full_logits_vectors_exact=256,
                             actual_128k_state_logits_fields_exact=548,
                             actual_128k_state_logits_bytes_compared=gate['captured_bytes'],
                             state_frontiers=(131072, 131326, 131327),
                             pending_last_original_recurrent_candidate_excluded=True)
    controls = {}
    receipt_hashes = {}
    if args.prefill_upmix:
        candidate_root = root / 'docs/benchmarks/2026-10-04/dgx-prefill-upmix'
        bindings = json.loads((candidate_root / 'receipt-bindings.json').read_text())
        if bindings['exit_code']:
            raise RuntimeError('Prefill primitive receipt bindings were not verified')
        for name, expected in bindings['files_sha256'].items():
            if digest(candidate_root / name) != expected:
                raise RuntimeError('Prefill primitive receipt changed: ' + name)
        candidate = json.loads((candidate_root / 'qualification.json').read_text())
        inputs = json.loads((candidate_root / 'primitive.json').read_text())
        source = json.loads((candidate_root / 'source.json').read_text())
        if candidate['exit_code'] or len(candidate['arms']) != 10 or any(v['exit_code'] for v in candidate['arms']):
            raise RuntimeError('Prefill primitive CPU/GPU qualification differs')
        if candidate['production_files_changed'] or candidate['production_model_selection'] or len(source['manifest']) != 7:
            raise RuntimeError('Independent candidate boundary differs')
        if candidate['source_files_verified'].get(candidate['capsule']) != 7 or not candidate['capsule'].endswith('/' + source['capsule']):
            raise RuntimeError('Primitive source capsule binding differs')
        for name, expected in source['manifest'].items():
            if digest(root / name) != expected:
                raise RuntimeError('Qualified candidate source differs: ' + name)
        if candidate['qualified_artifacts_sha256'] != router_gate['artifacts_sha256'] or candidate['compiled_source_manifest_sha256'] != router_gate['compiled_source_manifest_sha256']:
            raise RuntimeError('Preceding model artifact binding differs')
        if inputs['exit_code'] or inputs['cases_count'] != 12 or inputs['guards_count'] != 24 or len(inputs['fixture_manifest']) != 66:
            raise RuntimeError('Primitive original fixture coverage differs')
        if not inputs['original_unchanged_selfcheck_passed'] or not inputs['native_original_selfcheck_passed'] or inputs['tolerance'] != 0:
            raise RuntimeError('Unchanged original self-check differs')
        expected_cases = {(rows, store) for rows in (17, 32, 511, 512, 513, 2048) for store in (True, False)}
        if {(case['rows'], case['store_up']) for case in inputs['cases']} != expected_cases:
            raise RuntimeError('Primitive row/mode coverage differs')
        count = 0
        for case in inputs['cases']:
            if (case['dims'], case['streams'], case['low']) != (2560, 4, 320) or not case['input_bytes_preserved'] or not case['exact']:
                raise RuntimeError('Primitive input ownership or model geometry differs')
            if set(case['fields']) != ({'mixed', 'sums', 'up'} if case['store_up'] else {'mixed', 'sums'}):
                raise RuntimeError('Primitive output coverage differs')
            for row in case['fields'].values():
                if not row['exact'] or row['original_sha256'] != row['native_sha256']:
                    raise RuntimeError('Primitive exact bytes differ')
                count += 1
        if count != 30 or candidate['primitive_fields_exact'] != count or any(not row['passed'] for row in inputs['guards']):
            raise RuntimeError('Primitive field/guard gate differs')
        archive = [json.loads((candidate_root / name).read_text()) for name in ('collection.json', 'postflight.json', 'download.json', 'members.json')]
        if any(v['exit_code'] for v in archive) or len({v['archive_sha256'] for v in archive}) != 1:
            raise RuntimeError('Primitive archive verification differs')
        collection, postflight, _, members = archive
        if collection['files_verified'] != members['members_verified'] or collection['fixture_files_verified'] != 66 or postflight['owned_identities_absent'] != collection['owned_identities_absent'] + 1:
            raise RuntimeError('Primitive archival coverage or retirement differs')
        if postflight['qualified_artifacts_sha256'] != candidate['qualified_artifacts_sha256'] or not postflight['gpu_free'] or not postflight['reference_configuration_preserved']:
            raise RuntimeError('Primitive artifact/reference postflight differs')
        current_gates.update(prefill_upmix_primitive_fields_exact=count, prefill_upmix_original_selfcheck_passed=True,
                             prefill_upmix_model_selected=False, prefill_upmix_performance_measured=False)
        receipt_hashes.update({str(path.relative_to(root)): digest(path) for path in candidate_root.glob('*.json') if path.name != 'execution-audit.json'})
    if args.hc_tiled_loader:
        collection, postflight, download, members = [json.loads((loader_root / name).read_text())
                                                    for name in ('collection.json', 'postflight.json', 'download.json', 'members.json')]
        if any(v['exit_code'] for v in (collection, postflight, download, members)) or len({v['archive_sha256'] for v in (collection, postflight, download, members)}) != 1:
            raise RuntimeError('HC loader archive verification differs')
        if collection['original_layout_files_verified'] != 1164 or collection['files_verified'] != members['members_verified'] or postflight['owned_identities_absent'] != collection['owned_identities_absent'] + 1:
            raise RuntimeError('HC loader archival coverage or retirement differs')
        if postflight['artifacts_sha256'] != loader['artifacts_sha256'] or postflight['compiled_source_manifest_sha256'] != loader['compiled_source_manifest_sha256'] or not postflight['gpu_free'] or not postflight['reference_configuration_preserved']:
            raise RuntimeError('HC loader source/artifact postflight differs')
        reports = collection['comparison_reports']
        expected_reports = {'all97-host-packing', 'all97-host-asan', 'selected-device-loads', 'selected-device-asan',
                            'selected-device-memcheck', 'selected-device-initcheck', 'selected-device-racecheck', 'selected-device-synccheck'}
        if set(reports) != expected_reports:
            raise RuntimeError('HC loader actual comparison coverage differs')
        for name, row in reports.items():
            if row['exit_code'] or not row['all_fields_exact'] or row['fields'] != (1164 if name.startswith('all97-') else 108):
                raise RuntimeError('HC loader comparison differs: ' + name)
        current_gates.update(hc_layout_host_fields_exact=1164, hc_layout_selected_device_fields_exact=108,
                             hc_layout_original_connections=97, rebuilt_loader_model_forward_qualified=False,
                             rebuilt_loader_performance_measured=False)
        receipt_hashes.update({str(path.relative_to(root)): digest(path) for path in loader_root.glob('*.json') if path.name != 'execution-audit.json'})
    if args.state_logits:
        receipt_hashes.update({str(path.relative_to(root)): digest(path) for path in state_root.glob('*.json') if path.name != 'execution-audit.json'})
    for workload in ('prose', '128k'):
        attempt = evidence / (('native-qsa-layout-' if args.qsa64 else 'native-qmm-parity-') + workload + '-r1')
        record = json.loads((attempt / 'result.json').read_text())
        if record['exit_code'] or not record['all_full_ids_equal']:
            raise RuntimeError('Saved complete output control is not qualified')
        log_path = attempt / 'original-v061/command.log'
        log = log_path.read_text()
        execution = {
            'multi_decoder_eager': ', eager;' in log and '0 decode graphs captured' in log,
            'prefill_hc_write_norm_fusion': 'HC fusion self-check on cuda:0: passed; enabled' in log,
            'prefill_hc_upmix_fusion': 'HC upmix self-check on cuda:0: passed; enabled' in log,
        }
        if not all(execution.values()):
            raise RuntimeError('Saved original execution path differs')
        controls[workload] = dict(execution, prompt_tokens=record['physical_prompt_tokens'],
                                  full_output_witnesses=record['full_output_witnesses'])
        for path in (attempt / 'result.json', log_path, attempt / 'timing-summary.json'):
            receipt_hashes[str(path.relative_to(root))] = digest(path)
    prefix = 'src/tensorfold/families/qwen4_exp/cuda/'
    bindings = [
        ('prefill-hc-write-norm', ['forward.py', 'hc_fused.py', 'hc_check.py'],
         ['src/cuda_linear_layer.c', 'src/cuda_attn_layer.c', 'src/cuda_hc.c', 'kernels/cuda/hc.cu'],
         'open', 'Original enables one fused writeback/normalization launch; native uses separate launches.'),
        ('prefill-hc-upmix', ['forward.py', 'hc_upmix.py', 'hc_check.py'],
         ['src/cuda_hc.c', 'src/cuda_hc_contract.c', 'kernels/cuda/hc_fused.cu'],
         'open', 'Original enables fused prompt up/mix for rows >=512; native fusion eligibility excludes prefill.'),
        ('decode-qmm-dispatch', ['qmm.py'],
         ['src/cuda_qmm_contract.c', 'src/cuda_hc_contract.c'],
         'qualified-selected-model-shapes', 'Current PLE 1/4, output 8 and explicit HC 32 preserve recorded reduction order; arbitrary future shapes are not qualified.'),
        ('decode-moe-arithmetic', ['multi.py', 'forward.py'],
         ['src/cuda_qwen_graph_contract.c', 'src/cuda_linear_contract.c', 'src/cuda_attn_layer_contract.c'],
         'qualified-current-controls', 'Grouped BF16 expert arithmetic is independent of surrounding decode mode in both compared paths.'),
        ('cuda-graph-selection', ['engine.py', 'multi.py', 'graphs.py'],
         ['src/cuda_qwen_graph.c'],
         'matched-eager-controls-serial-graphs-open', 'The compared original has five slots and uses eager MultiDecoder; constructor graphs=True does not mean replay is active. Original serial replay is a separate unported path.'),
        ('ple-next-chunk-read-ahead', ['multi.py', 'forward.py'],
         ['src/cuda_qwen_session.c'],
         'open', 'Original can read ahead the next prompt chunk; native submits PLE reads for the current window. Equivalent overlap has not been qualified.'),
        ('batched-forward-and-memory', ['multi.py', 'forward.py', 'state.py'],
         ['src/cuda_qwen_graph.c', 'src/cuda_qwen_session.c', 'src/cuda_qwen_state.c'],
         'open', 'Original shares workspace and batches live rows with prompt passes; complete native GPU batch and matching growth/reuse are not yet qualified.'),
        ('pending-branch-and-hc-buffer-reuse', ['forward.py'],
         ['src/cuda_linear_layer.c', 'src/cuda_linear_contract.c', 'src/cuda_attn_layer_contract.c'],
         'open', 'Original defers a MoE branch to the next HC and uses its streams in place; native layers write the branch at layer exit and perform a separate mode-zero copy/PSS rebuild at the next layer entrance. Matching values does not accept this extra work as one-to-one.'),
        ('multi-deltanet-dispatch', ['multi.py', 'forward.py', 'gdn_multi.py'],
         ['src/cuda_qwen_graph_contract.c', 'src/cuda_gdn_block.c'],
         'open', 'Original MultiDecoder sets gdn_tables even with one live request and selects the multi/tree path; native uses the serial chain. Current output equality does not establish dispatch parity.'),
        ('multi-attention-dispatch', ['multi.py', 'forward.py', 'attn_multi.py'],
         ['src/cuda_qwen_graph_contract.c', 'src/cuda_attn_block.c'],
         'open', 'Original MultiDecoder sets attn_step even with one live request and selects multi attention; native uses its single-state attention block. Current output equality does not establish dispatch parity.'),
        ('prefill-qsa-and-attention-layout', ['attention.py'],
         ['kernels/cuda/qsa_score.cu', 'kernels/cuda/attention.cu'],
         'open', 'Original QSA scores use BB=64 with four warps; native launches eight score blocks per CTA with 128 threads. Prefill attention is a separately translated guarded kernel. Launch/layout parity and long-context intermediate equality remain open.'),
        ('state-and-completion', ['forward.py', 'multi.py'],
         ['src/cuda_qwen_state.c', 'src/cuda_qwen_session.c', 'src/generation.c'],
         'numerically-qualified-current-controls-execution-audit-open', 'C17 credit/cancel/readiness owns bounded transactions; matching token IDs does not prove identical launch/copy/commit cost.'),
    ]
    if args.qsa64:
        bindings = [(name, upstream, native, 'qsa-score-layout-qualified-full-frontier-open',
                     'Original and native score CTAs now use64 blocks/four warps;393216 actual equal-input scores are exact. Actual128K model query/pooled inputs and resulting selections differ, and attention/full-forward parity remains open.')
                    if name == 'prefill-qsa-and-attention-layout' else (name, upstream, native, status, description)
                    for name, upstream, native, status, description in bindings]
    if args.router:
        bindings = [(name, upstream, native, 'qsa-layout-and-actual-128k-fields-qualified-execution-open',
                     'Original64-block layout and original router instruction rounding restore all72 observed actual128K query/pooled/score/selection fields;256 AR outputs match. Complete attention/forward execution conversion and performance remain open.')
                    if name == 'prefill-qsa-and-attention-layout' else (name, upstream, native, status, description)
                    for name, upstream, native, status, description in bindings]
    if args.state_logits:
        bindings = [(name, upstream, native, 'full-logits-and-equivalent-state-qualified-execution-open',
                     'All256 complete BF16 logits and548 observed128K fields are exact, including full committed prompt caches and every linear layer input at frontier131326. Final original pending recurrent candidate is excluded. Matching state values does not accept extra launches/copies or original multi dispatch replacement.')
                    if name == 'state-and-completion' else (name, upstream, native, status, description)
                    for name, upstream, native, status, description in bindings]
    if args.hc_tiled_loader:
        bindings = [(name, upstream, native, status, 'Preceding router artifacts only; the loader rebuild has no new full model control. ' + description)
                    if name == 'state-and-completion' else (name, upstream, native, status, description)
                    for name, upstream, native, status, description in bindings]
    entries = []
    for name, upstream_names, native_names, status, description in bindings:
        upstream = {prefix + name: manifest['files'][prefix + name] for name in upstream_names}
        native = {name: digest(root / name) for name in native_names}
        entries.append(dict(component=name, original_sha256=upstream, native_sha256=native,
                            status=status, observation=description))
    if args.router:
        entries.append(dict(component='router-weight-instruction-rounding',
                            original_sha256={'src/tensorfold/cuda/moe.py': manifest['files']['src/tensorfold/cuda/moe.py']},
                            native_sha256={'kernels/cuda/moe.cu': digest(root / 'kernels/cuda/moe.cu')},
                            status='actual-equal-input-and-4k-fields-qualified',
                            observation='Original ex2.approx.f32/div.full.f32 restored before BF16 weights;22528 actual weights/IDs and921 model4K fields exact. Full execution/performance and long-context acceptance remain separate.'))
    if args.hc_tiled_loader:
        entries.append(dict(component='hc-tiled-fragment-loading',
                            original_sha256={prefix + name: manifest['files'][prefix + name] for name in ('weights.py', 'qmm.py')},
                            native_sha256={name: digest(root / name) for name in ('src/affine4_tiled.c', 'src/cuda_qwen_weights.c', 'src/models/qwen_model_weights.c')},
                            status='actual-weight-layout-and-selected-device-loading-qualified',
                            observation='All97 HC connections/1164 planes and selected108 CUDA planes are exact. Original tiled words and unpadded group-major BF16 parameters coexist with fragment loans; admission includes both. Dormant fusion and new full model/performance controls remain open.'))
    result = {
        'schema': 'synapse-lie.tensorfold-execution-audit.v1',
        'scope': 'Static pinned source audit and saved GPU execution receipts; no new model forward or causal performance attribution',
        'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
        'original_files_verified': len(manifest['files']),
        'native_compiled_source_files_unchanged': len(preceding_runtime) - int(args.router) - len(loader_changes),
        'native_compiled_source_files_verified': len(runtime),
        'native_diagnostic_production_files_unchanged_after_router': len(preceding_runtime) if args.state_logits else None,
        'preceding_build_files_verified_by_exact_addition_removal': reconstructed_build_files,
        'independent_prefill_upmix_source_files_verified': 7 if args.prefill_upmix else 0,
        'runtime_changes_since_qsa64': (['kernels/cuda/moe.cu'] if args.router else []) + loader_changes,
        'controls': controls, 'receipt_sha256': receipt_hashes,
        'native_qualification': 'qsa64-router' if args.router else 'qsa64' if args.qsa64 else 'preceding-qmm',
        'controls_are_preceding_router_baseline': args.router,
        'model_controls_precede_hc_loader_rebuild': args.hc_tiled_loader,
        'current_numerical_gates': current_gates,
        'conversion_one_to_one_accepted': False,
        'performance_accepted': False,
        'entries': entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('original_files_verified',
          'native_compiled_source_files_unchanged', 'conversion_one_to_one_accepted', 'performance_accepted')}))


if __name__ == '__main__':
    main()
