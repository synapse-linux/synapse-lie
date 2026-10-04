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
    args = parser.parse_args()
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
    runtime = [name for name in qualified if name.startswith(('src/', 'include/', 'kernels/'))
               or name in ('CMakeLists.txt', 'tools/cuda-bench.c')]
    for name in runtime:
        if digest(root / name) != qualified[name]:
            raise RuntimeError('Qualified native runtime differs: ' + name)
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
    controls = {}
    receipt_hashes = {}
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
    entries = []
    for name, upstream_names, native_names, status, description in bindings:
        upstream = {prefix + name: manifest['files'][prefix + name] for name in upstream_names}
        native = {name: digest(root / name) for name in native_names}
        entries.append(dict(component=name, original_sha256=upstream, native_sha256=native,
                            status=status, observation=description))
    result = {
        'schema': 'synapse-lie.tensorfold-execution-audit.v1',
        'scope': 'Static pinned source audit and saved GPU execution receipts; no new model forward or causal performance attribution',
        'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
        'original_files_verified': len(manifest['files']),
        'native_compiled_source_files_unchanged': len(runtime),
        'controls': controls, 'receipt_sha256': receipt_hashes,
        'native_qualification': 'qsa64' if args.qsa64 else 'preceding-qmm',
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
