# SPDX-License-Identifier: MIT
"""Freeze a reviewed algorithm-gap inventory against the tested source identities.

This is source/receipt verification, not an automatic proof of algorithmic
equivalence. A successful audit must never promote numerical parity to algorithm
or execution parity. No upstream module is imported or executed, and no GPU,
model payload, build, service or network operation is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'third_party/tensorfold-v061-path/'
FAMILY = UPSTREAM + 'src/tensorfold/families/qwen4_exp/cuda/'
PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
RECIPE = '4c0dea8ebe93a1d445d6a716b5a38995ff6e9362'
SDK_MANIFEST = 'f5e67c148dcb45649cfe33c0f8a266aae1da84a533c329ac3649e325330e3c8a'
MODEL = 'docs/benchmarks/2026-10-05/model-cycle/model-qualified.json'
STATE_COMMENTS = [
    (' * With the original cycle constructor, current is PLE parity; decode uses the\n'
     ' * cycle-owned selected recurrent/conv loans rather than deriving them from it.\n', ''),
    (' * every recurrent/conv/PLE bank and advancing history/frontier together for\n'
     ' * the old eager constructor. Original cycle decode instead admits COMMITTING;\n'
     ' * poll completes acceptance before publishing history/PLE/frontier, retaining\n'
     ' * selected recurrent/conv banks and pending scratch as documented in\n'
     ' * cuda_qwen_cycle.h. No next window or close is allowed during COMMITTING.\n',
     ' * every recurrent/conv/PLE bank and advancing history/frontier together.\n'),
]

# Manually reviewed source findings. Anchors locate the concrete operations;
# their presence alone does not establish semantic equivalence. The complete
# containing files, upstream manifest and SDK manifest are bound in the output.
FINDINGS = [
    ('output-projection-reduction', 'execution-difference',
     'Decode output projections return FP32 split-K slices to HC upstream. '
     'Native linear-cycle and attention paths request reduced BF16 output; '
     'the cluster performs the reduction before HC consumes a mode-1 branch. '
     'The observed output equality does not accept this different fusion boundary.',
     [(FAMILY + 'forward.py', 'got = _mm(x, q, xs, b.branch[:R], b, reduce=False)'),
      (FAMILY + 'glue.py', 'elif MODE == 3 or MODE == 4:'),
      ('src/cuda_linear_cycle.c', 'lie_cuda_qmm_guarded_enqueue_summed(&a->output_projection'),
      ('src/cuda_linear_cycle_contract.c', 'w[1].mode=1;'),
      ('src/cuda_attn_block.c', 'lie_cuda_qmm_guarded_enqueue_summed(&a->output'),
      ('kernels/cuda/qmm_decode.cu', 'dispatch<false,true,true>(a,s,guard)')]),
    ('decode-attention-dispatch', 'execution-difference',
     'MultiDecoder constructs attn_multi.Step even with one live stream. '
     'Native graph attention still binds one state and calls the single-state '
     'block; no native per-row stream/cache-table path is selected here.',
     [(FAMILY + 'multi.py', 'self.buf.attn_step = attn_multi.Step'),
      (FAMILY + 'attn_multi.py', 'def layer('),
      ('src/cuda_qwen_graph.c', 'lie_cuda_attn_layer_deferred_enqueue'),
      ('src/cuda_attn_block.c', 'lie_cuda_attn_prep_guard_enqueue')]),
    ('prefill-qsa-pool-and-launch-bounds', 'execution-difference',
     'Original pools the whole prompt piece once, then scores/selects/attends '
     'in ATT_ROWS=256 windows with context equal to each window end. Native '
     'tiled attention calls the combined pool+score operation for each window '
     'and retains the whole-piece context bound. This can select a different '
     'selection variant near its threshold despite identical selected IDs.',
     [(FAMILY + 'forward.py', 'for r0 in range(a0, a1, ATT_ROWS):'),
      (FAMILY + 'forward.py', 'context=ends)'),
      ('src/cuda_attn_block.c', 'lie_cuda_qsa_score_guarded_enqueue(&q,sticky,e)'),
      ('kernels/cuda/qsa_score.cu', 'pool<<<a->rows/4+2,32,0,stream>>>')]),
    ('long-qsa-selection-policy', 'execution-difference',
     'Both sources use ordered-F32 keys, 33 cutoff halvings below the register '
     'threshold and four radix passes above it. The current original chooses '
     'TB4096/8 warps for rows>=64 and TB8192/16 warps for smaller windows. '
     'Native tiled selection fixes TB4096/512 threads for both. Its listing '
     'also advances in 512-entry pieces rather than the original TB.',
     [(FAMILY + 'attention.py', 'tb, warps = (4096, 8) if rows >= 64 else (8192, 16)'),
      ('kernels/cuda/qsa_select.cu', 'constexpr unsigned THREADS=512;'),
      ('kernels/cuda/qsa_select.cu', 'tile+=4096'),
      ('kernels/cuda/qsa_select.cu', 'at+=THREADS')]),
    ('next-prompt-ple-read-ahead', 'execution-difference',
     'Original schedules the next prompt piece n-gram reads before computing '
     'the current piece. Native session jobs are for its admitted current '
     'window. Sixteen I/O workers do not establish the same read-ahead algorithm.',
     [(FAMILY + 'multi.py', 'def _read_ahead('),
      (FAMILY + 'forward.py', 'def read_ahead('),
      ('src/cuda_qwen_session.c', 'ple_job jobs[LIE_QWEN_MLX_PLE_LAYERS];')]),
    ('extra-validation-and-publication', 'intentional-difference-needs-accounting',
     'Native contracts add fault/finite validation and completion/credit '
     'publication. Preserve reactive ownership, cancellation and drain safety; '
     'inventory the extra operations independently of model arithmetic. '
     'Do not remove guards or attribute their cost without measurement.',
     [('kernels/cuda/attention.cu', '__syncthreads_or(bad)'),
      ('kernels/cuda/linear_cycle_check.cu', 'struct fields { field value[13]; };'),
      ('src/cuda_qwen_session.c', 'lie_cuda_completion'),
      ('src/generation.c', 'LIE_')]),
]

# Remaining coverage is explicit rather than silently marked "equal" by a
# whole-output witness. These are review obligations, not discovered failures.
REVIEW = [
    ('embedding-and-ple', ['glue.py', 'ngram.py', 'reader.py'],
     ['src/models/qwen_ngram.c', 'src/models/qwen_ple_io.c', 'src/cuda_ple.c', 'kernels/cuda/ple.cu']),
    ('qmm-packing-prefill-and-decode', ['qmm.py', 'weights.py'],
     ['src/cuda_qmm_contract.c', 'kernels/cuda/qmm_prefill.cu', 'kernels/cuda/qmm_decode.cu']),
    ('hc-precision-fusion-and-eligibility', ['forward.py', 'hc_fused.py', 'hc_upmix.py', 'hc_check.py'],
     ['src/cuda_hc.c', 'src/cuda_hc_prompt.c', 'src/cuda_hc_selfcheck.c', 'kernels/cuda/hc.cu', 'kernels/cuda/hc_fused.cu']),
    ('gdn-prefill-chain-and-pending-tree', ['forward.py', 'gdn_multi.py', 'gdn_io.py'],
     ['src/cuda_gdn.c', 'src/cuda_gdn_cycle.c', 'src/cuda_qwen_cycle.c', 'src/cuda_linear_cycle.c']),
    ('attention-prep-kv-quantization-rope', ['glue.py', 'kvquant.py', 'kvcache.py'],
     ['kernels/cuda/attn_prep.cu', 'src/cuda_attn_prep_contract.c']),
    ('qsa-score-and-attention-reductions', ['attention.py', 'attn_multi.py'],
     ['kernels/cuda/qsa_score.cu', 'kernels/cuda/attention.cu']),
    ('moe-routing-grouping-and-experts', ['forward.py', 'state.py'],
     ['src/cuda_qwen_graph_contract.c', 'kernels/cuda/moe.cu', 'kernels/cuda/experts.cu', 'kernels/cuda/experts_prefill.cu']),
    ('head-and-device-sampling', ['forward.py', 'multi.py'],
     ['src/cuda_head.c', 'kernels/cuda/sampling.cu', 'src/sampling.c']),
    ('acceptance-bank-frontiers-and-reuse', ['forward.py', 'gdn_multi.py', 'multi.py', 'state.py'],
     ['src/cuda_qwen_state.c', 'src/cuda_qwen_cycle.c', 'src/cuda_gdn_cycle.c', 'src/pending_rows.c']),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(compiled):
    if digest(compiled) != SDK_MANIFEST:
        raise ValueError('Qualified SDK manifest identity differs')
    native = json.loads(compiled.read_text())
    manifest_path = ROOT / UPSTREAM / 'manifest.json'
    upstream = json.loads(manifest_path.read_text())
    if (upstream['source_pin'], upstream['recipe_pin']) != (PIN, RECIPE):
        raise ValueError('Frozen original pins differ')
    if upstream['first_party_numerical_changes'] or len(upstream['files']) != 815:
        raise ValueError('Complete original import identity differs')
    for name, expected in upstream['files'].items():
        if digest(ROOT / UPSTREAM / name) != expected:
            raise ValueError('Original file changed: ' + name)
    production = {name: value for name, value in native.items()
                  if name.startswith(('src/', 'include/', 'kernels/'))
                  or name in ('CMakeLists.txt', 'tools/cuda-bench.c')}
    comment_deltas = []
    for name, expected in production.items():
        if digest(ROOT / name) != expected:
            if name != 'include/lie/cuda_qwen_state.h':
                raise ValueError('Tested native source changed: ' + name)
            # Only the two exact documentation edits made after SDK admission
            # are allowed. Reconstruct and hash the whole SDK header; never
            # strip arbitrary comments or accept arbitrary source drift.
            original = (ROOT / name).read_text()
            for new, old in STATE_COMMENTS:
                if original.count(new) != 1:
                    raise ValueError('Exact state documentation delta differs')
                original = original.replace(new, old, 1)
            if hashlib.sha256(original.encode()).hexdigest() != expected:
                raise ValueError('State header differs beyond recorded comments')
            comment_deltas.append({'path': name, 'sdk_sha256': expected,
                                   'current_sha256': digest(ROOT / name),
                                   'exact_comment_edits': len(STATE_COMMENTS)})
    model = json.loads((ROOT / MODEL).read_text())
    if model['exit_code'] or not model['complete_model_qualified'] or model['fields_compared'] != 984:
        raise ValueError('Actual-model numerical evidence differs')
    if model['compiled_source_manifest_sha256'] != SDK_MANIFEST or model['complete_conversion_accepted']:
        raise ValueError('Model source/acceptance binding differs')
    sources = {}

    def source(name, anchor=None):
        path = ROOT / name
        text = path.read_text()
        actual = digest(path)
        expected = (upstream['files'].get(name[len(UPSTREAM):]) if name.startswith(UPSTREAM)
                    else production.get(name))
        if actual != expected:
            raise ValueError('Reviewed source outside qualified inventory: ' + name)
        sources[name] = actual
        result = {'path': name, 'sha256': actual}
        if anchor is not None:
            at = text.find(anchor)
            if at < 0:
                raise ValueError('Review anchor missing: ' + name + ': ' + anchor)
            result.update(line=text.count('\n', 0, at) + 1, anchor=anchor)
        return result

    findings = [{'id': name, 'status': status, 'finding': description,
                 'sources': [source(path, anchor) for path, anchor in refs]}
                for name, status, description, refs in FINDINGS]
    review = [{'id': name, 'status': 'complete-stage-review-open',
               'sources': [source(FAMILY + path) for path in original] + [source(path) for path in owned]}
              for name, original, owned in REVIEW]
    return {'schema': 'synapse-lie.algorithm-audit.v1',
            'scope': 'Source-bound reviewed gaps; not a proof of algorithmic equivalence or a GPU run',
            'source_pin': PIN, 'recipe_pin': RECIPE,
            'original_manifest_sha256': digest(manifest_path), 'original_files_verified': len(upstream['files']),
            'compiled_source_manifest_sha256': SDK_MANIFEST, 'native_production_files_verified': len(production),
            'native_exact_comment_deltas': comment_deltas,
            'numerical_receipt': {'path': MODEL, 'sha256': digest(ROOT / MODEL),
                                  'campaign_sha256': model['campaign_sha256'], 'fields': 984,
                                  'prompt_tokens': 131072, 'output_tokens': 256},
            'algorithmic_parity_accepted': False, 'execution_parity_accepted': False,
            'performance_comparison_acceptance_ready': False,
            'findings': findings, 'remaining_stage_review': review,
            'wider_engine_obligations': ['Batched/mixed forward and dynamic cache growth/reuse',
                                        'Single-slot CUDA graph capture/replay',
                                        'Non-greedy sampling and all supported model shapes'],
            'separate_fork_work': ['MTP', 'vision'],
            'reviewed_sources_sha256': sources, 'exit_code': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiled-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New result file; never overwritten')
    parser.add_argument('--require-parity', action='store_true', help='Return 1 while parity remains open')
    args = parser.parse_args()
    result = audit(args.compiled_manifest)
    result['tool_sha256'] = digest(Path(__file__).resolve())
    result['parity_required'] = args.require_parity
    result['exit_code'] = int(args.require_parity and not result['algorithmic_parity_accepted'])
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps({key: result[key] for key in ('original_files_verified', 'native_production_files_verified',
                                                 'algorithmic_parity_accepted', 'exit_code')}))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
