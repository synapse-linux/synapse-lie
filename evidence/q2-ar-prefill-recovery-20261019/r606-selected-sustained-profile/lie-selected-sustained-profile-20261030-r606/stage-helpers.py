# SPDX-License-Identifier: MIT
import math,re
def base_family(name):
    if name.startswith('__amd_rocclr_'):
        return 'runtime buffer operations'
    if '::routed::' in name:
        return 'routed experts and preparation'
    if any(x in name for x in ('::hc::', '::hc_down::', 'HcScalarUpMixKernel',
                               'HcDownF16VecKernel', '::hc_mix::', 'HcQ8NormViewMix<')):
        return 'HC projection and mixing'
    if 'DenseF16GEMMKernel<' in name:
        args = re.search(r'DenseF16GEMMKernel<([^>]+)>', name)[1].split(', ')
        assert len(args) == 14
        if args[6] == 'true':
            return 'HC projection and mixing'
        return 'dense Q8/F16 matrix projection'
    if 'DenseF16SsmQ8AddressKernel<' in name or 'AttentionFixedShapeKernel<' in name:
        return 'dense Q8/F16 matrix projection'
    if any(x in name for x in ('::q8_gemm::', '::q8_wave64::',
                               '::vector::mul_mat_vec_q8', '::small::SmallGemmKernel',
                               '::(anonymous namespace)::SmallGemmKernel')):
        return 'Q8 and small dense projection'
    if '::f16_projection::' in name and 'SsmConvBoundaryKernel(' in name:
        return 'GDN and PLE recurrent state'
    if '::recurrent::' in name:
        return 'GDN and PLE recurrent state'
    if '::attention::' in name or 'IndexerQueryFloatCarry4Score(' in name:
        return 'attention and indexer'
    if '::RmsNormKernel(' in name:
        return 'normalization'
    if '::q8_stage::' in name or '::vector::quantize_q8_1<' in name:
        return 'Q8 activation quantization'
    if '::activations::' in name:
        return 'activation and casts'
    if '::RouterTopKKernel<' in name:
        return 'expert router'
    if '::ExpertCountsKernel(' in name or '::MoeEpilogueVec4Kernel<' in name:
        return 'expert counts and combine'
    if '::EmbedKernel(' in name:
        return 'embedding'
    raise ValueError('Unclassified reached kernel: ' + name)

def totals(rows):
    assert rows
    total = sum(end - start for start, end, _ in rows)
    union = 0
    latest = None
    for start, end in sorted((start, end) for start, end, _ in rows):
        if latest is None or start > latest:
            union += end - start
            latest = end
        elif end > latest:
            union += end - latest
            latest = end
    span = max(end for _, end, _ in rows) - min(start for start, _, _ in rows)
    assert 0 < union <= total and span >= union
    return dict(kernel_ns=total, union_ns=union, span_ns=span,
                gap_ns=span - union, overlap_ns=total - union)

def family(name):
    if '::planar::PackQ8PlanarKernel('in name:return 'one-time model preparation'
    if '::moe_vector::'in name:return 'routed experts and preparation'
    if 'Q8PlanarVocabularyKernel('in name:return 'Q8 and small dense projection'
    if '::MoeEpilogueKernel('in name:return 'expert counts and combine'
    return base_family(name)
