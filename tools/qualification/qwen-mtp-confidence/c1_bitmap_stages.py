# SPDX-License-Identifier: MIT
"""Disjoint stage binding for the gfx1151 Qwen C1 TG1 tracers."""
import csv
from math import ceil
from collections import defaultdict

import c1_q4_quad_walk as base
from report import check

# Bind only the observed prefill launch set. Never infer a stage from a loose substring.
GROUPS = {
    "Attention": "AttentionScalarHeadQuadScatterAr AttentionScalarHeadTriple "
                 "AttentionScalarHeadTripleDenseFinalized AttentionScalarHeadTripleBitmapDpp "
                 "AttentionScalarHeadQuadScatter",
    "Attention preparation": "AttentionFixedShapeKernel RopeKernel",
    "Indexer": "IndexerQueryFloatCarry8Score PoolBlocksKernel SelectMarkKernel SelectScoreKernel StoreRowsKernel",
    "SSM input": "DenseF16SsmGrid4FixedKernel DenseF16SsmGrid4VectorWindowKernel",
    "SSM convolution": "SsmConvBoundaryKernel DenseF16AlphaBetaPackedOnlyKernel",
    "GDN": "GdnPrefillFull2048Panel16Kernel DenseF16GdnPanel16InputKernel",
    "HC down": "HcDownF16VecKernel HcDownFixedSurfaceKernel HcDownPackedPanel",
    "HC up": "HcScalarUpMixKernel",
    "HC mix": "HcMixEpilogueVec4Kernel HcQ4ResidualMoeKernel HcQ4ResidualPanelMix HcQ4ResidualProducer "
              "HcQ8NormViewMix HcQ8NormViewPanelMix HcQ8NormViewRegisterEvenProducer HcResidualInputReuse "
              "HcMixDeferredPanelKernel HcMixDeferredSsmPanelKernel",
    "HC combine and norm": "HcCombineVec4Kernel HcNormViewWithSsmPanel HcCombineMoeHalfDeferredNormKernel",
    "Residual injection": "Q4DimensionOwnerNextInject HcMoeHalfIssueFenceKernel HcMoeHalfResidualResume",
    "F16 GEMM": "DenseF16GEMMKernel",
    "Q8 projection": "W8A8BlockedWmmaGEMMKernel WKQuantA8BlockedWmmaGEMMKernel mul_mat_vec_q8",
    "Quantization": "QuantizeQ8TiledVec4Kernel quantize_q8_1",
    "Expert gate/up": "RoutedPairMixedWidthKernel RoutedIq2FixedBoundsKernel RoutedIq2FeatureWideKernel",
    "Expert packing": "PackQ2ScaledWaveRowsKernel",
    "Expert down": "RoutedDownWmmaZeroKernel RoutedQ2HalfStorageKernel",
    "Expert routing": "RouterTopKKernel RoutedPadBoundsKernel RoutedScatterKernel ExpertCountsKernel",
    "Shared expert": "SharedQ8PairKernel",
    "MoE epilogue": "MoeEpilogueVec4Kernel",
    "Embedding": "EmbedKernel",
    "PLE": "PleConvKernel PleGateKernel PleInjectKernel",
    "History shift": "HistoryShiftKernel",
    "Activation and norm": "RmsNormKernel SigmoidMulKernel SiluScaleKernel",
    "Copy and fill": "CopyKernel NarrowKernel __amd_rocclr_copyBuffer __amd_rocclr_fillBufferAligned"
}
BINDINGS = {kernel: group for group, names in GROUPS.items() for kernel in names.split()}


def stages(rows, span):
    check(len(BINDINGS) == sum(len(v.split()) for v in GROUPS.values()), "ambiguous symbol")
    result = base.trace.costs(rows, span)
    grouped = defaultdict(list)
    for r in rows:
        key = base.symbol(r)
        check(key in BINDINGS, "unmapped call "+key)
        grouped[BINDINGS[key]].append(base.trace.ssm.duration(r))
    result["stages"] = {name: dict(ns=sum(v), calls=len(v), p95_ns=sorted(v)[ceil(.95*len(v))-1])
                        for name, v in grouped.items()}
    check(sum(v["ns"] for v in result["stages"].values()) == result["device_ns"], "lost GPU time")
    return result


def difference(left, right):
    """Explain the entire change in a single non-overlapping device region."""
    check(set(left["stages"]) == set(right["stages"]), "different measured operations")
    delta = {}
    for key in left["stages"]:
        a, b = [v["stages"][key] for v in (left, right)]
        check(a["calls"] == b["calls"], "changed calls "+key)
        delta[key] = b["ns"]-a["ns"]
    span = right["span_ns"]-left["span_ns"]
    gaps = right["gaps_ns"]-left["gaps_ns"]
    check(sum(delta.values())+gaps == span, "unaccounted device delta")
    return dict(attention_ns=delta["Attention"], gaps_ns=gaps, span_ns=span,
                rest_ns=sum(delta.values())-delta["Attention"], stages_ns=delta)


def emit(data, file):
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow("mode arm frontier stage calls calls_per_token ns mean_ns p95_ns busy_pct span_ns gaps_ns".split())
    for mode, series in data["modes"].items():
        for arm, blocks in series["profiles"].items():
            for i, block in enumerate(blocks):
                for name, sample in sorted(block["stages"].items()):
                    count, ns = sample["calls"], sample["ns"]
                    writer.writerow([mode, arm, 2048*(i+1), name, count, count/2048, ns, f"{ns/count:.2f}",
                                     sample["p95_ns"], f'{100*ns/block["device_ns"]:.5f}',
                                     block["span_ns"], block["gaps_ns"]])
