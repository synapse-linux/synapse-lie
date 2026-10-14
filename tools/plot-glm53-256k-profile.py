#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot the saved 256K GLM kernel-only diagnostic, never a canonical rate curve."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "synapse-lie-glm53-256k-r1"
import matplotlib.pyplot as plt


def plot(stage_path, depth_path, output_base):
    stage = json.loads(stage_path.read_text())
    depth = json.loads(depth_path.read_text())
    if (stage["schema"] != "synapse-lie.glm53-kernel-stage-trace.v1" or
            depth["schema"] != "synapse-lie.glm53-index-depth-trace.v2" or
            stage["trace_sha256"] != depth["trace_sha256"] or
            stage["prompt_tokens"] != depth["prompt_tokens"] or
            stage["prompt_tokens"] != 262144 or
            stage["same_input_and_output_ids"] is not True):
        raise ValueError("Mismatched 256K GLM trace reports")

    chunks = stage["by_prefill_chunk"]
    x = [row["prompt_depth_tokens"] / 1024 for row in chunks]
    totals = [sum(row["stage_kernel_sum_ns"].values()) / 1e9 for row in chunks]
    index_names = {"DSA index F32 query packing", "DSA index WMMA scores",
                   "DSA parallel selection", "DSA index refinement key maximum",
                   "DSA index refinement bounded threshold", "DSA index exact refinement"}
    index = [sum(value for name, value in row["stage_kernel_sum_ns"].items()
                 if name in index_names) / 1e9 for row in chunks]
    selector = [row["stage_kernel_sum_ns"].get("DSA parallel selection", 0) / 1e9
                for row in chunks]
    top = stage["phases"]["prefill"]["stages"][:10]
    labels = [row["name"] for row in top][::-1]
    seconds = [row["duration_ns"] / 1e9 for row in top][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.7),
                             gridspec_kw={"width_ratios": [1.12, 1]})
    fig.patch.set_facecolor("#f8fafc")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
        ax.set_axisbelow(True)
    ax = axes[0]
    ax.plot(x, totals, color="#172554", linewidth=2.1, label="Tutti i kernel")
    ax.plot(x, index, color="#ea580c", linewidth=2.0,
            label="Indice: punteggio + raffinamento + selezione")
    ax.plot(x, selector, color="#16a34a", linewidth=1.5,
            label="Solo selezione top-k")
    ax.axvline(128, color="#64748b", linestyle="--", linewidth=1.2)
    ax.text(130, max(totals) * .95, "128K: selettore streaming",
            fontsize=8, color="#475569", va="top")
    ax.set(xlim=(2, 256), ylim=(0, max(totals) * 1.08),
           xlabel="Profondità del prompt (K token)",
           ylabel="Somma tempi kernel per chunk 2K (s)",
           title="Costo per chunk lungo il prompt")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax = axes[1]
    ax.barh(labels, seconds, color="#2563eb")
    for i, value in enumerate(seconds):
        ax.text(value + max(seconds) * .012, i, f"{value:.1f}",
                va="center", fontsize=8, color="#1e293b")
    ax.set(xlim=(0, max(seconds) * 1.15), xlabel="Somma tempi kernel (s)",
           title="Dieci famiglie più costose")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", color="#e2e8f0", linewidth=.8)
    ax.grid(axis="y", visible=False)
    fig.suptitle("GLM-5.3-Flash Q2 · profilo GPU a 256K sulla .155",
                 fontsize=15, fontweight="bold", color="#0f172a")
    fig.text(.5, .012,
             "Trace ROCm diagnostico; PP/TG canonici dal run separato: 159,70 / 6,39 tok/s. "
             "Input e 128 ID generati identici.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .035, 1, .94))
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        target = output_base.with_suffix("." + extension)
        fig.savefig(target, dpi=170, bbox_inches="tight",
                    facecolor=fig.get_facecolor(),
                    metadata={"Date": None} if extension == "svg" else None)
        if extension == "svg":
            target.write_text("\n".join(line.rstrip() for line in
                                        target.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-review", type=Path, required=True)
    parser.add_argument("--depth-review", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    args = parser.parse_args()
    plot(args.stage_review, args.depth_review, args.output_base)


if __name__ == "__main__":
    main()
