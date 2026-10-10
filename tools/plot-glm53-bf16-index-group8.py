#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot the saved .155 mapped-weight BF16 operator comparison."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "synapse-lie-glm53-bf16-index-group8-r1"
import matplotlib.pyplot as plt


SHAPES = (
    ("16384x24", "mHC"),
    ("4096x128", "Index key / pool gate"),
    ("1536x4096", "Index query"),
    ("4096x32", "Index weight"),
)


def plot(summary_path, output_base):
    report = json.loads(summary_path.read_text())
    if report["schema"] != "synapse-lie.glm53-bf16-index-group8-component.v1":
        raise ValueError("Expected BF16 index group8 component summary")
    control = report["profiles"]["control"]
    candidate = report["profiles"]["candidate"]
    changes = report["candidate_vs_control_median_latency_pct"]
    labels = [name for _, name in SHAPES]
    values = [changes[key] for key, _ in SHAPES]
    colors = ["#ea580c" if value > 0 else "#0f766e" for value in values]
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("white")
    ax.axvline(0, color="#64748b", linewidth=1)
    ax.barh(labels, values, color=colors, height=.54)
    ax.invert_yaxis()
    ax.set_xlim(-15, 10)
    ax.set_xlabel("Median latency change vs group4 (%) · negative is faster")
    ax.grid(axis="x", color="#e2e8f0", linewidth=.8)
    ax.set_axisbelow(True)
    for i, (key, _) in enumerate(SHAPES):
        old = control[key]["median_ms"]
        new = candidate[key]["median_ms"]
        value = values[i]
        inside = value < -4
        ax.text(value + (.35 if value >= 0 or inside else -.35), i,
                f"{value:+.2f}%  ({old:.2f} → {new:.2f} ms)",
                va="center", ha="left" if value >= 0 or inside else "right",
                fontsize=9, color="white" if inside else "#0f172a")
    fig.suptitle("GLM BF16 grouping · host-mapped 2048-token component on .155",
                 fontsize=12, fontweight="bold", color="#0f172a")
    fig.text(.5, .018,
             "Nine correlated timings per shape; exact synthetic F32 outputs. "
             "These are not model prefill rates.",
             ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, .07, 1, .91))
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
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    args = parser.parse_args()
    plot(args.summary, args.output_base)


if __name__ == "__main__":
    main()
