#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot saved .155 GLM exact-index CTA-cap component comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "synapse-lie-glm53-refine-cap-search-r1"
import matplotlib.pyplot as plt


ORDER = ((131200, "mixed"), (131200, "fallback"), (131200, "floor"),
         (262272, "mixed"), (262272, "fallback"), (262272, "floor"))


def plot(summary_path, output_base):
    report = json.loads(summary_path.read_text())
    if report["schema"] != "synapse-lie.glm53-index-refine-cap-search.v1":
        raise ValueError("Expected GLM exact-index cap-search summary")
    rows = {(row["candidate_cap"], row["context_capacity"], row["pattern"]): row
            for row in report["comparisons"]}
    if len(rows) != 12 or not all(row["equal_f32_bytes"] for row in rows.values()):
        raise ValueError("Expected twelve byte-equal component comparisons")
    labels = [f"{'128K' if cap == 131200 else '256K'} {name}"
              for cap, name in ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    fig.patch.set_facecolor("#f8fafc")
    for ax, candidate, reference, limits in zip(
            axes, (128, 64), (256, 128), ((-18, 4), (-35, 75))):
        values = [rows[(candidate, cap, name)]["candidate_latency_change_pct"]
                  for cap, name in ORDER]
        ax.set_facecolor("white")
        ax.axvline(0, color="#64748b", linewidth=1)
        ax.barh(range(6), values,
                color=["#0f766e" if value < 0 else "#ea580c" for value in values],
                height=.55)
        ax.set(xlim=limits, yticks=range(6), yticklabels=labels,
               xlabel="Latency change (%) · negative is faster",
               title=f"cap{candidate} vs cap{reference}")
        if ax is axes[0]:
            ax.invert_yaxis()
        ax.grid(axis="x", color="#e2e8f0", linewidth=.8)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.text(value + (.35 if value >= 0 else -.35), i,
                    f"{value:+.1f}%", va="center",
                    ha="left" if value >= 0 else "right", fontsize=8,
                    color="#0f172a")
    fig.suptitle("GLM exact-index CTA cap · DPP component on .155",
                 fontsize=14, fontweight="bold", color="#0f172a")
    fig.text(.5, .015,
             "Six 128K/256K-shaped synthetic cases per pair; complete F32 score bytes equal. "
             "Kernel timings, not model prefill rates.",
             ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, .07, 1, .93))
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
