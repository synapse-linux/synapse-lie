#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot the saved original-model 128K candidate-count diagnostic."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "synapse-lie-glm53-candidates-128k-r1"
import matplotlib.pyplot as plt


def plot(review_path, output_base):
    report = json.loads(review_path.read_text())
    if (report.get("schema") != "synapse-lie.glm53-candidate-depth-review.v1" or
            report.get("prompt_tokens") != 131072 or
            report.get("expected_records") != 693 or
            report["totals"]["records"] != 693):
        raise ValueError("Expected complete 128K original-model diagnostic")
    windows = [(int(depth), row) for depth, row in
               report["by_16k_window"].items()]
    if [depth for depth, _ in windows] != list(range(16384, 131073, 16384)):
        raise ValueError("Incomplete 16K depth windows")
    x = [depth / 1024 for depth, _ in windows]
    passing = [row["passing_percent_of_live"] for _, row in windows]
    floor = [100 * row["rank512_floor"] / row["live_rows"]
             for _, row in windows]
    excess_per_query = [row["excess_over_rank512_floor"] /
                        (row["records"] * 2048) for _, row in windows]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3))
    fig.patch.set_facecolor("#f8fafc")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xlabel("Fine finestra del prompt (K token)")
    axes[0].plot(x, passing, marker="o", linewidth=2.1, color="#c2410c",
                 label="Righe da raffinare")
    axes[0].plot(x, floor, marker="s", linewidth=1.8, color="#1d4ed8",
                 label="Minimo top-512")
    axes[0].set_ylabel("Percentuale delle righe visibili")
    axes[0].set_title("Candidati per finestra di 16K")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].bar(x, [512] * len(x), width=10, color="#2563eb",
                label="512 obbligatori")
    axes[1].bar(x, excess_per_query, bottom=[512] * len(x), width=10,
                color="#ea580c", label="Oltre il minimo")
    axes[1].set_ylabel("Candidati medi per query")
    axes[1].set_title("Raffinamenti F32 per query")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("GLM-5.3-Flash Q2 · indice a 128K sulla .155",
                 fontsize=14, fontweight="bold", color="#0f172a")
    fig.text(.5, .01,
             "Diagnostica sincronizzata su pesi originali; le sue velocità PP/TG non sono canoniche.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .04, 1, .93))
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
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    args = parser.parse_args()
    plot(args.review, args.output_base)


if __name__ == "__main__":
    main()
