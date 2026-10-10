#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot four saved, sequential .155 GLM 256K core rates without smoothing."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "synapse-lie-glm53-256k-rate-sequence-r1"
import matplotlib.pyplot as plt


def plot(paths, output_base):
    rows = [json.loads(path.read_text()) for path in paths]
    if len(rows) != 4 or any(row["schema"] != "synapse-lie.glm53-core-rate-review.v1"
                             or row["prompt_tokens"] != 262144
                             or row["context_capacity"] != 262272
                             or row["output_tokens"] != 128 for row in rows):
        raise ValueError("Expected four complete original-model 256K core reviews")
    for key in ("input_file_sha256", "input_ids_sha256", "output_ids_sha256"):
        if len({row[key] for row in rows}) != 1:
            raise ValueError("Reviews have different physical or generated IDs")
    labels = ("Older control", "DPP + 256\nfirst", "Control\nrecheck",
              "DPP + 256\nrecheck")
    colors = ("#475569", "#ea580c", "#475569", "#ea580c")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.5))
    fig.patch.set_facecolor("#f8fafc")
    for ax, key, title in zip(axes, ("prefill_tps", "decode_tps"),
                              ("Prefill", "Decode")):
        values = [row[key] for row in rows]
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
        ax.set_axisbelow(True)
        ax.plot(range(4), values, color="#94a3b8", linewidth=1.2,
                linestyle="--", zorder=1)
        for i, (value, color) in enumerate(zip(values, colors)):
            ax.scatter(i, value, s=120, color=color, zorder=2)
            ax.annotate(f"{value:.2f}", (i, value), xytext=(0, 10),
                        textcoords="offset points", ha="center", fontsize=9,
                        fontweight="bold", color=color)
        span = max(values) - min(values)
        margin = max(span * .40, max(values) * .04)
        ax.set(xlim=(-.25, 3.25),
               ylim=(min(values) - margin, max(values) + margin),
               xticks=range(4), xticklabels=labels,
               ylabel="Tokens/s", title=title)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("GLM-5.3-Flash Q2 · 256K core rates on .155",
                 fontsize=14, fontweight="bold", color="#0f172a")
    fig.text(.5, .012,
             "One C1 / TG128 sample per point; identical physical input and 128 output IDs. "
             "Chronological order; no statistical error bars.",
             ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, .06, 1, .93))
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
    for flag in ("old-control", "candidate-first", "control-recheck",
                 "candidate-recheck"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    args = parser.parse_args()
    plot((args.old_control, args.candidate_first, args.control_recheck,
          args.candidate_recheck), args.output_base)


if __name__ == "__main__":
    main()
