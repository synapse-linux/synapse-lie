#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Count all Q2 decode positions and sum profiled kernels between embeddings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import c8_dispatch as dispatch
import c8_gdn_recovery as recovery
import c8_pairs
from c8_positions import FAMILY
import c8_selector_trace as selector
from analyze import FULL, PREFIX, SUBSET
from report import check, read, sha

EXTRA = {
    "HC": "HcDownF16VecKernel HcScalarUpMixKernel",
    "IQ2 gate/up": "mul_mat_vec_q_moe",
    "Q8 projection": "mul_mat_vec_q8_ahead mul_mat_vec_q8_k_weight_hint SharedQ8GateUpPack",
    "Attention": "AttentionMergeSigmoidPack",
    "GDN boundary": "GdnLocalQkC1 Q8SsmProjectConvC1",
    "Output": "Q8PlanarVocabularyKernel BatchedArgmaxKernel GatherArgmaxCandidatesKernel",
    "Rollback": dispatch.RESTORE,
}
GROUP = {**FAMILY, **{k: group for group, names in EXTRA.items() for k in names.split()}}
FULL_HEAD = FULL * 32
DRAFT = "MtpAddEmbeddingVec4Kernel"


def segment(rows):
    """Classify a dispatch interval using independent body markers, including singletons."""
    count = Counter(r[1] for r in rows)
    width, tail = divmod(rows[0][2], 256)
    check(count["EmbedKernel"] == 1 and rows[0][1] == "EmbedKernel"
          and not tail and 1 <= width <= 16, "invalid embedding extent")
    ns = Counter()
    if count[DRAFT] or count["MtpHiddenVec4Kernel"]:
        check(count[DRAFT] == 1 and count["MtpHiddenVec4Kernel"] > 0
              and not any(count[k] for k in ("PleInjectKernel", "Q2DownRowsKernel", dispatch.RESTORE)),
              "draft mixed with target")
        heads = [i for i, row in enumerate(rows)
                 if row[1] == "mul_mat_vec_q8" and row[2] == FULL_HEAD]
        gathered = count["GatherDraftLogitsKernel"]
        decisions = count["ArgmaxFinishKernel"]
        check(0 < decisions == count["ArgmaxPartialKernel"] <= 8, "incomplete draft choices")
        if heads:
            check(len(heads) == 1 and gathered < decisions and count["MaskDraftLogitsKernel"] == 0,
                  "ambiguous full projection")
            following = [r[1] for r in rows[heads[0]+1:heads[0]+2+gathered]]
            check(following == ["GatherDraftLogitsKernel"]*gathered+["ArgmaxPartialKernel"],
                  "unmatched projection and gather")
            head = "mixed" if gathered else "full"
        else:
            check(gathered == 0 and count["MaskDraftLogitsKernel"] == decisions, "missing head")
            head = "subset"
        check(count["RemapDraftIdsKernel"] == (gathered if heads else decisions),
              "inconsistent draft row remapping")
        for i, row in enumerate(rows):
            ns["Draft full head" if i in heads else "Other draft"] += row[3]
        return dict(kind="draft", width=width, head=head, gathered=gathered,
                    decisions=decisions, ns=ns)
    rejected, rem = divmod(count[dispatch.RESTORE], 36)
    check(count["PleInjectKernel"] > 0 and count["Q2DownRowsKernel"] in (48, 96)
          and not rem and rejected < width, "incomplete target or partial rollback")
    for row in rows:
        check(row[1] in GROUP, "unclassified target dispatch "+row[1])
        ns[GROUP[row[1]]] += row[3]
    return dict(kind="target", width=width, rejected=rejected, ns=ns)


def vector_groups(lines):
    """Match the separate host witness. A one-row predictor emits no batch marker."""
    pending = None
    groups = []
    for line in lines:
        if line.startswith("LIE_QWEN_MTP_PREDICTOR_BATCH "):
            hit = re.fullmatch(r"LIE_QWEN_MTP_PREDICTOR_BATCH sessions=([2-8])", line)
            check(hit and pending is None, "out-of-order predictor")
            pending = int(hit[1])
        elif line.startswith("LIE_QWEN_MTP_BATCH_WITNESS "):
            hit = re.fullmatch(r"LIE_QWEN_MTP_BATCH_WITNESS sessions=([2-8]) target_rows=(\d+)", line)
            check(hit, "invalid target")
            users, positions = map(int, hit.groups())
            check(positions-users == (pending or 1) <= users, "unmatched predictor")
            groups.append((users, positions))
            pending = None
    check(groups and pending is None, "unfinished witness")
    return groups


def reconcile(events, groups, delivered):
    """Price only the two unused projections in this exact staggered cohort."""
    pending, vector = [], []
    emitted = matched = 0
    extras = {}
    for step, event in enumerate(events):
        if event["kind"] == "draft":
            pending.append(event)
            continue
        users, width = event["users"], event["width"]
        drafts = width-users
        check(0 <= event["rejected"] <= drafts <= users, "invalid target fanout")
        if users > 1:
            vector.append((users, width))
        if step == 3:
            # The singleton predictor already advanced. Only the joining user
            # needs a body, but the vector head projects both rows together.
            check(emitted == 1 and (users, width) == (2, 4) and len(pending) == 2
                  and pending[0]["head"] == "full" and pending[0]["decisions"] == 1
                  and pending[0]["bodies"] == pending[1]["bodies"] == 1,
                  "missing single-to-vector boundary")
            extras["join_ns"] = pending.pop(0)["projection_ns"]
        if step == len(events)-1:
            check(emitted == delivered-1 and users == width == 1 and len(pending) == 1
                  and pending[0]["head"] == "subset" and pending[0]["decisions"] == 1,
                  "missing final singleton")
            extras["last_ns"] = pending.pop()["projection_ns"]
        check([p["decisions"] for p in pending] == ([drafts] if drafts else []),
              "projection count differs from offered drafts")
        pending.clear()
        emitted += width-event["rejected"]
        matched += drafts
    check(not pending and vector == groups and emitted == delivered and len(extras) == 2,
          "unfinished or mismatched cohort")
    return dict(matched=matched, vector_groups=len(groups),
                vector_proposals=sum(w-u for u, w in vector), **extras)


def split(rows, sample, trial, groups=None):
    starts = [i for i, row in enumerate(rows) if row[1] == "EmbedKernel"]
    counts, ns, widths, heads = Counter(), Counter(), Counter(), Counter()
    full_width = 16 if trial["drafted"] else 8
    events = []
    for start, end in zip(starts, starts[1:]+[len(rows)], strict=True):
        if rows[start][2] == 2048*256:
            counts["prompt"] += 1
            continue
        block = rows[start:end]
        part = segment(block)
        if groups is not None:
            kernels = Counter(r[1] for r in block)
            if part["kind"] == "target":
                scalar = kernels["BatchedArgmaxKernel"] == 2
                users = 1 if scalar else kernels["PleInjectKernel"]
                check((not scalar or part["width"] == 2) and
                      kernels["RollingSnapshotKernel"] == (part["width"]-users if users > 1 else 0),
                      "inconsistent target snapshots")
                events.append(dict(part, users=users))
            else:
                # Count the projection alone, excluding the predictor body
                # which supplies hidden state even when its head is unused.
                grids = [FULL_HEAD] if part["head"] != "subset" else [PREFIX*32, (SUBSET-PREFIX)*32]
                projections = [r for r in block if r[1] == "mul_mat_vec_q8" and r[2] in grids]
                check([r[2] for r in projections] == grids,
                      "draft projection shape mismatch")
                events.append(dict(part, bodies=kernels["MtpHiddenVec4Kernel"],
                                   projection_ns=sum(r[3] for r in projections)))
        counts[part["kind"]] += 1
        counts["kernel_ns"] += sum(row[3] for row in block)
        ns.update(part["ns"])
        if part["kind"] == "target":
            widths[part["width"]] += 1
            counts["positions"] += part["width"]
            counts["rejected"] += part["rejected"]
            if part["width"] < full_width:
                counts["narrow_ns"] += sum(part["ns"].values())
        else:
            heads[part["head"]] += 1
            counts["gathered"] += part["gathered"]
            counts["draft_choices"] += part["decisions"]
            if part["head"] != "subset":
                counts["full_head_choices"] += part["decisions"]
    base = sample["decode_batch_rows"] + sample["decode_single_calls"]
    check(counts["target"] == sample["decode_batches"] + sample["decode_single_calls"]
          and counts["prompt"] == 32 and counts["kernel_ns"] == sum(ns.values())
          and max(widths) == full_width and counts["positions"] == base + trial["drafted"]
          and counts["rejected"] == trial["drafted"] - trial["accepted"]
          and counts["positions"] - counts["rejected"] == sample["output_tokens"] == 1024,
          "inconsistent phase accounting")
    # A mixed batch reads every weight row for at least one request.
    # These are scalar logit counts, never bytes or predicted time saved.
    boundaries = {}
    if groups is not None:
        detail = reconcile(events, groups, sample["output_tokens"])
        check(detail["matched"] == trial["drafted"] == counts["draft_choices"]-2 and
              detail["vector_groups"] == sample["decode_batches"], "unmatched selections")
        boundaries["boundaries"] = detail
    return dict(counts=dict(counts), target_widths=dict(widths), heads=dict(heads), ns=dict(ns),
                **boundaries,
                projected_logits=counts["full_head_choices"] * FULL,
                excess_logits=counts["gathered"] * (FULL - SUBSET))


def report(evidence, inspect_trace=None):
    control = recovery.report(evidence)
    witness_log = evidence/recovery.RUN/"remote"/(recovery.NAMES[0]+".stderr")
    groups = vector_groups(witness_log.read_text().splitlines())
    base = read(evidence/recovery.RUN/"plan.json")
    results = {}
    for source, keys in ((dispatch, ("AR", "MTP")), (selector, ("Off", "Both"))):
        root = evidence/source.RUN
        remote = root/"remote"
        plan, review, record = c8_pairs.release(root, source.PLAN, source.PREVIOUS)
        check(all(plan[k] == base[k] for k in ("model_assets", "tokens_sha256", "boot_id"))
              and review["profiling_only"] and review["exact"] and review["exact_drafts"]
              and sha(root/"offline-review.json") == sha(remote/"review.stdout"), "wrong control")
        for key, step in zip(keys, plan["work"][1:], strict=True):
            name = step["name"]
            trial, = [t for group in review["trials"].values() for t in group if t["name"] == name]
            check(trial["outputs"] == control["trials"][0]["outputs"]
                  and (trial["accepted"], trial["drafted"]) == ((0, 0) if key == "AR" else (330, 686))
                  and step["env"].get(recovery.PAIR, "0") == "0", "wrong output or mode")
            sample, = [s for row in (remote/(name+".jsonl")).read_bytes().splitlines()
                       if (s := json.loads(row))["event"] == "sample"]
            c8_pairs.clocks(sample)
            path = remote/(name+"_kernel_trace.csv")
            witness = review["traces"][name]
            check(sha(path) == witness["sha256"], "trace digest")
            rows = dispatch.launches(path)
            trace = dispatch.analyze(rows, witness, trial["drafted"]-trial["accepted"])
            result = split(rows, sample, trial, groups if key != "AR" else None)
            if inspect_trace is not None:
                inspect_trace(key, path, rows, result)
            del rows
            check(trace["restore_ns"] == result["ns"].get("Rollback", 0), "restore mismatch")
            results[key] = dict(window=record, trace_sha256=witness["sha256"],
                                build=plan["assets"]["bench"]["identity"]["build_id"],
                                panel=trace["panel"], resume=trace["resume"], **result)
    for check_key in ("Off", "Both"):
        for field in ("target_widths", "heads"):
            check(results[check_key][field] == results["MTP"][field], "changed "+field)
    return dict(profiling_only=True, corpus=base["tokens_sha256"], results=results)


def table(data):
    rows = ["| Trace | Targets | Positions | Draft (ms) | Full head within draft (ms) | Restore (ms) | Q2 down (ms) | Q2 down per position (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("AR", "MTP", "Off", "Both"):
        trial = data["results"][key]
        counts, ns = trial["counts"], trial["ns"]
        head = ns.get("Draft full head", 0)
        draft = head + ns.get("Other draft", 0)
        down = ns["Q2 down"] / 1e6
        rows.append(f'| {key} | {counts["target"]} | {counts["positions"]} | {draft/1e6:.2f} | '
                    f'{head/1e6:.2f} | {ns.get("Rollback", 0)/1e6:.2f} | {down:.2f} | '
                    f'{down/counts["positions"]:.3f} |')
    return "\n".join(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "decode work table mismatch")
    print(table(result) if args.table else json.dumps(result, sort_keys=True, indent=2))
