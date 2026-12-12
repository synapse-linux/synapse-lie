# SPDX-License-Identifier: MIT
"""Join greedy vector proposal scores to the corresponding target commits."""

import struct
from collections import Counter
from itertools import groupby

# Positive binary32 values sort as unsigned integers. Use exactly 0.60F.
CUTOFF = 0x3F19999A
FULL = 248320
PREFIX = 98304
SUBSET = PREFIX + 1024


def check(ok, message):
    if not ok:
        raise ValueError(message)


def analyze(log):
    """Count potential drops on the observed path, without replaying a new policy."""
    bounds = (0.25, 0.50, 0.60, 0.75, 0.90)
    limits = [struct.unpack("<I", struct.pack("<f", p))[0] for p in bounds]
    bins = [dict(begin=low, offered=0, accepted=0) for low in (0, *bounds)]
    score = Counter()
    groups = Counter()
    widths = Counter()
    pending = []
    fields = (line.split() for line in log.splitlines()
              if line.startswith(("G01_CONFIDENCE ", "G01_DRAFT ")))
    for group, items in groupby(fields, key=lambda x: 0 if x[0] == "G01_CONFIDENCE" else int(x[1])):
        rows = [list(map(int, x[1:])) for x in items]
        if group == 0:
            check(not pending and 2 <= len(rows) <= 8, "invalid head batch")
            pending = rows
            continue
        check(group == groups["total"] + 1 and len(rows) <= 8, "missing or repeated group")
        groups["total"] += 1
        proposals = []
        for i, row in enumerate(rows):
            check(len(row) == 23 and row[1:3] == [len(rows), i], "invalid target group")
            check(row[15:20] == [0, 0, 0, 1, 0], "expected greedy commit without replay")
            check(1 <= row[7] <= row[6] <= 2, "invalid commit width")
            if row[6] == 2:
                proposals.append(row)
        if len(proposals) < 2:
            check(not pending, "unmatched scores for scalar head")
            if proposals:
                score["unscored"] += 1
                score["unscored_accepted"] += proposals[0][7] - 1
            continue
        check(len(proposals) == len(pending), "missing or extra vector scores")
        groups["vector"] += 1
        drops = 0
        for i, (head, row) in enumerate(zip(pending, proposals)):
            n, index, position, width, local, physical, bits = head
            check([n, index, position, physical] == [len(pending), i, row[5], row[9]],
                  "score does not identify this proposal")
            check(width in (SUBSET, FULL) and 0 <= local < width and 0 <= physical < FULL,
                  "invalid vocabulary or token")
            check(0 < bits <= 0x3F800000, "invalid probability")
            if width == FULL or local < PREFIX:
                check(local == physical, "unexpected remap")
            else:
                score["table_lookups"] += 1
            widths[str(width)] += 1
            accepted = row[7] - 1
            bucket = bins[sum(bits >= b for b in limits)]
            bucket["offered"] += 1
            bucket["accepted"] += accepted
            score["offered"] += 1
            score["accepted"] += accepted
            if bits < CUTOFF:
                drops += 1
                score["below_accepted" if accepted else "below_rejected"] += 1
        groups["affected"] += int(drops > 0)
        groups["all_below"] += int(drops == len(pending))
        groups["eight_users_affected"] += int(len(rows) == 8 and drops > 0)
        pending = []
    check(not pending and score["offered"] > 0, "orphan scores or no vector data")
    keys = ("offered", "accepted", "below_accepted", "below_rejected", "unscored",
            "unscored_accepted", "table_lookups")
    return dict(cutoff_bits=CUTOFF, groups=dict(groups), widths=dict(widths),
                bins=bins, **{k: score[k] for k in keys})


def filtered_layout(lines, trace, outputs):
    """Match the pre-target decision to a resolved user and greedy reference."""
    reports, pending = {}, []
    group = 0
    for line in lines:
        if line.startswith("LIE_QWEN_MTP_FILTER "):
            pending.append(tuple(map(int, line.split()[1:])))
        elif line.startswith("G01_DRAFT "):
            fields = line.split()
            if int(fields[3]) == 0:
                group += 1
                check(group == int(fields[1]), "non-contiguous target passes")
                reports[group], pending = pending, []
            check(not pending, "score inside target pass")
    check(not pending, "orphan scores")
    counts, widths = Counter(), Counter()
    mixed = unscored = 0
    for gid, rows in groupby(trace, key=lambda x: x[0]):
        peers = list(rows)
        heads = reports.pop(gid)
        positions = sum(r[3] for r in peers)
        if len(peers) == 8:
            widths[str(positions)] += 1
        # These fixture requests have a 128-token cap and no stop.
        # Only the last anchor per stream can be ineligible in a batch.
        eligible = [(i, r) for i, r in enumerate(peers) if r[2] < 8192+127]
        if len(eligible) < 2:
            check(not heads, "unexpected score on scalar head")
            unscored += positions - len(peers)
            continue
        check(len(eligible) == len(heads), "unscored vector head")
        mixed += len({h[-1] for h in heads}) > 1
        for j, ((i, row), head) in enumerate(zip(eligible, heads, strict=True)):
            _, user, pos, width, kept, _, draft, _ = row
            n, idx, slot, base, token, bits, retain = head
            check((n, idx, slot, base) == (len(heads), j, i, pos), "head identity")
            check(0 < bits <= 0x3f800000 and 0 <= token < FULL, "invalid score or token")
            check(retain == int(bits >= CUTOFF) == width-1 and
                  draft == (token if retain else -1), "filter decision")
            hit = token == outputs[user][pos-8192+1]
            check(kept == 1 + (retain and hit), "unexpected commit")
            kind = "kept" if retain else "dropped"
            counts[kind] += 1
            counts[kind + ("_hit" if hit else "_miss")] += 1
    check(not reports, "orphan target passes")
    return dict(counts=dict(counts), full_widths=dict(widths), mixed_groups=mixed,
                unscored_offers=unscored)
