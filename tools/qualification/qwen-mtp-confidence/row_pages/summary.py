# SPDX-License-Identifier: MIT
"""Group physical reads by both masks without equating cache state with device latency."""
from collections import Counter
from statistics import median

from row_clock.spans import require
from row_pages.reads import observations

SLOW = 5_000_000  # ns, diagnostic only


def classes(reads):
    return dict(Counter(("resident" if r["queued"] == r["full"] else "missing")
                        + "_to_" + ("resident" if r["before"] == r["full"] else "missing")
                        for r in reads))


def stats(reads):
    return dict(count=len(reads), split=sum(r["full"] == 3 for r in reads),
                missing_after=sum(r["after"] != r["full"] for r in reads),
                positive_input=sum(r["blocks"] > 0 for r in reads),
                different_masks=sum(r["queued"] != r["before"] for r in reads),
                missing_with_input_and_yield=sum(r["before"] != r["full"] and
                                                 r["blocks"] > 0 and r["voluntary"] > 0 for r in reads),
                input_blocks=sum(r["blocks"] for r in reads),
                voluntary=sum(r["voluntary"] > 0 for r in reads),
                involuntary=sum(r["involuntary"] > 0 for r in reads),
                classes=classes(reads),
                median_ns=median(r["elapsed_ns"] for r in reads) if reads else None,
                longest_ns=max((r["elapsed_ns"] for r in reads), default=None))


def characterize(lines, calls, review, asset):
    data = observations(lines)
    dev, ino, base, size = data["view"]
    target = asset["stat"]
    require((dev, ino) == (target["device"], target["inode"])
            and base+size <= target["bytes"] and size == 102400491520, "unexpected file")
    reads, delays = [], []
    for i, (ticket, call) in enumerate(zip(data["decode"], calls, strict=True)):
        rows = ticket["reads"]
        require(call["generation"] == ticket["generation"] and len(rows) == call["calls"]
                and call["largest_pread_ns"] == max((r["elapsed_ns"] for r in rows), default=0),
                "executor join")
        reads.extend(rows)
        long = [r for r in rows if r["elapsed_ns"] > SLOW]
        if long or call["reader_ns"] > SLOW:
            delays.append(dict(index=i, position=call["position"], reserved=call["reserved"],
                               service_ns=call["service_ns"], wait_ns=call["reader_ns"],
                               sampling_ns=ticket["sample_ns"], slow=long))
    require(reads and len(reads) == review["page_reads"] and
            sum(r["before"] != r["full"] for r in reads) == review["incomplete_at_read"],
            "review count")
    return dict(base=base, all=stats(reads), slow=stats([r for r in reads if r["elapsed_ns"] > SLOW]),
                submission_sample_ns=sum(t["sample_ns"] for t in data["decode"]),
                median_worker_sample_ns=median(r["sample_ns"] for r in reads),
                max_worker_sample_ns=max(r["sample_ns"] for r in reads),
                delays=delays)


def page_rows(label, pages):
    for tag, trial in pages.items():
        total, slow = trial["all"], trial["slow"]
        cold = sum(v for k, v in total["classes"].items() if k.endswith("_missing"))
        present = slow["classes"].get("resident_to_resident", 0)
        yield "| " + " | ".join(map(str, (label.upper(), tag, total["count"], total["split"],
                                          cold, slow["count"], present, slow["positive_input"],
                                          f"{total['longest_ns']/1e6:.2f}"))) + " |"
