#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Separate row readiness from process I/O and GPU work in Q4 C1 diagnostics."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_prompt_order as baseline
from c1_attention import release
from report import check, read, sha

PLAN = "4795055bcc9051d3b01244219edfd5a459119dc102f2bf2c25667fa59fd8920a"
RUN = "g01-q4-prompt-io-20261218-r1"
BACKED = "g01-q4-prompt-backed-20261218-r1"
SEALED = "b8255ab37b37980a9be07f02bd568fdde0934eefc7b57e6d723854f4b480a549"
ORDER = baseline.ORDER + ("mtp", "ar", "ar", "mtp")


def measure(p, ns):
    """The exposed readiness gap is inside the blocking wait, never added to PP."""
    marks = ["prep", "submit", "sent", "begin", "joined", "end", "publish"]
    check(all(type(x) is int and x >= 0 for k, x in p.items() if k != "ids") and
          p["wait"] in (0, 1) and p["direct"] == p["io_failures"] == p["status"] == 0
          and p["readers"] == 32 and p["row_bytes"] == 320 and p["rows"] == 32768
          and p["cache_hits"] <= p["unique_rows"] <= p["rows"]
          and p["read_bytes"] == p["read_calls"] * p["row_bytes"]
          and p["cache_hits"] + p["read_calls"] == p["unique_rows"],
          "wrong reader or row counts")
    for suffix in ("", "_bytes"):
        clocks = [p[m + suffix] for m in marks]
        check(clocks == sorted(clocks), "non-monotone clock or byte counter")
    check(0 < p["prep"] <= p["submit"] <= p["submitted"] <= p["sent"]
          and p["submitted"] <= p["ready"] <= p["joined"]
          and p["begin"] <= p["need"] <= p["joined"]
          and 0 < p["end"] - p["prep"] <= ns, "invalid timing scope")
    # Successful nonblocking collection is never a blocking wait, including
    # a publication racing with the consumer's first clock read.
    exposed = max(0, p["ready"] - p["need"]) if p["wait"] else 0
    return dict(wait_for_ready_ns=exposed, join_ns=p["joined"] - p["need"],
                row_service_ns=p["ready"] - p["submitted"],
                ready_lead_ns=p["need"] - p["ready"], outside_join_ns=ns - (p["joined"] - p["need"]),
                before_join_ns=p["need"] - p["prep"], after_join_ns=p["end"] - p["joined"],
                physical_pp_bytes=p["end_bytes"] - p["prep_bytes"],
                physical_before_join_bytes=p["joined_bytes"] - p["prep_bytes"],
                physical_after_join_bytes=p["end_bytes"] - p["joined_bytes"],
                first_publish_bytes=p["publish_bytes"] - p["end_bytes"],
                cache_hits=p["cache_hits"], reader_bytes=p["read_bytes"],
                sample_and_hash_ns=p["overhead"], residual_ns=ns - (p["end"] - p["prep"]))


def summarize(rows, order):
    check(tuple(r["mode"] for r in rows) == order and all(
          [j["warmup"] for j in r["jobs"]] == [True, False, False, False] for r in rows),
          "order or repetition count")
    result = {}
    for mode in ("ar", "mtp"):
        groups = [r["jobs"][1:] for r in rows if r["mode"] == mode]
        def aggregate(key):
            values = [j[key] for g in groups for j in g]
            return dict(median=median(median(j[key] for j in g) for g in groups),
                        minimum=min(values), maximum=max(values), nonzero=sum(v != 0 for v in values))
        result[mode] = {k: aggregate(k) for k in (
            "prefill_ns", "wait_for_ready_ns", "join_ns", "row_service_ns", "outside_join_ns",
            "before_join_ns", "after_join_ns", "physical_pp_bytes", "physical_before_join_bytes",
            "physical_after_join_bytes", "first_publish_bytes", "cache_hits", "reader_bytes",
            "sample_and_hash_ns", "residual_ns", "median_mhz")}
    return result


def check_storage(lines, backed):
    record, = (line for line in lines if line.startswith("LIE_QWEN_ROW_STORAGE "))
    actual = dict(item.split("=") for item in record.split()[1:])
    expected = dict(status="0" if backed else "2", selected=str(int(backed)),
                    reused=str(int(backed)), bytes="102400491520" if backed else "0",
                    copy_ns="0", verify_ns="0", scratch_bytes="0", reader_status="0", close_status="0")
    check(actual == expected, "different row store or unexpected creation")


def diagnostic(root, parent, previous, reference, backed):
    control = read(parent / "plan.json")
    remote = root / "remote"
    plan, review, receipt = release(root, SEALED if backed else PLAN, previous)
    proof = read(root / "proof.json")
    original = read(parent / "proof.json")
    check(plan["source_plan"] == (PLAN if backed else baseline.PLAN) and
          sha(root / "window.py") == plan["runner_sha256"] and
          all(control[k] == plan[k] for k in ("tokens_sha256", "archived_outputs", "expected_counts",
                                             "model_assets", "storage")), "changed inputs")
    check(sha(root / "proof.json") == plan["build_receipt_sha256"] and
          sha(parent / "proof.json") == control["build_receipt_sha256"] and
          proof["hip"] == original["hip"] and len(proof["hip"][1]) == 47 and
          proof["sha256"]["native"] == original["sha256"]["native"] and
          proof["sha256"]["bench"] == plan["assets"]["bench"]["sha256"] and
          proof["sha256"]["probe"] == sha(root / "probe.c") ==
          sha(Path(__file__).with_name("c1_prompt_io_probe.c")), "changed diagnostic")
    env = {"G01_READ_CLOCK": "1"}
    if backed:
        check(control["build_receipt_sha256"] == plan["build_receipt_sha256"], "changed build")
        env["XDG_CACHE_HOME"] = str(Path(next(iter(plan["storage"]))).parents[3])
    rows, routes = baseline.replay(remote, review, plan, "q4", ORDER, 3)
    check(reference == routes and len(plan["work"]) == 1 + len(rows), "changed target prompt")
    ids = set()
    for process, step in zip(rows, plan["work"][1:], strict=True):
        name = process["name"]
        check(step["env"] == env and name == step["name"], "wrong command")
        lines = (remote / (name + ".stderr")).read_text().splitlines()
        check_storage(lines, backed)
        phases = [json.loads(line.removeprefix("G01_PLE ")) for line in lines
                  if line.startswith("G01_PLE ")]
        check(phases == review["runs"][name]["phases"], "observer and review differ")
        for job, phase in zip(process["jobs"], phases, strict=True):
            ids.add(phase["ids"])
            job.update(measure(phase, job["prefill_ns"]))
    check(len(ids) == 1 and len(next(iter(ids))) == 64, "row sequence changed")
    return dict(window=receipt, row_sha256=ids.pop(), processes=rows, orders={
        "ABBA": summarize(rows[:4], ORDER[:4]), "BAAB": summarize(rows[4:], ORDER[4:]),
        "combined": summarize(rows, ORDER)})


def report(evidence):
    parent = evidence / baseline.RUN
    control, review, previous = release(parent, baseline.PLAN)
    _, reference = baseline.replay(parent / "remote", review, control, "q4", baseline.ORDER, 3)
    direct = diagnostic(evidence / RUN, parent, previous, reference, False)
    backed = diagnostic(evidence / BACKED, evidence / RUN, direct["window"], reference, True)
    check(direct["row_sha256"] == backed["row_sha256"], "different row sequence")
    return dict(direct=direct, backed=backed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
