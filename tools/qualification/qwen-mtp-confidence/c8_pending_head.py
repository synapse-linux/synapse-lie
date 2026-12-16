#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the Q2 C8 pending head witness and its private stage offline."""
import argparse
import json
from pathlib import Path
import re

from c1_attention import release
from c8_decode_work import vector_groups
import c8_gdn_recovery as source
from c8_gdn_model import witness
from c8_pairs import compare_rows
from q2_ssd_row_report import check_space
from report import check, read, sha

PLAN = "718c2c4a6fc032a8fba187219f7c7cac6ad1b29e581281eb4e6d7006581882c1"
RUN = "g01-q2-pending-c8-20261216-r1"
BUILD = "6975adca9bf75b1e42ad3c497d0dc4f2290bb7e3"
FLAG = "LIE_DIAG_QWEN_Q2_C8_PENDING_HEAD"
TAG = "LIE_QWEN_Q2_PENDING_HEAD "


def storage_check(root, prior, plan, parent):
    policy = plan["retention"]
    before = parent["assets"]["bench"]
    after = plan["assets"]["bench"]
    old, new = prior/"bench", root/"bench"
    storage = read(root/"storage.json")
    check(sha(old) == before["sha256"] == policy["base_sha256"] and
          sha(new) == after["sha256"] and new.stat().st_size == after["bytes"] and
          after["identity"] == dict(before["identity"], build_id=BUILD) and
          read(root/"preflight-bench.stdout") == after["identity"], "executable mismatch")
    check(sha(prior/"release.json") == policy["source_release"] and
          sha(prior/"strong-closure.json") == policy["source_strong"] and
          storage["source"] == policy["source"] == before["path"] and
          storage["method"] == "FICLONE+delta" and
          storage["quota"] == policy["stores"] == policy["ssd_max_bytes"] == 0,
          "stage lineage or SSD budget")
    changed = delta_bytes(old, new)
    used = sum(p.stat().st_size for p in root.iterdir())
    check(used <= policy["max_run_bytes"] and
          storage["before_bytes"] >= policy["min_free_bytes"] + policy["max_run_bytes"] and
          storage["changed_bytes"] == changed, "stage byte accounting")
    baseline = (root.parent.parent/"g01-q2-draft-head-c8-20261216-r1"/"ranges-settled.log")
    start = baseline.read_text().splitlines()[2]
    scope = root.parent
    for label in ("space-settled", "current", "collection"):
        check((scope/(label+".exit")).read_text().strip() == "0", "failed check "+label)
    check(read(scope/"current.log") == read(prior.parent/"post-release.json") and
          read(scope/"current.log")["mount"] == read(scope/"post-release.json")["mount"],
          "changed mount")
    delta = volume_delta(start, storage["before_bytes"], (scope/"space-settled.log").read_text(),
                         policy["min_free_bytes"])
    return dict(changed_bytes=changed, logical_inventory_bytes=used, home_free_change_bytes=delta,
                binary_bytes=after["bytes"], quota_bytes=policy["max_run_bytes"], ssd_bytes=0)


def volume_delta(start, admission, end, floor):
    """Keep the cleanup inspection and the later statvfs admission sample distinct."""
    inspected_delta = check_space(start, end, floor)
    capacity, inspected = map(int, (start.split()[1], start.split()[3]))
    check(floor <= admission <= capacity, "invalid available bytes at admission")
    return inspected + inspected_delta - admission


def delta_bytes(old, new, size=128*1024):
    """Count written bytes in changed blocks. Reflink truncation adds no write."""
    changed = 0
    with old.open("rb") as a, new.open("rb") as b:
        while part := b.read(size):
            if a.read(len(part)) != part:
                changed += len(part)
    return changed


def markers(lines):
    observed = []
    targets = 0
    for line in lines:
        if line.startswith("LIE_QWEN_MTP_BATCH_WITNESS "):
            targets += 1
        if not line.startswith(TAG.rstrip()):
            continue
        ready = re.fullmatch(TAG+r"materialized base=(\d+)", line)
        if ready:
            observed.append(("materialized", int(ready[1]), targets))
        else:
            hit = re.fullmatch(TAG+r"deferred base=(\d+) emitted=(\d+) grant=(\d+)", line)
            check(hit, "invalid pending head marker")
            base, emitted, grant = map(int, hit.groups())
            check(8192 <= base and 0 < emitted < grant and base + grant <= 8320, "invalid grant")
            observed.append(("deferred", base+emitted, targets))
    return observed


def verify_boundaries(observed):
    # This fixed staggered cohort has only seven serial calls. The first
    # seed joins a vector group. The last user resumes alone at offset 121.
    check(observed == [("deferred", 8193, 0), ("deferred", 8313, 92),
                       ("materialized", 8313, 92), ("deferred", 8319, 92)],
          "unexpected pending head lifetime")

def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    prior = evidence/source.RUN
    ref = prior/"remote"
    parent, _, receipt = release(prior, source.PLAN, source.PREVIOUS)
    plan, review, record = release(scope, PLAN, receipt)
    check(sha(scope/"offline-review.json") == sha(remote/"review.stdout") and
          review["matched_rows"] == 16 and review["exact"] and review["exact_drafts"] and
          not review["timings_ok"], "independent review")
    for field in ("tokens_sha256", "model_assets", "boot_id", "expected", "storage",
                  "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(parent[field] == plan[field], "unexpected "+field)
    old = parent["work"][1]
    expected = json.loads(json.dumps(old).replace(source.RUN, RUN))
    def rows(root, name):
        return [json.loads(s) for s in (root/(name+".jsonl")).read_bytes().splitlines()]
    def stderr(root, name):
        return (root/(name+".stderr")).read_text().splitlines()
    control = rows(ref, old["name"])
    groups = vector_groups(stderr(ref, old["name"]))
    check(len(groups) == 92 and len(plan["work"]) == 3, "missing vector witnesses")
    events = []
    cells = []
    for i, step in enumerate(plan["work"][1:]):
        name = "q2-mtp-"+("on" if i else "off")+"-bench"
        args = [s.replace(old["name"], name) for s in expected["argv"]]
        check(step == dict(expected, name=name, argv=args, env={**expected["env"], FLAG: str(i)}),
              "unexpected command")
        matched, same, jobs = compare_rows(rows(remote, name), control)
        check(matched == same == 8, "changed IDs or draft counts")
        log = stderr(remote, name)
        check(vector_groups(log) == groups and witness(log) == 76, "changed vector groups")
        hits = markers(log)
        check(i or not hits, "unexpected pending head in control")
        events.extend(hits)
        status = read(remote/(name+"-exit.json"))
        check(0 < status["peak_cpu_mc"] < plan["cpu_limit_mc"], "temperature")
        cells.append(dict(arm=name, matched_rows=matched, accepted=sum(j["mtp_accepted_tokens"] for j in jobs),
                          drafted=sum(j["mtp_drafted_tokens"] for j in jobs),
                          peak_cpu_mc=status["peak_cpu_mc"], log_sha256=sha(remote/(name+".stderr"))))
    verify_boundaries(events)
    check(review["witness_verified"], "missing independent boundary witness")
    return dict(window=record, build=BUILD, binary=plan["assets"]["bench"]["sha256"],
                storage=storage_check(remote, ref, plan, parent),
                diagnostics_only=True, matched_ids=2048, vector_groups=len(groups),
                witness_verified=review["witness_verified"], trials=cells, boundaries=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), sort_keys=True, indent=2))
