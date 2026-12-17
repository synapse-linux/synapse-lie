# SPDX-License-Identifier: MIT
"""Reproduce the Q4 HTTP observations and the failed original audit without a GPU."""
from pathlib import Path
import json
import sys

import c8_q4_http as audit
from c8_q4_http import read, digest, require
from screen import bind_details

PLAN = "fcd42811efca967366983fc54f3c771fa3a8f234dd6d844ccc974d1a47250bb7"


def report(evidence):
    stage = evidence/audit.LABEL
    root = stage/"remote"
    p = read(root/"plan.json")
    strong, release = root/"strong-closure.json", root/"release.json"
    details = bind_details(read(strong), (root/"closure-details.json").read_bytes())
    external = read(stage/"post-release.log")
    require(digest(stage/"plan.json") == details["plan_sha256"] ==
            read(release)["plan_sha256"] == PLAN and
            digest(strong) == read(release)["strong_closure_sha256"] == external["strong_sha256"]
            and digest(release) == external["release_sha256"], "receipt chain")
    require(details["failure"] == "Independent review failed" and
            details["retirement_passed"] and details["registry_owned"] and
            details["model_metadata_unchanged"] and external["passed"] and
            len(details["scans"]) == 2 and all(not any(s["groups"].values()) and
            not s["kfd"] and not s["listening_ports"] and not s["owned_pids"]
            for s in details["scans"]) and external["scans"] == [{"kfd":[],"owned":[]}]*2,
            "retirement")
    phases = details["phases"]
    require(phases.keys() == {"preflight-server", *audit.MODES, "review"} and
            all(r["actual_exit_code"] == int(k == "review") and r["error"] is None
                and r["peak_cpu_mc"] <= p["cpu_limit_mc"] for k, r in phases.items()),
            "unexpected phase failure")
    require("ValueError: unexpected provider prefill" in (root/"review.stderr").read_text()
            and digest(root/"review.py") == p["review_sha256"], "preserve frozen reviewer")
    for name, value in details["artifact_hashes"].items():
        require(Path(name).name == name and digest(root/name) == value, "archive "+name)
    require(digest(stage/"proof.json") == p["build_receipt_sha256"] and
            read(stage/"proof.json")["sha256"]["server"] == digest(root/"server") and
            digest(Path(audit.__file__).with_name("c8_http_driver.py")) == p["driver_sha256"] and
            digest(Path(audit.__file__).parent/"seed_peers/c8-http.c") ==
            read(stage/"proof.json")["sha256"]["probe"], "observer and driver")
    cells = audit.review(root, PLAN)
    for mode in ("ar", "mtp"):
        off, on = [next(x["env"] for x in p["work"] if x["name"] == mode+"-"+arm)
                   for arm in ("off", "on")]
        require(on == {**off, audit.SWITCH:"1"} and off[audit.SWITCH] == "0",
                "unexpected independent variable")
    control = cells["ar-off"]["ids"]
    for cell in cells.values():
        require(cell["peak_live"] == 8 and cell["peak_decode"] <= 8, "eight live jobs")
        cell["matches_ar"] = sum(x == y for x, y in zip(cell["ids"], control, strict=True))
    return dict(schema="synapse-lie.q4-c8-http-audit.v1", label=audit.LABEL, source=audit.BUILD,
                server=read(stage/"proof.json")["sha256"], hip=p["qualification"]["hip"],
                plan=PLAN, strong=digest(strong), release=digest(release), frozen_review_exit=1,
                failure="Provider receives a cumulative prefix. The frozen audit expected a delta.",
                original_error=digest(root/"review.stderr"), offline_review_exit=0,
                peak_cpu_mc=max(row["peak_cpu_mc"] for row in phases.values()),
                scheduler="cold-exclusive", context=16384, max_active=8, cache=False,
                prompts=list(audit.TOKENS), input_hashes=p["reference_inputs"], roles=list(audit.NAMES),
                host_observer=True, performance_claim=False, promoted=False,
                artifacts=details["artifact_hashes"], cases=cells)


def publish(evidence):
    """Keep enough event positions to check exclusivity without a private log."""
    data = report(evidence)
    stage = evidence/audit.LABEL
    require(data == read(stage/"offline.log"), "offline audit drift")
    for mode, cell in data["cases"].items():
        path = stage/"remote"/(mode+".server.log")
        rows = [list(map(int, line.split()[2:])) for line in path.read_text().splitlines()
                if line.startswith("G01_HTTP trace ")]
        # Independent check from the serialized events. A position here is an
        # event serial, not a token index or a measurement of elapsed time.
        windows = [[row[0] for row in rows if row[1] == kind]
                   for kind in (audit.ACQUIRE, audit.RELEASE)]
        dispatch = [[seq, width] for seq, kind, _, width, *_ in rows if kind == audit.TG_BEGIN]
        intervals = list(zip(*windows, strict=True))
        require(len(intervals) == 11 and len(dispatch) == cell["batches"], "dispatch count")
        for start, end in intervals:
            block = rows[start-1:end]
            require([r[1] for r in block if r[1] not in (audit.ADMIT, audit.BLOCK,
                    audit.RESUME, audit.RETIRED)] == [audit.ACQUIRE, audit.PP_BEGIN,
                    audit.PP_END, audit.PP_BEGIN, audit.PP_END, audit.RELEASE] and
                    all(r[4] == block[0][4] for r in block if r[1] in (audit.PP_BEGIN,
                        audit.PP_END, audit.RELEASE)), "cold chunk sequence")
        gaps = [[w for seq, w in dispatch if end < seq < start]
                for (_, end), (start, _) in zip(intervals[3:], intervals[4:])]
        require(gaps == [[w] for w in range(1, 8)] and
                any(w == 8 and seq > intervals[-1][1] for seq, w in dispatch),
                "expected ready-row batch between prompts and C8 resumption")
        # The eight callers send the same tool request. Their client arrival
        # order is irrelevant only if each stream matches the single control.
        require(all(ids == cell["ids"][2] for ids in cell["ids"][3:]), "peer stream drift")
        cell.update(exclusive_serials=intervals, decode_serial_and_width=dispatch)
    return data


if __name__ == "__main__":
    print(json.dumps(publish(Path(sys.argv[1])), indent=2, sort_keys=True))
