#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the retained December 5 control separately from the repaired C8 server."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from gdn_quality import compare_answers, evaluate
from gdn_quality_report import PHASES, REPAIR, SINGLE, WIDE, cohort, direct, prefix_agreement
from q4_serving import inventory, released_assets
from report import check, read, sha


ABORT = "ca00283c96eb6c955c9f0156700e28979f1e69cddc0fa2bd342a02b23fb62f49"
COMPARISON = "327dbf52a3924ffed22a4e24d322cf222a9bb72a3e408e686761df89e5b346b0"
RETAINED = "fde04210344468b28bc58e013c513c098eb764b21a87b57fc8eb30761faf2568"
ORIGINAL = "c4229c2b18611a6a33aad71f05c1bb0e63d6c6abf6130c2f93270abb488a7cc8"
CELLS = ("q2-mtp", "q4-mtp", "c1-q2-ar", "c1-q4-ar")
ARMS = [arm+"-"+cell for cell in CELLS for arm in ("dec5", "fair")] + ["fair-q2-ar", "fair-q4-ar"]
FIRST = [arm+"-"+cell for cell in ("q2-ar", "q2-mtp", "q4-ar", "q4-mtp") for arm in ("dec5", "fair")]


def image(path, *, expected_size=40146792):
    """Hash the complete ELF device section without loading the executable."""
    lines = subprocess.check_output(["readelf", "-SW", path], text=True).splitlines()
    fields, = [line.split(".hip_fatbin")[1].split() for line in lines if " .hip_fatbin " in line]
    offset, size = (int(s, 16) for s in fields[2:4])
    with path.open("rb") as file:
        file.seek(offset)
        body = file.read(size)
    check(len(body) == size == expected_size, "unexpected HIP image size")
    return hashlib.sha256(body).hexdigest()


def historical(archive, root):
    validation = Path(__file__).resolve().parents[3] / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo"
    published = read(validation / "release-2026-12-05/qualification.json")["models"]
    server = root / "server-trace-dec5"
    plan = read(root / "plan.json")
    check(sha(server) == RETAINED, "different retained server")
    witness = archive / "halo-qwen-f32-dense-implicit-model4k-20261205-r3/plan.json"
    check(sha(witness) == "4cb1a37997a2304172a8d68c6b4b28ab7d1d074dd064db61174998d61512a066",
          "December 5 client inventory changed")
    clients = read(witness)["build_proof"]["clients"]
    check(clients["synapse-lie-server"]["original_sha256"] == RETAINED, "unidentified server")
    hip = image(server)
    references = {}
    for model in ("q2", "q4"):
        ref = published[model]
        run = archive / ("halo-qwen-"+model+"-canonical-c1-walk256k-20261205-r2")
        original = read(run / "plan.json")
        bench = run / "remote/synapse-lie-bench"
        check(sha(run / "plan.json") == ref["plan_sha256"]
              and sha(run / "remote/release.json") == ref["release_sha256"]
              and sha(run / "remote/strong-closure.json") == ref["strong_closure_sha256"]
              and original["model_assets"]["qwen_"+model] == plan["model_assets"]["qwen_"+model],
              "December 5 release evidence differs")
        check(sha(bench) == ref["build_sha256"] == original["binary_sha256"]
              == clients["synapse-lie-bench"]["original_sha256"]
              and original["build_proof"]["clients"]["synapse-lie-server"]["sha256"] == ORIGINAL
              and hip == image(bench), "unmatched release image")
        references[model] = dict(plan=ref["plan_sha256"], bench=ref["build_sha256"])
    return dict(releases=references, recorded_server=ORIGINAL, retained_server=RETAINED,
                client_inventory=sha(witness), hip_image=hip, matching_original_host=RETAINED == ORIGINAL)


def verify_extra_server(root, plan):
    artifact = plan["assets"]["dec5"]
    check(sha(root / "server-trace-dec5") == artifact["sha256"] == RETAINED
          and read(root / "preflight-dec5.stdout") == artifact["identity"]
          and artifact["identity"]["build_id"] == "unrecorded", "December 5 asset drift")


def aborted(scope):
    root = scope / "remote"
    plan, closure, post = released_assets(scope, ABORT, ["preflight-dec5", *FIRST])
    verify_extra_server(root, plan)
    stop = FIRST[0]
    check(set(closure["phases"]) == {"preflight-trace", "preflight-dec5", stop}
          and closure["failure"] == "Phase failed: "+stop and not (root / "review-exit.json").exists(),
          "unexpected first window")
    for w in plan["work"][:3]:
        cmd = read(root / (w["name"]+"-command.json"))
        status = read(root / (w["name"]+"-exit.json"))
        check(cmd["argv"] == w["argv"] and all(cmd["env"].get(k) == v for k, v in w["env"].items())
              and status["peak_cpu_mc"] <= plan["cpu_limit_mc"] and not status["error"]
              and status["actual_exit_code"] == int(w["name"] == stop), "aborted control drift")
    lines = (root / (stop+".server.log")).read_text().splitlines()
    check(lines.index(WIDE) < lines.index(SINGLE)
          and lines[-1] == "Worker failed: Qwen reached matrix launcher disagrees with admitted catalog"
          and read(root / (stop+".server-exit.json")) == {"returncode": 1}, "unexpected exit")
    before = direct(root, stop)
    check(sorted(row[2] for row in before.values()) == [1]*6+[5]*2, "unexpected cohort retirement")
    return dict(plan_sha256=ABORT, release_sha256=post["release_sha256"], strong_sha256=post["strong_sha256"],
                files=len(closure["artifact_hashes"]), server_exit=1, review_exit=None,
                backend_errors=sorted(k for k, row in before.items() if row[2] == 5),
                output_tokens=sum(len(row[1]) for row in before.values())), before


def verify_arm(root, plan, work, control):
    name = work["name"]
    model, mode = name.split("-")[-2:]
    legacy = name.startswith("dec5-")
    active = 1 if "-c1-" in name else 8
    server = plan["assets"]["dec5" if legacy else "trace"]["path"]
    weight = plan["model_assets"]["qwen_"+model]["path"]
    actual = read(root / (name+".argv.json"))
    check(work["argv"][2:5] == [server, weight, mode] and actual[0] == server
          and weight in actual and work["env"] == control["quality-"+model+"-"+mode]["env"],
          "server, weight or switches changed")
    row = evaluate(root, name, policy="dec5-default" if legacy else "fair", active=active)
    check(cohort(root, name) == [584, 914], "unexpected prompt size")
    if active == 1:
        check(row["wide"] == 0, "C1 executed a full batch")
    elif mode == "mtp":
        full = "LIE_QWEN_MTP_BATCH_WITNESS sessions=8 target_rows=16"
        lines = (root / (name+".server.log")).read_text().splitlines()
        check(lines.count(full) == row["wide"] > 0, "missing C8 pair verification")
    elif mode == "ar":
        lines = (root / (name+".server.log")).read_text().splitlines()
        check(WIDE in lines and SINGLE in lines[lines.index(WIDE)+1:], "missing singleton tail")
    return row


def replay(archive, corrected, failed, scope):
    check(__debug__, "enable assertions for receipt verification")
    negative, before = aborted(failed)
    base = inventory(corrected, REPAIR, PHASES)
    result = inventory(scope, COMPARISON, ["preflight-dec5", *ARMS])
    check(all(not s["failure"] and s["review_exit"] == 0 for s in (base, result)), "missing review")
    root = scope / "remote"
    prior, stop, plan = [read(s / "plan.json") for s in (corrected, failed, scope)]
    verify_extra_server(root, plan)
    check(plan["predecessor_release_sha256"] == negative["release_sha256"]
          and plan["predecessor_strong_sha256"] == negative["strong_sha256"]
          and prior["model_assets"] == stop["model_assets"] == plan["model_assets"]
          and base["server_sha256"] == stop["assets"]["trace"]["sha256"] == result["server_sha256"],
          "model, server or predecessor drift")
    control = {entry["name"]: entry for entry in prior["work"]}
    rows = {w["name"]: verify_arm(root, plan, w, control) for w in plan["work"][2:]}
    cold = {p: evaluate(corrected / "remote", p) for p in PHASES}
    check(len({r["input_digest"] for r in [*rows.values(), *cold.values()]}) == 1, "prompt drift")
    changes = {c: compare_answers(rows["dec5-"+c], rows["fair-"+c]) for c in CELLS}
    check(read(root / "serving-review.json") ==
          dict(plan_sha256=COMPARISON, phases=rows, differences=changes), "review mismatch")
    policy = {c: compare_answers(rows["fair-"+c], cold["quality-"+c])
              for c in ("q2-ar", "q4-ar", "q2-mtp", "q4-mtp")}
    geometry = {m: compare_answers(rows["fair-c1-"+m+"-ar"], rows["fair-"+m+"-ar"])
                for m in ("q2", "q4")}
    negative["changed_prefixes"] = {
        p: prefix_agreement(before, direct(root, p)) for p in ("dec5-c1-q2-ar", "fair-q2-ar")
    }
    for phase, row in rows.items():
        row.pop("per_case")
        row["peak_cpu_mc"] = read(root / (phase+"-exit.json"))["peak_cpu_mc"]
    return dict(control=historical(archive, root), aborted=negative, completed=result,
                corrected_build=plan["assets"]["trace"]["identity"]["build_id"],
                released_at=read(root / "release.json")["at"], cold_plan_sha256=REPAIR,
                phases=rows, historical_to_repaired=changes, fair_to_exclusive=policy,
                ar_serial_to_concurrent=geometry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "corrected", "failed", "scope"):
        parser.add_argument(name, type=Path)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2, sort_keys=True))
