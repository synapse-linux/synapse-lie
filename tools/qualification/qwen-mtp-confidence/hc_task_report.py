#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Grade the three completed arms and preserve both interrupted windows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

from c1_attention import release, retired_inventory
from c8_pending_head import delta_bytes
import c8_hc_gdn as hc
from gdn_baseline import image
from halo_storage import budget, inventory
import hc_tail_report as fixture
from hc_task_gate import compare_answers, evaluate_tasks, inputs, unprofiled
from report import check, read, sha

RUN = "g01-q2-hc-mixed-quality-20261217-r2"
PLAN = "55601523c1e08259bf5330fb817d47dff763a81f28e580961f4539a7693aaaac"
ABORTED = RUN[:-1]+"1"
FAILED = "2f7a5f90fb9fb2f285838fdffb7e6d6948a2ad849e37a595d3add82117cf8079"
BASE = "g01-unified-ssm-auto-quality-20261216-r1"
REPEAT = RUN[:-1]+"3"
FINAL = "52eaa8078809867b66b6a59e547e410f7d3c7e9eeebc68448702bdbc9945b5eb"
HISTORY = {
    "dec5": "3d846c32032732e905f49f6a7aa1470b9465640d710d70966ff52abed2d6a66a",
    "c8": "478a21ebc2e0ccf749cbad0166bd6087e6f45b56f07e8bcb86c2319326d4989f",
}


def historical(validation, rows):
    """Compare answer evidence only. Scheduling, host builds and transport differ."""
    matched = []
    for kind, expected in HISTORY.items():
        path = validation/("g01-halo-qwen-"+kind+"-quality-2026-12-13.json")
        check(sha(path) == expected, "changed historical control")
        fields = ["input_digest", "output_digest", "text_digest", "grades", "passed", "output_tokens"]
        if kind == "c8":
            fields.append("per_case")
        for name, old in read(path)["phases"].items():
            if "q2" in name:
                check(all(old[key] == row[key] for row in rows.values() for key in fields),
                      "historical output drift "+name)
                matched.append(name)
    check(len(matched) == 8, "missing historical Q2 controls")
    return dict(sources=HISTORY, matched=sorted(matched))


def scratch_audit(scope):
    """Unsealed temporary data is preserved outside the immutable run inventories."""
    for label in ("scratch", "retire-scratch", "verify-retired", "after-scratch"):
        check(read(scope/(label+".exit")) == 0, "archive step failed "+label)
    items = read(scope/"retire-scratch.log")
    check(items == read(scope/"scratch.err") and set(items) == {RUN, hc.ABORTED}, "archive scope")
    audit = read(scope/"verify-retired.log")
    check(audit["all_seals_valid"] and audit["scratch_bytes"] == 0, "scratch not retired")
    path = scope/"scratch.tar.gz"
    with tarfile.open(path, "r:gz") as archive:
        check(sorted(archive.getnames()) == sorted(i["name"] for i in items.values()), "archive inventory")
        for item in items.values():
            member = archive.getmember(item["name"])
            check(member.isfile() and member.size == item["size"] and
                  hashlib.file_digest(archive.extractfile(member), "sha256").hexdigest() == item["sha256"],
                  "temporary file digest")
    return dict(archived_bytes=path.stat().st_size, sha256=sha(path), scratch_bytes_left=0,
                originals={k:dict(bytes=v["size"], sha256=v["sha256"]) for k,v in items.items()})


def storage(scope, plan, parent, method):
    root, prior = scope/"remote", parent/"remote"
    policy, log = plan["retention"], read(root/"storage.json")
    changed = delta_bytes(prior/"server", root/"server")
    check(sha(prior/"release.json") == policy["source_release"]
          and sha(prior/"strong-closure.json") == policy["source_strong"]
          and sha(prior/"server") == policy["base_sha256"]
          and policy["source"] == read(prior/"plan.json")["assets"]["server"]["path"]
          and log["method"] == method and log["quota"] == 0
          and changed == log["changed_bytes"] == policy["changed_bytes"], "server origin or delta")
    for item in ("predecessor", "reserve", "validate", "collection", "post-release",
                 "space-settled"):
        check(read(scope/(item+".exit")) == 0, "missing or failed check "+item)
    used, scratch = inventory(root), policy["profiler_scratch_bytes"]
    budget(policy, log["before_bytes"]-scratch)
    if scope.name == RUN:
        check(read(scope/"inventory-final.exit") == 1
              and "unretired profiler scratch" in (scope/"inventory-final.err").read_text()
              and used > policy["max_run_bytes"] and read(scope/"retire-scratch.log")[RUN]["size"] > scratch,
              "missing recorded overrun")
    else:
        after = read(scope/"inventory-final.log")
        check(read(scope/"inventory-final.exit") == 0 and after["logical_bytes"] == used
              and after["profiler_bytes"] == 0 and after["profiler_limit_bytes"] == scratch
              and after["min_free_bytes"] == policy["min_free_bytes"]
              and after["remaining_bytes"] == budget(policy, after["available_bytes"]-scratch, used),
              "unexpected stage inventory")
    free = int((scope/"space-settled.log").read_text().splitlines()[-1].split()[-3])
    check(free >= policy["min_free_bytes"], "below reserve")
    return dict(method=method, logical_bytes=used, changed_bytes=changed, settled_bytes=free,
                reserve_bytes=policy["min_free_bytes"], volume_delta_bytes=free-log["before_bytes"],
                budget_passed=scope.name != RUN, logical_limit=policy["max_run_bytes"],
                scratch_limit=scratch)


def report(evidence, validation):
    failed, scope, direct = evidence/ABORTED, evidence/RUN, evidence/hc.RUN
    before = read(evidence/fixture.RUN/"post-release.json")
    check(sha(evidence/fixture.RUN/"plan.json") == fixture.PLAN
          and read(failed/"predecessor.log") == before, "wrong initial checkpoint")
    old, error, previous = retired_inventory(failed, FAILED, before)
    attempt = read(failed/"remote/quality-ar-exit.json")
    check(error == "Phase failed: quality-ar" and attempt["actual_exit_code"] == -15
          and attempt["error"] == "RAM reserve" and read(failed/"submit.exit") == 1
          and attempt["lowest_available_memory_bytes"] < old["minimum_available_memory_bytes"]
          and not list((failed/"remote").glob("*.request.json"))
          and len(list((failed/"remote").glob("quality-*-command.json"))) == 1,
          "unexpected first attempt")
    previous.update(failure=attempt["error"], exit=attempt["actual_exit_code"],
                    lowest_available_bytes=attempt["lowest_available_memory_bytes"],
                    storage=storage(failed, old, evidence/BASE, "FICLONE+delta"))
    plan, failure, record = retired_inventory(scope, PLAN, previous)
    remote = scope/"remote"
    check(read(scope/"submit.exit") == 1 and failure == "Phase failed: quality-packed"
          and read(scope/"predecessor.log") == read(failed/"post-release.json"),
          "unexpected release chain")
    relocated = json.loads(json.dumps(old).replace(ABORTED, RUN))
    for key in ("work", "server_commands", "assets", "model_assets", "tokens_sha256", "review_sha256",
                "source", "device_sha256", "minimum_available_memory_bytes", "cpu_limit_mc", "boot_id"):
        check(plan[key] == relocated[key], "changed workload "+key)
    check(sha(direct/"plan.json") == plan["bench_plan"] == hc.PLAN, "wrong performance control")
    control = read(direct/"plan.json")
    check(control["assets"]["bench"]["sha256"] == sha(direct/"remote/bench")
          and image(remote/"server", expected_size=40613616) == image(direct/"remote/bench", expected_size=40613616)
          == plan["device_sha256"] and plan["source"] == control["assets"]["bench"]["identity"]["build_id"],
          "bench and server GPU images differ")
    phases = [read(remote/(s["name"]+"-exit.json")) for s in plan["work"][1:]]
    for i, status in enumerate(phases, 2):
        check(plan["work"][i-1]["env"] == dict(control["work"][i]["env"], LIE_DIAG_QWEN_BATCH_WITNESS="1")
              and status["vm_before"]["mem_available_bytes"] >= plan["minimum_available_memory_bytes"]
              and status["lowest_available_memory_bytes"] >= plan["runtime_minimum_available_bytes"]
              and status["max_sampled_scratch"] <= plan["retention"]["profiler_scratch_bytes"]
              and 0 < status["peak_cpu_mc"] <= plan["cpu_limit_mc"], "unexpected control or resource use")
    check(phases[-1]["error"] == "profiler scratch exceeds budget"
          and phases[-1]["actual_exit_code"] == -15 and not (remote/"quality-packed.result.json").exists(),
          "unexpected capture failure")
    check(read(remote/"tokens.json") == inputs()
          and read(remote/"preflight-server.stdout") == plan["assets"]["server"]["identity"],
          "failed window did not execute the selected controls")
    for step in plan["work"]:
        name = step["name"]
        status = read(remote/(name+"-exit.json"))
        cmd = read(remote/(name+"-command.json"))
        check(cmd["argv"] == step["argv"] and cmd["env"] == dict(
              PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib", **step["env"])
              and (name == "quality-packed" or (status["actual_exit_code"] == 0 and not status["error"])),
              "unexpected command or control failure "+name)
    with (remote/"hcq_kernel_trace.csv").open(newline="") as stream:
        partial = [row for row in csv.DictReader(stream)
                   if "HcF16Batch8PackedKernel<10240u, 320u, true>(" in row["Kernel_Name"]]
    record.update(failure=phases[-1]["error"], exit=phases[-1]["actual_exit_code"],
                  incomplete_trace_launches=len(partial), trace_sha256=sha(remote/"hcq_kernel_trace.csv"),
                  storage=storage(scope, plan, failed, "FICLONE"))
    repeat = evidence/REPEAT
    final, saved, last = release(repeat, FINAL, record)
    current = repeat/"remote"
    expected = json.loads(json.dumps(plan).replace(RUN, REPEAT))
    packed = expected["work"][-1]
    packed["argv"] = packed["argv"][packed["argv"].index("--")+1:]
    check(read(repeat/"predecessor.log") == read(scope/"post-release.json")
          and read(repeat/"submit.exit") == 0 and final["work"] == [expected["work"][0], packed]
          and final["server_commands"] == {"quality-packed": expected["server_commands"]["quality-packed"]}
          and all(final[k] == expected[k] for k in ("model_assets", "source", "assets", "device_sha256",
              "tokens_sha256", "runtime_minimum_available_bytes", "minimum_available_memory_bytes", "boot_id")),
          "replacement treatment drift")
    check(saved == json.loads(json.dumps(unprofiled(current, FINAL))) == read(repeat/"offline-review.json"),
          "unprofiled candidate review mismatch")
    rows = {k:evaluate_tasks(remote, plan, "quality-"+k) for k in ("ar", "ordinary")}
    rows["packed"] = saved["candidate"]
    comparisons = {a+"_to_"+b:compare_answers(rows[a], rows[b])
                   for a,b in (("ar","ordinary"), ("ordinary","packed"), ("ar","packed"))}
    interrupted = physical_records(remote)
    complete = physical_records(current)
    check(len(complete) == len(interrupted) == 16 and all(
          interrupted[k] == complete[k]*3 and len(complete[k]) == 1 for k in complete),
          "physical disagreement, including the interrupted treatment")
    last.update(storage=storage(repeat, final, scope, "FICLONE"))
    phases.append(read(current/"quality-packed-exit.json"))
    check(phases[-1]["lowest_available_memory_bytes"] >= final["runtime_minimum_available_bytes"]
          and phases[-1]["vm_before"]["mem_available_bytes"] >= final["minimum_available_memory_bytes"]
          and phases[-1]["max_sampled_scratch"] == 0 and 0 < phases[-1]["peak_cpu_mc"] <= final["cpu_limit_mc"],
          "replacement resources")
    return dict(first_attempt=previous, controls_and_incomplete_capture=record, packed_repeat=last,
                scope=REPEAT, source=plan["source"], archive=scratch_audit(scope),
                historical=historical(validation, rows),
                server_sha256=sha(remote/"server"), device_sha256=plan["device_sha256"],
                driver_sha256=sha(remote/"client.py"), inputs_sha256=sha(remote/"tokens.json"),
                rows=rows, comparisons=comparisons, packed_repeat_profiled=False,
                peak_cpu_mc=max(p["peak_cpu_mc"] for p in phases),
                min_available_bytes=min(p["lowest_available_memory_bytes"] for p in phases))


def physical_records(root):
    """Include the interrupted arm as diagnostics only. It has no client receipt."""
    records = {}
    for path in root.glob("chatcmpl-*.request.json"):
        key = json.dumps(read(path), sort_keys=True)
        name = path.name.removesuffix(".request.json")
        meta = read(root/(name+".0.witness.json"))
        check(meta["request_id"] == name and meta["physical_ids_complete"] and meta["retired"]
              and meta["finish"] == 1, "incomplete physical record")
        records.setdefault(key, []).append((read(root/(name+".0.prompt.json")),
                                            read(root/(name+".0.output.json")), meta["terminal_token"]))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.evidence, args.validation), sort_keys=True, indent=2))
