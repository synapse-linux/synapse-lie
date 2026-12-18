#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 subgroup experiment and its two flanking AR controls."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

from q4_gate import sealed
from report import check, read, sha, verification
from seed_peers.images import compare

SOURCE = "3d80e74824fd4a80210da0ac261ae1c397be45e3"
PLAN = "28149a0f85b9d4c22a5def2cbccbb9723ad831e667d97aae46ac866ec18dd1c6"
PREVIOUS = dict(
    release_sha256="45287f2c144ef51452abf5773bdb8de08a453a1fa1be07742152f50fc8de5755",
    strong_sha256="d74b51e11525e1a5a3f653337b40b22054596c291b20ea00f104c4cd6f5b4900")
SWITCH = "LIE_DIAG_QWEN_Q4_SEED_PEERS"
# Version 65f2f2ece. Later observer sources add optional owner clocks.
OBSERVER = "411420f6e22592a8a8da15926a6b3f6918380c192eeff710641062291dc89aec"
MARK = re.compile(r"G01_SEED selected=(\d+) ready=(\d+) initial=(\d+) batches=(\d+) batched=(\d+) status=(\d+)")
NAMES = ["q4-ar-a", "q4-mtp-a", "q4-mtp-b", "q4-mtp-c", "q4-mtp-d", "q4-ar-b"]


def groups(lines, enabled):
    result = []
    for line in lines:
        if not line.startswith("G01_SEED"):
            continue
        match = MARK.fullmatch(line)
        check(match is not None, "malformed subgroup event")
        n, peers, single, batches, completed, status = map(int, match.groups())
        check(peers >= 2 and single == 1 and n == single+peers
              and completed == peers and batches == 1 and status == 0, "subgroup completion")
        result.append(peers)
    check(result == (list(range(2, 8)) if enabled else []), "arrival schedule")
    return result


def pooled(a, b):
    return 2/(1/a+1/b)


def telemetry(status):
    """Whole-process samples. VM counters cover the host, including other work."""
    data = status["hwmon"]
    check(len(data) > 20 and all(x["s"] < y["s"] for x, y in zip(data, data[1:])), "sensor samples")
    before, after = [status[f"vm_{side}"]["counters"] for side in ("before", "after")]
    return dict(peak_cpu_mc=verification["cpu_peak"](status), seconds=status["seconds"],
                minimum_available_bytes=status["lowest_available_memory_bytes"],
                median_sclk_hz=median(x["sclk_hz"] for x in data),
                host_delta={k: after[k]-v for k, v in before.items()})


def paired_rates(a, b, c, d):
    """Pool equal token counts by time and check both ABBA pairs against control spread."""
    summary = {}
    for field in ("tg", "pp"):
        control = pooled(a[field], d[field])
        candidate = pooled(b[field], c[field])
        spread = max(a[field], d[field])/min(a[field], d[field])-1
        pairs = [b[field]/a[field]-1, c[field]/d[field]-1]
        passed = min(pairs) > spread if field == "tg" else min(pairs) >= -spread
        summary[field] = dict(control=control, candidate=candidate, paired=pairs,
                              control_spread=spread, passed=passed, gain=candidate/control-1)
    return summary


def decision(rows):
    ar1, a, b, c, d, ar2 = (rows[n] for n in NAMES)
    stable = all(x["per_user"] == y["per_user"] for x, y in ((ar1, ar2), (a, d), (b, c)))
    summary = paired_rates(a, b, c, d)
    for field, rates in summary.items():
        ar = pooled(ar1[field], ar2[field])
        rates.update(ar=ar, vs_ar=rates["candidate"]/ar-1,
                     vs_ar_pairs=[b[field]/ar1[field]-1, c[field]/ar2[field]-1])
    return dict(stable=stable, matched_counts=a["per_user"] == b["per_user"],
                follow_up=stable and all(x["passed"] for x in summary.values()), summary=summary)


def check_inputs(inputs, hashes):
    """Bind the source, object and recipe to the original sealed build."""
    check(hashes.get("observer.c") == OBSERVER and "observer.o" in hashes
          and all(sha(inputs/f) == h for f, h in hashes.items()), "original build input drift")


def report(scope):
    plan, receipt, checked = sealed(scope, PLAN, PREVIOUS)
    root = scope/"remote"
    proof = plan["build_proof"]
    build = scope.parents[1]/"build"
    old = build/"g01-unified-q4-gate-integ-app-r1/synapse-lie-bench"
    new = build/"g01-unified-q4-seed-peers-app-r1/synapse-lie-bench"
    check(sha(old) == "d224b1b803729ffe6b89debd3c450804c558af5c68bce78baa2fd2e14f83948e"
          and sha(new) == proof["parent_sha256"], "parent bench identity")
    images = compare(old, new)
    check(proof["identity"]["build_id"] == SOURCE and proof["binary_sha256"] == receipt["binary_sha256"]
          and sha(root/"tokens.json") == plan["tokens_sha256"], "build or inputs")
    inputs = scope.with_name("g01-unified-q4-seed-peers-build-20261212-r1")
    check_inputs(inputs, proof["inputs"])
    tokens = read(root/"tokens.json")
    prompts = [tokens[i:i+8192] for i in range(0, 65536, 8192)]
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", *NAMES], "inventory")
    rows = {}
    baseline = None
    for w, flag in zip(plan["work"][1:], "001100", strict=True):
        name = w["name"]
        mode = name.split("-")[1]
        args, env = list(w["argv"]), dict(w["env"])
        check(args[0] == plan["assets"]["candidate"]["path"]
              and args[args.index("--model")+1] == plan["model_assets"]["qwen_q4"]["path"]
              and ("--mtp" in args) == (mode == "mtp")
              and env.pop(SWITCH) == flag and env["LIE_DIAG_QWEN_Q4_GATE_ONE"] == "0"
              and all(env["LIE_DIAG_QWEN_BATCH_"+s] == "0" for s in
                      ("COST_AWARE", "WITNESS", "Q4_PLAIN", "KV_ONLY", "FILTER", "TWO_DRAFTS")),
              "switch or model drift")
        if mode == "mtp":
            args.remove("--mtp")
        args[args.index("--output")+1] = "<log>"
        if baseline is None:
            baseline = args, env
        check((args, env) == baseline, "other configuration changed")
        row = verification["sample"](root/(name+".jsonl"), prompts, plan["references"]["q4"]["output"], SOURCE, mode)
        source = root/(name+".stderr")
        reached = groups(source.read_text().splitlines(), flag == "1")
        row.update(telemetry=telemetry(read(root/(name+"-exit.json"))),
                   reached=reached, stderr_sha256=sha(source), pp=65536e9/row["prefill_ns"], tg=1024e9/row["decode_ns"])
        expected = checked["results"][name]
        check(all(row[k] == expected[k] for k in ("offered", "accepted", "calls", "prefill_ns", "decode_ns", "pp", "tg"))
              and expected["split_calls"] == len(reached), "model review drift")
        rows[name] = row
    gate = decision(rows)
    check(all(checked[k] == gate[k] for k in ("follow_up", "stable")), "decision mismatch")
    for field, summary in checked["summary"].items():
        check(all(gate["summary"][field][k] == v for k, v in summary.items()), "rate mismatch")
    return dict(**receipt, source=SOURCE, hip_image_sha256=proof["hip_fatbin_sha256"],
                seed_recipe_sha256=proof["seed_recipe"], trials=rows, device=images,
                promoted=False, **gate)


def table(result):
    rows = ["| Order | PP | TG | Decode calls | Accepted / offered | Split calls | CPU peak °C |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = ("AR 1", "MTP A1", "MTP B1", "MTP B2", "MTP A2", "AR 2")
    for label, name in zip(labels, NAMES, strict=True):
        x = result["trials"][name]
        drafts = f'{x["accepted"]} / {x["offered"]}' if x["offered"] else "—"
        peak = x["telemetry"]["peak_cpu_mc"]/1000
        rows.append(f'| {label} | {x["pp"]:,.2f} | {x["tg"]:.3f} | {x["calls"]} | '
                    f'{drafts} | {len(x["reached"])} | {peak:.3f} |')
    return "\n".join(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.scope)
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "Q4 peer table drift")
    print(json.dumps(result, indent=2, sort_keys=True))
