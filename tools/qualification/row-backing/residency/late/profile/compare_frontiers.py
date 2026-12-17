#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Join released AR crossovers to their original 10K incremental decisions."""
import json
from pathlib import Path
import sys

from frontiers import INPUT, ORDERS, SOURCE, digest, read, require, review

PLANS = dict(zip(ORDERS, (
    "9afb76456d402c44ffbd887df65d0ebdc9c36549de99b543b915baa42da53ca1",
    "30191a9bce69865465e2a90cae5fdc0aefef220084c754a687d0b5d7ff59c999",
    "6572539e9841aa2a274abb2b24b57a28961d5e7bdab0760bb9f24334582bed6c",
), strict=True))


def scores(run):
    rows = run["scores"]
    require(run["ids"][:2] == [11, 198] and len(rows) == 3, "different generated prefix")
    require(all(row["vocabulary"] == 248320 for row in rows), "vocabulary")
    last = rows[2]
    choices = {last["argmax_id"]: last["argmax_logit"],
               last["runner_up_id"]: last["runner_up_logit"]}
    require(choices.keys() == {11, 1789}, "missing disputed score")
    return dict(ids=run["ids"], last_chunk=run["profile"][-1],
                logits_sha256=[r["full_logits_sha256"] for r in rows],
                id_11=choices[11], id_1789=choices[1789], margin=choices[11] - choices[1789])


def audit_receipts(stage, expected, order, *, bind_details=None):
    """Verify evidence integrity and retirement. Return the actual outcome separately."""
    root = stage / "remote"
    plan = read(root / "plan.json")
    require(plan["label"] == stage.name and digest(root / "plan.json") ==
            digest(stage / "plan.json") == expected, "plan")
    for filename, tag in (("window", "runner"), ("review", "review"), ("submit", "submit")):
        require(digest(stage / (filename + ".py")) == plan[tag + "_sha256"], tag)
    close, release = root / "strong-closure.json", root / "release.json"
    strong, rel, external = read(close), read(release), read(stage / "post-release.log")
    require(strong["plan_sha256"] == rel["plan_sha256"] == expected and
            strong["retirement_passed"] and
            strong["registry_owned"] and strong["model_metadata_unchanged"] and
            rel["strong_closure_sha256"] == digest(close) == external["strong_sha256"] and
            digest(release) == external["release_sha256"] and external["passed"] and
            external["model_stat"]["qwen_q4"] == plan["model_assets"]["qwen_q4"]["stat"] and
            external["scans"] == [{"kfd": [], "owned": []}] * 2, "closure")
    extra = {}
    if bind_details is not None:
        detail = root / "closure-details.json"
        extra[detail.name] = strong["details_sha256"]
        strong = bind_details(strong, detail.read_bytes())
    require(len(strong["scans"]) == 2 and all(not row["owned_pids"] and not row["kfd"]
            and not any(row["groups"].values()) for row in strong["scans"]), "owned work")
    files = {**strong["artifact_hashes"], **extra}
    require({p.name for p in root.iterdir()} == files.keys() | {close.name, release.name}
            and all(digest(root / f) == h for f, h in files.items()), "inventory")
    require(all((stage / (n + ".exit")).read_text().strip() == "0"
                for n in ("collect", "unpack", "post-release")), "local receipts")
    require(set(strong["phases"]) == {"preflight-bench", "review", *order} and
            all(not r["error"] and r["peak_cpu_mc"] <= 100000
                for r in strong["phases"].values()), "phase exits")
    target = Path(plan["predecessor_release"]).parent.parent / stage.name
    for step in plan["work"]:
        environment = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                           TMPDIR=str(target), **step["env"])
        command = read(root / (step["name"] + "-command.json"))
        require(command == dict(argv=step["argv"], env=environment), "command or environment drift")
    require(digest(root / "review.py") == plan["review_sha256"], "deployed reviewer")
    info = dict(plan=expected, release=digest(release), strong=digest(close), hashes=len(files), order=order,
                peak_cpu_mc=max(r["peak_cpu_mc"] for r in strong["phases"].values()))
    exits = {k: v["actual_exit_code"] for k, v in strong["phases"].items()}
    return info, strong["failure"], (stage/"submit.exit").read_text().strip(), exits


def check_receipts(stage, expected, order, *, bind_details=None):
    """Only a successful submission with every phase passing qualifies."""
    info, failure, submit, exits = audit_receipts(stage, expected, order, bind_details=bind_details)
    require(failure is None and submit == "0" and all(v == 0 for v in exits.values()), "phase exits")
    return info


def check_release(stage, expected, order):
    receipt = check_receipts(stage, expected, order)
    root = stage / "remote"
    retained = sum(p.stat().st_size for p in root.iterdir())
    before = read(root / "admission.json")["storage"]
    require(retained <= before["remaining_bytes"] <= (1536 << 10) and
            before["campaign_bytes"] + before["remaining_bytes"] <= (28 << 30)
            and before["available_bytes"] >= (300 << 30) + before["remaining_bytes"], "storage")
    return dict(receipt, retained_bytes=retained)


def historical(source):
    require(digest(source / "plan.json") == SOURCE, "prior plan")
    historical_ids = {}
    files = read(source / "strong-closure.json")["artifact_hashes"]
    for arm in ("base", "trial"):
        for mode in ("ar", "mtp"):
            for order in ("a", "b"):
                path = source / f"timing-q4-{mode}-{arm}-{order}.jsonl"
                require(digest(path) == files[path.name], "prior stream")
                rows = list(map(json.loads, path.read_bytes().splitlines()))
                job, inp = ([r for r in rows if r["event"] == kind][4] for kind in ("job", "input"))
                require(inp["physical_ids_sha256"] == INPUT and job["prompt_tokens"] == 10240
                        and job["prefill_tokens"] == 2048 and job["cached_tokens"] == 8192,
                        "prior frontier")
                ids = job["output_ids"][:3]
                require(historical_ids.setdefault(arm, ids) == ids, "prior order or mode")
    return historical_ids


def compare(evidence):
    source = evidence / "g01-q4-profile-routing-20261217-r1" / "remote"
    prior = historical(source)
    runs, receipts = {}, {}
    previous = None
    for name, expected in PLANS.items():
        stage = evidence / name
        root = stage / "remote"
        receipts[name] = check_release(stage, expected, ORDERS[name])
        plan = read(root / "plan.json")
        if previous:
            require(plan["predecessor_release_sha256"] == previous["release"]
                    and plan["predecessor_strong_sha256"] == previous["strong"], "predecessor")
        previous = receipts[name]
        for item in plan["immutable"]:
            require(item["sha256"] == digest(source / Path(item["path"]).name), "sealed input")
        report = review(root, source, expected)
        require(report == read(root / "review.stdout") and all(report["repeat"].values()), "review")
        for arm, run in report["runs"].items():
            require(runs.setdefault(arm, run) == run, "anchor changed between windows")
    for arm, ids in prior.items():
        require(runs[arm + "-a"]["ids"] == ids, "incremental versus fresh decisions")
    for arm, run in runs.items():
        anchor = "base-a" if arm.startswith("base-") or arm == "panel-only" else "trial-a"
        require(run["scores"] == runs[anchor]["scores"], "observed score equivalence changed")
    require(all(x["full_logits_sha256"] != y["full_logits_sha256"] for x, y in
                zip(runs["base-a"]["scores"], runs["trial-a"]["scores"], strict=True)),
            "expected three distinct dense rows")
    return dict(schema="g01.q4.10k.dense-ar.v1", promoted=False, timing=False,
                source_plan=SOURCE, input_sha256=INPUT, prior_ids=prior, windows=receipts,
                runs={arm: scores(run) for arm, run in runs.items()})


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), sort_keys=True, indent=2))
