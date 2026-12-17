#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay first-block key loads, keeping AR, MTP and frontier probes separate."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from c1_ar_native import common_dense, measure, telemetry
from c1_attention import release
from c1_hc_auto import PLAN as HC_PLAN, SOURCE
from c1_hc_start import capture, read_frontier
from report import check, read, sha

PLAN = "5c21413aab83cb69f495462fbe9d5cc0f33bf1aefd3285947443e4206ccab74f"
ORDER = (("probe", "p", "ABM"), ("timing", "a", "MAB"), ("timing", "b", "BA"),
         ("timing", "c", "BA"), ("timing", "d", "ABM"))
ROUTES = {"A": "ar-base", "B": "ar-trial", "M": "mtp-base"}


def phase(control, trial):
    check(len(control) == len(trial) == 4 and
          all(isfinite(x) and x > 0 for x in [*control, *trial]), "invalid matched series")
    deltas = [100 * (y-x)/x for x, y in zip(control, trial, strict=True)]
    return dict(control=control, trial=trial, paired_pct=deltas,
                half_pct=[median(deltas[:2]), median(deltas[2:])],
                median_pct=median(deltas), wins=sum(v > 0 for v in deltas),
                spread_pct=100 * (max(control)-min(control))/min(control),
                median_control=median(control), median_trial=median(trial))


def decision(pp, tg):
    # The PP criterion and the TG guard have different denominators.
    return dict(pp_pass=pp["wins"] >= 3 and min(pp["half_pct"]) > 0.1
                and pp["median_pct"] > pp["spread_pct"],
                tg_guard=tg["median_pct"] >= -1 and min(tg["paired_pct"]) >= -2)


def require_frontiers(actual, previous):
    check(set(actual) == set(ROUTES.values()), "missing frontier")
    for route, row in actual.items():
        ref = previous["mtp-trial" if route == "mtp-base" else "ar-base"]
        check(row == ref, "wrong logits or typed state for " + route)


def report(evidence):
    scope = evidence / "g01-q2-ar-key-target-20261217-r1"
    remote = scope / "remote"
    old = evidence / "g01-q2-hc-auto-20261217-r1"
    prior, ref_review, _ = release(old, HC_PLAN)
    plan, review, record = release(scope, PLAN)
    check(plan["source_plan"] == HC_PLAN and
          sha(remote / "bench") == sha(old / "remote/bench") == prior["assets"]["bench"]["sha256"]
          and sha(scope / "proof.json") == plan["build_receipt_sha256"] == prior["build_receipt_sha256"]
          and read(scope / "proof.json")["source"] == SOURCE, "unmatched build")
    return replay(remote, plan, review, record, prior, ref_review["frontier"], SOURCE)


def replay(remote, plan, review, record, prior, expected, source, *, automatic=False, model="q2"):
    """Use one timing protocol for both formats. Keep their numerical references separate."""
    check(model in ("q2", "q4"), "unknown key loading comparison")
    for name in ("model_assets", "tokens_sha256", "expected_counts", "archived_outputs", "storage"):
        check(plan[name] == prior[name], name + " changed")
    tokens = read(remote / "tokens.json")
    runs, probes, clocks, ledgers = {}, {}, {}, []
    order = ["preflight-bench"]
    for kind, suffix, variants in ORDER:
        for variant in variants:
            route = ROUTES[variant]
            mode = route.split("-")[0]
            key = f"{kind}-{model}-{route}-{suffix}"
            order.append(key)
            probe = kind == "probe"
            env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
            if probe:
                env["G01_CAPTURE_HC"] = "1"
            if variant == ("A" if automatic else "B"):
                env["LIE_DIAG_F32_AR_KEY_PREFETCH"] = "0" if automatic else "1"
            command = read(remote / (key + "-command.json"))
            argv = command["argv"]
            check(command["env"] == env and ("--mtp" in argv) == (mode == "mtp")
                  and argv.count("--model") == 1
                  and argv[argv.index("--model") + 1] == plan["model_assets"]["qwen_" + model]["path"], key)
            events = list(map(json.loads, (remote / (key + ".jsonl")).read_bytes().splitlines()))
            check(events[0]["build_id"] == source, "wrong binary")
            row = measure(events, mode, tokens, plan["archived_outputs"][model],
                          plan["expected_counts"][model + "-" + mode], capture=probe)
            lines = (remote / (key + ".stderr")).read_text().splitlines()
            require_path(lines, variant, (automatic or model == "q4") and probe)
            if probe:
                if model == "q4":
                    frontier = read_frontier(lines, 128 if mode == "ar" else 135)
                    check(frontier["calls"] == review["hc"][route], "residual witness mismatch")
                else:
                    # The Q2 HC witness labels resumed AR as R and resumed MTP as B.
                    frontier = capture(lines, "R" if mode == "ar" else "B")
                probes[route] = {k: v for k, v in frontier.items() if k != "calls"}
            else:
                check(not any(s.startswith(("G01_HC", "G01_PART")) for s in lines), "timed capture")
                ledger, = [e["kernel_plan"] for e in events if e["event"] == "kernel_dispatch"]
                ledgers.append(common_dense(ledger, mode == "mtp"))
                runs[key] = row
                clocks[key] = [{k: v for k, v in stamp.items() if k != "pre_token_freq_hz"}
                               for stamp in telemetry(remote, key)]
    if model == "q4":
        check(probes["ar-base"] == probes["ar-trial"]
              and probes["ar-base"]["logits"] == probes["mtp-base"]["logits"]
              and review["hc"]["ar-base"] == review["hc"]["ar-trial"], "Q4 frontiers differ")
    else:
        require_frontiers(probes, expected)
    check(order == [s["name"] for s in plan["work"]] and runs == review["runs"]
          and probes == review["frontier"] and len(ledgers) == 10
          and all(row == ledgers[0] for row in ledgers), "order, review or dense path changed")
    def rates(route, metric):
        return [runs[f"timing-{model}-{route}-{suffix}"][metric]
                for suffix in ("ad" if route == "mtp-base" else "abcd")]
    ar = {k: phase(rates("ar-base", k), rates("ar-trial", k)) for k in ("pp", "tg")}
    return dict(window=record, source=source, reference_plan=plan["source_plan"], bench_sha256=sha(remote / "bench"),
                tokens_sha256=plan["tokens_sha256"], criterion=plan["qualification"]["criterion"],
                process_order=order[1:], dense_prefill=ledgers[0], frontiers=probes, runs=runs,
                io_bounds=clocks, ar=ar, outcome=decision(**ar),
                mtp_brackets={k: rates("mtp-base", k) for k in ("pp", "tg")})


def require_path(lines, variant, witnessed):
    path = "ordinary" if variant == "A" else "prefetch"
    expected = [f"G01_KEY {path} 1 1"] * 12 if witnessed else []
    check([s for s in lines if s.startswith("G01_KEY")] == expected, "wrong key dispatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
