# SPDX-License-Identifier: MIT
"""Replay the Q4 full-capacity raw index storage comparison without a GPU."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import c1_index_storage as storage
import c1_q4_quad_walk as previous
from c1_attention import release
from report import check, read, sha
from seed_peers.images import compare as compare_images

RUN = "g01-q4-index-storage-walk8k-20261216-r1"
PLAN = "db62526947ee0e8150500f7623d727a204ad83df6a8739ba833c76efcebbb1f1"
BUILD = "4224c0e0746d92661c6c3725e1815037d35a1c21"
BINARY = "9f7efd6c1915195af3ca23e4d82e5e432ca4b465d8e88721c3884c2d71f4a37a"
DIAGNOSTIC = "g01-q4-residency-walk-20261216-r1"
PREDECESSOR = "af95f6115c918b0814d160ebde0edeb0a76beca608827241e24d48b651c42c45"
LIMITS = dict(max_tg_loss_pct=2., median_later_loss_pct=1., max_later_loss_pct=3.,
              scope="All frontiers including AR 2K, no speedup claim")


def protocol(plan, parent):
    """Use the archived automatic command for every arm, including the control."""
    steps = plan["work"]
    check(len(steps) == 18 and plan["orders"] == previous.ORDERS and
          plan["qualification"] == LIMITS and plan["source_plan"] == previous.PLAN,
          "wrong number, order or scope")
    for field in ("tokens_sha256", "archived_outputs", "expected_counts", "model_assets"):
        check(plan[field] == parent[field], "changed reference "+field)
    old = parent["assets"]["bench"]
    root = Path(old["path"]).parent.with_name(RUN)
    base, compact = (plan["assets"][k] for k in ("prior", "bench"))
    check(base == dict(old, path=str(root/"prior")) and compact["sha256"] == BINARY and
          compact["identity"] == dict(old["identity"], build_id=BUILD) and
          compact["path"] == str(root/"bench"), "unmatched executables")
    for job, asset in zip(steps[:2], ("bench", "prior"), strict=True):
        check(job == dict(parent["work"][0], name="preflight-"+asset,
                          argv=[str(root/asset), "--build-info"]), "masked preflight")
    expected = []
    for mode, order in previous.ORDERS.items():
        template, = [s for s in parent["work"] if s["name"] == f"timing-q4-{mode}-current-a"]
        for i, side in enumerate(order):
            arm = "current" if side == "B" else "control"
            name = f"timing-q4-{mode}-{arm}-{'abcd'[i//2]}"
            argv = [arg.replace(previous.RUN, RUN).replace(template["name"], name)
                    for arg in template["argv"]]
            argv[0] = compact["path"] if side == "B" else base["path"]
            expected.append(dict(template, name=name, argv=argv))
    check(steps[2:] == expected, "unexpected setting or order")


def point(pairs, i, sealed):
    """Apply the same no-loss test at every depth, including AR 2K."""
    check(0 <= i < 4, "frontier")
    arms = dict(zip(previous.ARMS, previous.walk.ARMS, strict=True))
    inputs = [{short: row[arm][i] for arm, short in arms.items()} for row in pairs]
    out = previous.walk.rates(inputs, LIMITS, False)
    check(sealed == dict(pp=out["pp"]["paired_pct"], tg=out["tg"]["paired_pct"],
                         passed=out["timing_pass"]), "independent timing mismatch")
    for metric in ("pp", "tg"):
        series = out[metric]
        for arm, short in arms.items():
            series[arm] = series.pop(short)
            series[arm+"_median"] = median(series[arm])
    return dict(out, frontier=2048*(i+1))


def contrast(pairs):
    """Use each walk's own total PP clock, excluding restore and TG."""
    rates = {arm: [4/sum(1/p["pp"] for p in row[arm]) for row in pairs] for arm in previous.ARMS}
    rates["paired_pct"] = [100*(y/x-1) for x, y in zip(*(rates[k] for k in previous.ARMS), strict=True)]
    return rates


def bindings(lines):
    """Compare the original backing and the packed/native choices within a mode."""
    backing, = [s for s in lines if s.startswith("LIE_QWEN_ROW_STORAGE ")]
    check("selected=0 reused=0 bytes=0 " in backing, "alternative row storage")
    result = {"row_storage": backing}
    for label in ("LIE_HC_DOWN_TILE12", "LIE_HC_UP_TILE12"):
        row, = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith(label+" ")]
        row.pop("preparation_ns", None)
        result[label] = row
    result["greedy"] = [s for s in lines if s.startswith("LIE_Q8_SESSION_GREEDY pack_bytes=")]
    return result


def compare_mode(remote, plan, tokens, mode, sealed):
    runs, pairs = {}, []
    selections = None
    for letter in "abcd":
        pair = {}
        for arm, asset in zip(previous.ARMS, ("prior", "bench"), strict=True):
            key = f"timing-q4-{mode}-{arm}-{letter}"
            build = plan["assets"][asset]["identity"]["build_id"]
            pair[arm], points = previous.clocks(remote, key, build, tokens, plan["archived_outputs"],
                                               plan["expected_counts"]["q4-"+mode], sealed["runs"][key])
            lines = (remote/(key+".stderr")).read_text().splitlines()
            settings = bindings(lines)
            if selections is None:
                selections = settings
            check(settings == selections, "different backing or panel selection "+key)
            reservation = storage.admitted(lines, mode, arm == "current")
            check(reservation == plan["expected_session_bytes"][mode][arm] == sealed["reservations"][key],
                  "unverified reservation "+key)
            runs[key] = dict(points=points, session_bytes=reservation,
                             **previous.ref.pressure(read(remote/(key+"-exit.json"))))
        pairs.append(pair)
    frontiers = [point(pairs, i, record) for i, record in enumerate(sealed["timing"][mode])]
    check(len(frontiers) == 4, "missing frontiers")
    return dict(order=previous.ORDERS[mode], runs=runs, bindings=selections,
                frontiers=frontiers, whole_pp=contrast(pairs),
                timing_pass=all(p["timing_pass"] for p in frontiers))


def report(evidence):
    root = evidence/RUN
    remote = root/"remote"
    before = evidence/DIAGNOSTIC
    check(sha(before/"plan.json") == PREDECESSOR, "predecessor drift")
    _, _, predecessor = release(before, PREDECESSOR)
    plan, sealed, window = release(root, PLAN, predecessor)
    check(not plan["rehearsal"] and plan["label"] == RUN and plan["cpu_limit_mc"] == 100000 and
          not plan["leases"] and plan["lease_policy"] == "owner-waived-five-fds" and
          sha(root/"window.py") == plan["runner_sha256"] and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout"), "invalid walk sources")
    prior = previous.report(evidence)
    protocol(plan, read(evidence/previous.RUN/"plan.json"))
    for name in ("prior", "bench"):
        check(plan["assets"][name]["identity"] == read(remote/f"preflight-{name}.stdout"),
              "executable identity "+name)
    images = compare_images(remote/"prior", remote/"bench")
    check(sealed["exact"] and len(sealed["runs"]) == len(sealed["reservations"]) == 16,
          "invalid outputs or coverage")
    tokens = read(remote/"tokens.json")
    modes = {m: compare_mode(remote, plan, tokens, m, sealed) for m in previous.ORDERS}
    verdict = all(m["timing_pass"] for m in modes.values())
    check(verdict == sealed["timings_ok"], "changed decision")
    peak = max(r["peak_cpu_mc"] for r in read(remote/"strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"], "thermal limit")
    return dict(window=window, predecessor=predecessor, tokens_sha256=plan["tokens_sha256"],
                control=prior["revisions"]["bench"], current=dict(build=BUILD, binary=BINARY),
                images=images, proof_sha256=plan["isa_receipt_sha256"], gate=LIMITS, peak_cpu_mc=peak,
                modes=modes, output_ids_checked=len(sealed["runs"])*4*128, timing_pass=verdict,
                counts=plan["expected_counts"], reservations=plan["expected_session_bytes"])


def table(data):
    for line in previous.table(data):
        yield line.replace("| ", "| Storage ", 1)


def memory_table(data):
    for mode, series in data["modes"].items():
        for arm in previous.ARMS:
            runs = [series["runs"][f"timing-q4-{mode}-{arm}-{letter}"] for letter in "abcd"]
            low = [r["lowest_available_bytes"]/2**30 for r in runs]
            scans = [r["system_delta"]["pgscan_kswapd"] for r in runs]
            rates = series["whole_pp"][arm]
            decode = [512e9/sum(p["tg_ns"] for p in r["points"]) for r in runs]
            yield (f'| Storage {mode.upper()} {arm} | {runs[0]["session_bytes"]:,} | '
                   f'{median(low):.3f} | {min(scans):,}–{max(scans):,} | '
                   f'{median(rates):,.2f} | {min(rates):,.2f}–{max(rates):,.2f} | '
                   f'{median(decode):.2f} | {min(decode):.2f}–{max(decode):.2f} |')


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in [*table(result), *memory_table(result)]:
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    if args.table or args.memory:
        print("\n".join(memory_table(result) if args.memory else table(result)))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
