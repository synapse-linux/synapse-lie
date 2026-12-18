#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile original physical Halo workloads without pooling different protocols."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import harmonic_mean, median
import tarfile

from c1_attention import release
from c8_pairs import clocks
from c8_retained import id_hash
from c8_serial_compare import intervals
from report import check, read, sha

RELEASE = Path("docs/benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05")
VALIDATION = Path("../eco-p00-roadmap/docs/development/validation")
MODELS = ("q2", "q4")
MODES = ("ar", "mtp")
PINS = {
    "q2-bitmap-auto-2026-12-16": "0a18a58f531725369259ddc9ee5a5d74fab9ba73d35ff24543f078cf7e96198a",
    "q4-quad-walk8k-2026-12-16": "ff497a9310f1251343b2a14e290a0f0d00df6614b4f60acc100cbf6843a2d5dc",
    "unified-walk256k-2026-12-12": "a5fcc1c885f1d7f05dc55ce6ca8673142bc593f722d40bfe326d56f251c7e942",
    "physical-c8-2026-12-16": "442c60a4679b6de095c51f7a0e342c9b0eb9692184accda146fd4ee12208df0b",
    "q2-c8-integrated-2026-12-17": "d1dafbbf480a1079c73a2c7ef1086c561ec9d8bfe6bd2faf03c0748dcb78e0f3",
    "q2-ar-key-auto-2026-12-17": "1f506622194701fb18177d39095c6f18c5ee2a36d54dd155c609c16e0f5d1034",
    "q4-ar-key-auto-2026-12-17": "01e778dc96538f1ded30de5abdf3354521d3a8c3cac3bb387f35ea26d8e6fedb",
}
COHORT = "fa7fc99bea662944fb53367c3b2f2ba91f302f25bdb3a6c314d86f0beff4d6b0"


def rates(values):
    check(values and all(isfinite(x) and x > 0 for x in values), "invalid rate")
    return dict(pooled=harmonic_mean(values), median=median(values),
                low=min(values), high=max(values), samples=len(values))


def elapsed(rows, arm, phase):
    tokens = 2048 if phase == "pp" else 128
    return sum(tokens / r[arm][phase] for r in rows)


def walk_case(rows, originals):
    check([r["frontier"] for r in rows] == list(range(2048, 262145, 2048))
          and len(originals) == 128, "incomplete walk")
    for r, old in zip(rows, originals, strict=True):
        check(old["matches_historical_output"] in ("True", "False"), "unknown historical status")
        check(int(old["prompt_tokens"]) == r["frontier"]
              and float(old["prefill_tps"]) == r["published"]["pp"]
              and float(old["decode_tps"]) == r["published"]["tg"]
              and int(old["draft_offered"]) == r["published"]["drafted"]
              and int(old["draft_accepted"]) == r["published"]["accepted"]
              and float(old["replay_ms"]) == 0, "release row mismatch")
        check(all(r[k] == 128 for k in ("retained_matches_published",
                                        "unified_matches_published",
                                        "unified_matches_retained")), "walk output divergence")
    out = {}
    for arm in ("published", "retained", "unified"):
        out[arm] = {phase: dict(rates([r[arm][phase] for r in rows]),
                                seconds=elapsed(rows, arm, phase))
                    for phase in ("pp", "tg")}
        out[arm]["checkpoint_s"] = sum(r[arm]["snapshot_capture_ns"] +
                                       r[arm]["snapshot_restore_ns"] for r in rows) / 1e9
    bands = {}
    for start, end in ((0, 1), (1, 4), (4, 10), (10, 32), (32, 64), (64, 128)):
        part = rows[start:end]
        bands[str(2*end)] = {
            k: dict(delta_s=elapsed(part, "unified", k) - elapsed(part, "published", k),
                    slower=sum(r["unified"][k] < r["published"][k] for r in part))
            for k in ("pp", "tg")}
    return dict(arms=out, bands_end_k=bands,
                november_matches=sum(x["matches_historical_output"] == "True" for x in originals))


def walk(proof, evidence):
    manifest = RELEASE/"qualification.json"
    csv_path = RELEASE/"corpus-walk-256k.csv"
    m = read(manifest)
    prior = proof["published"]
    check(sha(manifest) == prior["manifest_sha256"] and sha(csv_path) == prior["csv_sha256"]
          and proof["same_arm_ar_mtp_ids"], "published inputs changed")
    archive = evidence/"g01-physical-long-reference-20261216-r1/sealed.tar.gz"
    with tarfile.open(archive, "r:gz") as t:
        raw = t.extractfile("g01-unified-halo-walk256k-20261212-r1/tokens.json").read()
    check(sha256(raw).hexdigest() == proof["token_asset_sha256"], "wrong input asset")
    ids = json.loads(raw)
    check(len(ids) == 262144, "wrong corpus length")
    with csv_path.open(newline="") as src:
        originals = list(csv.DictReader(src))
    check(len(originals) == 512, "unexpected CSV population")
    result = {}
    for model in MODELS:
        ref = m["models"][model]
        check(ref["physical_input_sha256"] == proof["token_asset_sha256"]
              and all(ref[k] == v for k, v in prior["models"][model].items()),
              "wrong release build or inputs")
        for mode in MODES:
            key = model+"-"+mode
            result[key] = walk_case(proof["cases"][key]["rows"],
                                    [x for x in originals if (x["model"], x["mode"]) == (model, mode)])
    first = evidence/"g01-unified-halo-walk8k-20261212-r1/tokens.json"
    check(read(first) == ids[:8192], "different walk prefix")
    return dict(prefix_8k_asset=sha(first), builds=proof["builds"], published=prior, protocol=proof["protocol"],
                prefix_sha256=id_hash(ids[:2048]), cases=result)


def early_walk(model, data, long):
    """Rebuild the four release-sized increments separately from native 4K trials."""
    check(data["tokens_sha256"] == long["prefix_8k_asset"] and data["output_ids_checked"] == 8192,
          "8K walk uses another prefix or lacks output checks")
    if model == "q2":
        build = data["build"]["build"]
        binary = data["build"]["binaries"]["bench"]["sha256"]
    else:
        build = data["revisions"]["bench"]["build"]
        binary = data["revisions"]["bench"]["binary"]
    cases = {}
    for mode in MODES:
        trial = data["modes"][mode]
        frontiers = trial["frontiers"]
        check(len(frontiers) == 4 and len(trial["runs"]) == 8, "wrong 8K trial count")
        points = []
        for i, frontier in enumerate(frontiers):
            result = {}
            for phase, tokens in (("pp", 2048), ("tg", 128)):
                for arm in ("control", "current"):
                    current = [trial["runs"][f"timing-{model}-{mode}-{arm}-{s}"]["points"][i]
                               for s in "abcd"]
                    measured = [tokens*1e9/p[phase+"_ns"] for p in current]
                    check(all(isclose(a, b) for a, b in zip(measured, frontier[phase][arm], strict=True))
                          and isclose(median(measured), frontier[phase][arm+"_median"]),
                          "incorrect frontier rate")
                    result[phase+"_"+arm] = rates(measured)
            points.append(result)
        cases[mode] = dict(timing_pass=trial["timing_pass"], increments=points)
    return dict(build=build, binary=binary, cases=cases)


def events(path, model_mode, build, users, capacity):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    identity = rows[0]
    check(identity["event"] == "identity" and identity["mode"] == model_mode
          and identity["build_id"] == build and identity["users"] == users
          and identity["context_capacity"] == capacity and identity["prefill_chunk"] == 2048
          and rows[-1]["event"] == "complete" and rows[-1]["exit_code"] == 0, "wrong protocol")
    inputs = [r for r in rows if r["event"] == "input"]
    jobs = [r for r in rows if r["event"] == "job"]
    check(len(inputs) == users and all(id_hash(r["physical_ids"]) == r["physical_ids_sha256"]
                                      for r in inputs), "bad physical input")
    for r in jobs:
        check(r["prompt_tokens"] == r["prefill_tokens"] == (8192 if users == 8 else 2048)
              and r["prefill_chunk"] == 2048 and r["output_tokens"] == len(r["output_ids"]) == 128
              and r["cached_tokens"] == r["checkpoint_replayed_tokens"] == 0
              and r["prefill_scope"] == "prepared_phase_elapsed", "wrong job")
    return identity, inputs, jobs, [r for r in rows if r["event"] == "sample"]


def short_control(model, record, evidence, prefix):
    root = evidence/("g01-"+model+"-ar-key-auto-20261217-r1")/"remote"
    groups, hashes = {}, set()
    for name, run in record["runs"].items():
        mode = name.split("-")[2]
        _, inputs, jobs, _ = events(root/(name+".jsonl"), mode, record["source"], 1, 4096)
        check(inputs[0]["physical_ids_sha256"] == prefix
              and [j["warmup"] for j in jobs] == [1, 0, 0, 0]
              and [[j["prefill_ns"], j["decode_ns"]] for j in jobs] == run["ns"],
              "wrong 2K prefix or warmup")
        hashes.update(id_hash(j["output_ids"]) for j in jobs)
        key = name.split("-")[2]+"-"+name.split("-")[3]
        group = groups.setdefault(key, dict(pp=[], tg=[], first_pp=[], first_tg=[]))
        for i, phase in enumerate(("pp", "tg")):
            values = [(2048 if i == 0 else 128)*1e9 / x[i] for x in run["ns"]]
            check(isclose(median(values[1:]), run[phase]), "warmup mixed into short arm")
            group[phase].append(median(values[1:]))
            group["first_"+phase].append(values[0])
    check(len(hashes) == 1 and {k: len(v["pp"]) for k, v in groups.items()}
          == {"ar-base": 4, "ar-trial": 4, "mtp-base": 2}, "incorrect short population")
    return dict(build=record["source"], binary=record["bench_sha256"], output=hashes.pop(),
                criterion=record["criterion"], outcome=record["outcome"],
                groups={k: {p: rates(v) for p, v in g.items()} for k, g in groups.items()})


def released_cohort(ref):
    check(len(set(ref["input_sha256"])) == 8, "eight distinct prompts required")
    result = {}
    outputs = ref["output_parity"]["ar-a"]["per_user_output_sha256"]
    check(len(outputs) == 8, "incomplete release outputs")
    for mode in MODES:
        names = [mode+"-"+suffix for suffix in ("a", "b")]
        check(all(ref["output_parity"][n]["per_user_output_sha256"] == outputs
                  and ref["output_parity"][n]["mismatched_ids"] == 0 for n in names),
              "release output mismatch")
        result[mode] = {}
        for phase in ("prefill_tps", "decode_tps"):
            series = rates([ref["samples"][n][phase] for n in names])
            check(isclose(series["pooled"], ref["timing"][phase][mode]), "wrong pooled reference")
            result[mode][phase[:-4]] = series
    return dict(binary=ref["binary_sha256"], inputs=ref["input_sha256"], outputs=outputs,
                modes=result)


def check_cohort(inputs, jobs, ref):
    for group in (inputs, jobs):
        check(sorted(x["user"] for x in group) == list(range(8)), "missing or duplicate user")
    for x in inputs:
        check(len(x["physical_ids"]) == 8192
              and x["physical_ids_sha256"] == ref["inputs"][x["user"]], "different C8 input")
    for x in jobs:
        check(not x["warmup"] and id_hash(x["output_ids"]) == ref["outputs"][x["user"]],
              "different C8 output")


def fair_group(remote, trials, build, mode, ref, expected):
    check(len(trials) == 2, "unexpected cohort population")
    for trial in trials:
        path = remote/(trial["name"]+".jsonl")
        check(sha(path) == trial["log_sha256"], "changed trial")
        _, inputs, jobs, samples = events(path, mode, build, 8, 16384)
        check_cohort(inputs, jobs, ref)
        check(len(samples) == 1 and clocks(samples[0]) == trial["ns"], "phase clock mismatch")
    out = {}
    for key, tokens in (("prefill", 65536), ("decode", 1024)):
        series = rates([tokens*1e9/t["ns"][key] for t in trials])
        check(isclose(series["pooled"], expected[key]["pooled"]), "different denominator")
        out[key] = series
    return out


def serial_order(lines):
    """Check all four chunks of each prompt and the batch before each next grant."""
    turns = intervals(lines)
    events = [line.split()[2:] for line in lines if line.startswith("G01_HTTP trace ")]
    for i, turn in enumerate(turns):
        first, last = turn["grant"], turn["release"]
        check([int(x[1]) for x in events[first-1:last]] == [12]+[1, 2]*4+[13],
              "expected one uninterrupted four-chunk turn")
        if i+1 < len(turns):
            gap = events[last:turns[i+1]["grant"]-1]
            check([int(x[1]) for x in gap] == [3, 4], "expected one complete batch between turns")
    return turns, len(events)


def serial_proof(path, recorded):
    turns, count = serial_order(path.read_text().splitlines())
    check(count == recorded["records"] and recorded["gaps"] == [1]*7
          and recorded["owners"] == 8 and len(recorded["routes"]) == 32, "changed probe")
    return dict(owners=len(turns), chunks=sum(len(t["chunk_ends"]) for t in turns),
                resumed_widths=[t["width"] for t in turns], trace_sha256=sha(path),
                full_batches=recorded["widths"].count(8))


def serial_window(scope, pin, model, ref, build, binary):
    plan, review, record = release(scope, pin)
    root = scope/"remote"
    check(plan["assets"]["bench"]["sha256"] == binary
          and plan["assets"]["bench"]["identity"]["build_id"] == build
          and not plan["rehearsal"] and not plan["future_grant"], "wrong serial build")
    names = [s["name"] for s in plan["work"] if not s["name"].startswith("preflight-")]
    check(set(names) == set(review["trials"]), "incomplete review")
    status = read(root/"strong-closure.json")
    check(len(status["scans"]) == 2 and
          all(not (x["kfd"] or x["owned_pids"] or any(x["groups"].values()))
              for x in status["scans"]), "incomplete retirement")
    record["peak_mc"] = max(read(root/(n+"-exit.json"))["peak_cpu_mc"] for n in names)
    check(record["peak_mc"] <= plan["cpu_limit_mc"], "thermal limit")
    model_id = plan["model_assets"]["qwen_"+model]
    identity = dict(filename=Path(model_id["path"]).name, bytes=model_id["stat"]["bytes"],
                    header_bytes=model_id["header_bytes"], header_sha256=model_id["header_sha256"])
    timing_env = None
    modes = {}
    for mode in MODES:
        probe = model+"-"+mode+"-0-probe"
        witness = serial_proof(root/(probe+".stderr"), review["probes"][mode])
        samples = []
        for name in names:
            if not name.startswith(model+"-"+mode+"-"):
                continue
            step = next(s for s in plan["work"] if s["name"] == name)
            argv = step["argv"]
            check(argv[argv.index("--model")+1] == model_id["path"]
                  and ("--mtp" in argv) == (mode == "mtp"), "wrong model or mode")
            path = root/(name+".jsonl")
            header, inputs, jobs, runs = events(path, mode, build, 8, 16384)
            check(header["scheduler_policy"] == "cold-exclusive" and
                  header["cohort_stride_tokens"] == header["cohort_prompt_tokens"] == 8192
                  and header["rope_scaling"] == "native" and header["cache_policy"] == "off"
                  and not header["live_session_cache"] and header["output_limit"] == 128
                  and header["reasoning_mode"] == "on", "wrong serial protocol")
            check_cohort(inputs, jobs, ref)
            row = review["trials"][name]
            check(len(runs) == 1 and row["exact_rows"] == 8 and all(j["prefill_calls"] == 4 for j in jobs)
                  and row["counts"] == review["trials"][probe]["counts"], "changed counts")
            if name == probe:
                continue
            check(name.endswith("-bench"), "unexpected observer")
            env = {k: v for k, v in step["env"].items() if k.startswith("LIE_")}
            if timing_env is None:
                timing_env = env
            check(env == timing_env, "changed flags between modes")
            times = clocks(runs[0])
            calls = runs[0]["decode_batches"] + runs[0]["decode_single_calls"]
            check(calls == row["singles"] + row["batches"] and
                  isclose(1024e9/times["decode"], row["decode"]) and
                  isclose(65536e9/times["prefill"], row["prefill"]), "different clock")
            samples.append(dict(ns=times, log_sha256=sha(path), calls=calls, name=name,
                                accepted=row["accepted"], drafted=row["drafted"]))
        check(len(samples) == (4 if model == "q2" else 2), "incomplete timings")
        modes[mode] = dict(probe=witness, samples=samples,
                           prefill=rates([65536e9/t["ns"]["prefill"] for t in samples]),
                           decode=rates([1024e9/t["ns"]["decode"] for t in samples]))
    return dict(window=record, modes=modes, equal_prompt_logits=review["same_logits"],
                model=identity, flags=timing_env, probe_binary=plan["assets"]["probe"]["sha256"],
                decode_cost=decode_cost(modes))


def decode_cost(modes):
    """Fixed 1,024 committed tokens in each arm. Estimate the time budget per batch."""
    ar, mtp = (modes[k]["samples"] for k in MODES)
    check(len(ar) == len(mtp) and len(ar) > 0, "unequal trial counts")
    totals = [sum(t["ns"]["decode"] for t in rows) for rows in (ar, mtp)]
    calls = [sum(t["calls"] for t in rows) for rows in (ar, mtp)]
    check(min(calls+totals) > 0, "invalid costs")
    return dict(ar_calls=calls[0], mtp_calls=calls[1], ar_ms=totals[0]/calls[0]/1e6,
                mtp_ms=totals[1]/calls[1]/1e6, mtp_break_even_ms=totals[0]/calls[1]/1e6,
                tg_delta_pct=100*(totals[0]/totals[1]-1))


def cohorts(pairs, integrated, evidence):
    path = RELEASE/"concurrent-8k.json"
    check(sha(path) == COHORT, "release cohort changed")
    published = read(path)
    refs = {model: released_cohort(published["results"][model]) for model in MODELS}
    check(pairs["corpus"] == integrated["inputs_sha256"]
          and pairs["protocol"].startswith("C8 simultaneous FAIR")
          and integrated["policy"] == "cold-exclusive", "invalid policy or corpus")
    fair = {}
    remote = evidence/"g01-c8-physical-pairs-20261216-r1/remote"
    for arm, version in pairs["versions"].items():
        fair[arm] = {}
        for key, summary in pairs["summary"].items():
            model, mode = key.split("-")
            group = [r for r in pairs["trials"] if r["name"].startswith(key+"-") and r["arm"] == arm]
            expected = {k: summary[k][arm] for k in ("prefill", "decode")}
            fair[arm][key] = fair_group(remote, group, version["build"], mode, refs[model], expected)
    build, binary = integrated["build"], integrated["binaries"]["bench"]
    q2 = serial_window(evidence/"g01-q2-c8-integrated-20261217-r1",
                       "3d3500d76077efd8b5a7a3d9ce101c52d226801d4dda8a31ff2297204ae61825",
                       "q2", refs["q2"], build, binary)
    for mode, row in q2["modes"].items():
        check(row["probe"]["trace_sha256"] == integrated["probes"]["arms"][mode]["trace_sha256"]
              and all(isclose(row[k]["pooled"], integrated["phases"][mode][k]["pooled"])
                      for k in ("prefill", "decode")), "different integrated controls")
    q4 = serial_window(evidence/"g01-q4-c8-serial8k-20261218-r1",
                       "9f95c8c2baa72fceef71b81ab14566f1bc16bfafc4d0f6b79c448115136b19ef",
                       "q4", refs["q4"], build, binary)
    check(q2["flags"] == q4["flags"] and q2["probe_binary"] == q4["probe_binary"],
          "cannot pool unrelated runtime configurations")
    return dict(published=refs, release_sha256=COHORT, versions=pairs["versions"], fair=fair,
                serial_build=build, serial_binary=binary, serial_q2=q2, serial_q4=q4)


def report(evidence):
    def pinned(name):
        path = VALIDATION/("g01-halo-"+name+".json")
        check(sha(path) == PINS[name], "receipt changed: "+name)
        return read(path)

    long = walk(pinned("unified-walk256k-2026-12-12"), evidence)
    early = {m: early_walk(m, pinned(n+"-2026-12-16"), long)
             for m, n in (("q2", "q2-bitmap-auto"), ("q4", "q4-quad-walk8k"))}
    short = {}
    for model in MODELS:
        control = pinned(model+"-ar-key-auto-2026-12-17")
        short[model] = short_control(model, control, evidence, long["prefix_sha256"])
        path = VALIDATION/("g01-halo-"+model+"-ar-key-quality-2026-12-17.json")
        tasks = read(path)
        check(len(tasks["cases"]) == 3 and all(set(group) == {"exact_recall", "structured_math",
                                                              "typed_tool"}
              and all(case["ok"] for case in group.values()) for group in tasks["cases"].values()),
              "incomplete short task gate")
        short[model]["prior_tasks"] = dict(sha256=sha(path), source=tasks["source"], passed=9,
                                            same_binary_payload=tasks["device_sha256"] == control["hip"][1])
    c8 = cohorts(pinned("physical-c8-2026-12-16"), pinned("q2-c8-integrated-2026-12-17"), evidence)
    return dict(walk=long, early=early, native_4096=short, cohort_8192=c8, sources=PINS)


def table(data):
    """Render only checked values. A walk and a new process have different clocks."""
    out = ["### C1 through 256K, December 5 to December 12",
           "",
           "| Model | Release PP / TG | Unified PP / TG | Δ PP s | Δ TG s | Slower PP after 8K |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, case in data["walk"]["cases"].items():
        a, b = (case["arms"][x] for x in ("published", "unified"))
        pp, tg = (b[k]["seconds"]-a[k]["seconds"] for k in ("pp", "tg"))
        slower = sum(x["pp"]["slower"] for k, x in case["bands_end_k"].items() if int(k) > 8)
        out.append(f"| {key.upper()} | {a['pp']['pooled']:.2f} / {a['tg']['pooled']:.2f} | "
                   f"{b['pp']['pooled']:.2f} / {b['tg']['pooled']:.2f} | {pp:+.3f} | {tg:+.3f} | "
                   f"{slower}/124 |")
    out.extend(["", "### C1 at 2K with two allocations", "",
                "| Model | YaRN2 PP / TG | Native PP / TG | Native PP first process turn |",
                "| --- | ---: | ---: | ---: |"])
    for model in MODELS:
        for mode, group in (("ar", "ar-trial"), ("mtp", "mtp-base")):
            row = data["early"][model]["cases"][mode]["increments"][0]
            ctl = data["native_4096"][model]["groups"][group]
            out.append(f"| {model.upper()} {mode.upper()} | {row['pp_current']['median']:.2f} / "
                       f"{row['tg_current']['median']:.2f} | {ctl['pp']['median']:.2f} / "
                       f"{ctl['tg']['median']:.2f} | {ctl['first_pp']['median']:.2f} |")
    c8 = data["cohort_8192"]
    out.extend(["", "### C8 at 8K per user, aggregate tokens/s", "",
                "| Model | Dec 5 PP / TG | Dec 16 FAIR PP / TG | Serial PP / TG | Serial PP range | Serial TG range |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for model in MODELS:
        for mode in MODES:
            arms = (c8["published"][model]["modes"][mode],
                    c8["fair"]["bench"][model+"-"+mode], c8["serial_"+model]["modes"][mode])
            cells = [f"{a['prefill']['pooled']:.2f} / {a['decode']['pooled']:.2f}" for a in arms]
            cells.extend(f"{a['low']:.2f}–{a['high']:.2f}"
                         for a in (arms[2]["prefill"], arms[2]["decode"]))
            out.append(f"| {model.upper()} {mode.upper()} | " + " | ".join(cells) + " |")
    out.extend(["", "| Serial C8 | Calls per cohort AR / MTP | AR ms/call | MTP ms/call | MTP break-even ms | TG change |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for model in MODELS:
        m = c8["serial_"+model]
        cost = m["decode_cost"]
        calls = " / ".join(",".join(str(n) for n in sorted({s["calls"] for s in m["modes"][k]["samples"]}))
                           for k in MODES)
        out.append(f"| {model.upper()} | {calls} | {cost['ar_ms']:.3f} | {cost['mtp_ms']:.3f} | "
                   f"{cost['mtp_break_even_ms']:.3f} | {cost['tg_delta_pct']:+.3f}% |")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "Halo table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
