#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay a long Spark HTTP cohort from local evidence. No inference or network."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from c8_http_turns_review import events
from spark_deep_http import CASES, COMPLETED, PEERS, fixture, options
from spark_qsa_walk import verify_build
from spark_release import digest, release, require


def responses(result, width):
    inputs = fixture()
    facts = re.findall(r"label of the (?:western|eastern) depot is ([A-Z]+)\.",
                       inputs["archive"]["messages"][0]["content"])
    require(len(facts) == 2, "missing reference facts")
    controls = {"seven", "grant", "ninth", "second", "disconnect", "retired"} if width == 8 else set()
    require(result.keys() == set(COMPLETED) | controls, "unexpected requests")
    if width == 8:
        require(result["seven"]["active"] == 7 and result["ninth"]["status"] == 429
                and result["ninth"]["body"]["error"]["code"] == "queue_full", "saturation")
    replies = {}
    for key in COMPLETED:
        rec = result[key]
        dates, frames = zip(*rec["frames"])
        require(rec["status"] == 200 and len({f["id"] for f in frames}) == 1
                and list(dates) == sorted(dates) and rec["start"] <= dates[0] <= dates[-1] <= rec["done"],
                "incomplete SSE "+key)
        usage, = [f["usage"] for f in frames if f.get("usage")]
        end, = [f for f in frames if any(c.get("finish_reason") for c in f["choices"])]
        text = "".join(c["delta"].get("content") or "" for f in frames for c in f["choices"])
        t = end["lie_timings"]
        n, out = usage["prompt_tokens"], usage["completion_tokens"]
        require(text and t["valid"] and n == t["prefill_tokens"] > 0 and out == t["decode_tokens"] > 0
                and out <= inputs[key]["max_tokens"] and t["decode_mode"] == "ar"
                and not any(t[name] for name in ("cached_tokens", "ssd_cached_tokens",
                                                 "mtp_drafted_tokens", "mtp_accepted_tokens"))
                and t["prefill_calls"] == (n+2047)//2048, "timing or usage "+key)
        if key == "archive":
            require(n >= 133120, "short archive")
        replies[key] = dict(prompt=n, generated=out, text_sha256=digest(text.encode()),
                            finish=end["choices"][0]["finish_reason"])
        if key == "archive":
            replies[key]["both_labels_in_order"] = text.strip() == " ".join(facts)
    return replies


def schedule(rows, result, width, counters):
    """Match every begin and return, including the interrupted second chunk."""
    victim = 8 if width == 8 else None
    archive = 9 if victim else 8
    peers = set(range(1, 8))
    jobs = set(range(1, archive+2))
    active, grants, releases, retired, positions = set(), {}, {}, {}, {}
    batches, chunks = [], defaultdict(list)
    generated = Counter()
    busy = owner = None
    peak = 0
    for seq, clock, code, status, batch in rows:
        keys = {k for k, *_ in batch}
        k, pos, count, _ = batch[0]
        cancelled = k == victim and (code in (11, 13) or code == 2 and len(chunks[k]) == 2)
        require(status == (4 if cancelled else 0) and all(row[3] == status for row in batch)
                and (len(batch) == 1 or code in (3, 4)), "unexpected scheduler status")
        if code == 0:
            require(k == len(positions)+1 and k in jobs, "admission")
            positions[k] = 0
            active.add(k)
            peak = max(peak, len(active))
            continue
        require(keys <= active, "inactive dispatch")
        if code == 12:
            require(owner is busy is None and k == len(grants)+1 and pos == 0, "cold FIFO")
            if victim and k == archive:
                require(active == peers | {archive} and victim in retired, "missing peer at grant")
            owner = k
            grants[k] = (seq, clock)
        elif code == 1:
            require(k == owner and busy is None and pos == positions[k]
                    and pos % 2048 == 0 and 0 < count <= 2048, "interleaved prefill")
            chunks[k].append((seq, clock, pos+count))
            busy = (1, batch)
        elif code == 2:
            require(k == owner and busy and busy[0] == 1 and count == (0 if status else busy[1][0][2])
                    and pos == positions[k]+count, "prefill return")
            positions[k] = pos
            chunks[k][-1] += (clock,)
            busy = None
        elif code == 13:
            require(k == owner and busy is None and chunks[k] and pos == positions[k], "early release")
            owner = None
            releases[k] = (seq, clock)
        elif code == 3:
            require(owner is busy is None and victim not in keys
                    and all(j in releases and p == positions[j] and credit > 0
                            for j, p, credit, _ in batch), "decode inside cold turn or missing credit")
            batches.append((seq, clock, keys))
            busy = (3, batch)
        elif code == 4:
            require(busy and busy[0] == 3, "decode return")
            for (j, p, advance, _), (before, start, credit, _) in zip(batch, busy[1], strict=True):
                require(j == before and p == start+advance and 0 <= advance <= credit, "credit drift")
                positions[j] = p
                generated[j] += advance
            busy = None
        elif code == 11:
            require(k in releases and not (busy and k in {r[0] for r in busy[1]}), "early retirement")
            retired[k] = (seq, clock)
            active.remove(k)
        else:
            require(code in (5, 6), "cache or unknown event")
    require(peak == width and not active and owner is busy is None and jobs == retired.keys()
            == releases.keys() == grants.keys(), "unfinished turns")
    widths = Counter(len(b) for _, _, b in batches)
    x = counters["executor"]
    require(x["decode_started"] == x["decode_returned"] == len(batches)
            and x["decode_single_calls"] == widths[1] and x["decode_batches"] == len(batches)-widths[1]
            and x["decode_batch_rows"] == sum(w*n for w, n in widths.items() if w > 1)
            and x["prefill_started"] == x["prefill_returned"] == sum(map(len, chunks.values()))
            and sum(generated.values()) == counters["generated_tokens"], "execution counters")
    report = dict(events=len(rows), peak=peak, cold_turns=len(grants), prefill_calls=x["prefill_started"],
                  archive_chunks=len(chunks[archive]), archive_tokens=chunks[archive][-1][2],
                  archive_exclusive_ms=(releases[archive][1]-grants[archive][1])/1e6,
                  decode_batches_by_width=dict(sorted(widths.items())), overlapping_prefills=0,
                  decode_during_cold=0)
    if victim:
        _, second = chunks[victim]
        require(grants[victim][0] == result["grant"] and result["second"] == second[0]
                and second[1] < result["disconnect"] <= second[3] <= releases[victim][1]
                <= retired[victim][1] and result["retired"] == retired[victim][0], "cancel timing")
        require(any(ids == peers and n < grants[victim][0] for n, _, ids in batches)
                and any(ids == peers and releases[victim][0] < n < grants[archive][0]
                        for n, _, ids in batches), "seven peers did not resume")
        after = [(n, t, ids) for n, t, ids in batches if n > releases[archive][0]]
        require(after and after[0][2] == peers | {archive}, "eight-way resumption")
        # Observe the user-visible pause separately from scheduler clocks.
        gaps = []
        for name in PEERS:
            stamps = [time for time, f in result[name]["frames"]
                      if any(c["delta"].get("content") for c in f["choices"])]
            require(len(stamps) > 1, "peer has no content interval")
            gaps.append(max(b-a for a, b in zip(stamps, stamps[1:]))/1e6)
        report.update(ninth=429, peer_max_content_gap_ms=gaps, cancel_to_retire_ms=(retired[victim][1]-result["disconnect"])/1e6,
                      first_resumed_width=len(after[0][2]), resume_ms=(after[0][1]-releases[archive][1])/1e6)
    return report, generated


def physical(lines, generated, flags, width, expected_layouts=None):
    """Match provider arguments, phase descriptors and emitted IDs to the trace."""
    prompts, selected = defaultdict(list), defaultdict(list)
    binds, workspace, free = Counter(), set(), []
    active = None
    decode_rows = 0
    for line in lines:
        if line.startswith("G01_HTTP trace "):
            _, _, _, kind, status, nrows, job, pos, count, *_ = line.split()
            if kind in ("3", "4"):
                decode_rows = int(nrows) if kind == "3" else 0
            if kind == "1":
                require(active is None, "two provider calls")
                active = ("scheduled", int(job), int(pos)+int(count))
            if kind == "2":
                require(active == ("returned", int(job), int(status)), "provider return")
                active = None
        elif line.startswith("G01_HTTP begin "):
            require(active and active[0] == "scheduled" and int(line.split()[2]) == active[2],
                    "provider frontier")
            active = ("begun", *active[1:])
        elif line.startswith("G01_INPUT "):
            n, *ids = map(int, line.split()[1:])
            require(active and active[0] == "begun" and active[2] == n
                    and len(prompts[active[1]])+len(ids) == n and 0 < len(ids) <= 2048
                    and min(ids) >= 0, "input chunk")
            prompts[active[1]].extend(ids)
            active = ("bound", active[1], len(ids))
        elif line.startswith("G01_QSA "):
            _, phase, *data = line.split()
            count, layers, mask, size, remaining, total = map(int, data)
            require(layers == 12 and size > 0 and count > 0, "descriptor")
            # For a cohort this hook observes workspace sizing before
            # compute_bind_*_cohort sets DECODE and the live row count.
            # The capacity descriptor is distinct from a prompt dispatch.
            if phase == "pp" and active is None:
                require(width == 8 and count == width and decode_rows > 1 and mask == 0,
                        "unexpected cohort sizing or prefill flags during decode")
                phase = "cohort_sizing"
            elif phase == "pp":
                require(active and active[0] == "bound" and active[2] == count
                        and 0 < remaining <= total, "prefill memory")
                if expected_layouts is None:
                    require(mask == flags, "prefill flags")
                else:
                    frontier = len(prompts[active[1]])
                    require((mask, size) == expected_layouts.get((frontier, count)), "wrong replan")
                active = ("executing", active[1])
                workspace.add(size)
                free.append(remaining)
            else:
                require(phase == "tg" and active is None and decode_rows and count == 1 and mask == 0, "decode policy")
            binds[phase] += 1
        elif line.startswith("G01_HTTP end "):
            require(active and active[0] == "executing", "missing prefill descriptor")
            active = ("returned", active[1], int(line.split()[2]))
        elif line.startswith("G01_HTTP id "):
            key, token = map(int, line.split()[2:])
            require(active is None and token >= 0, "publication during prefill")
            selected[key].append(token)
    require(active is None and binds["pp"] and binds["tg"] and set(selected) == set(generated)
            and all(len(selected[j]) == n for j, n in generated.items()), "output coverage")
    witness = dict(prefill_mask=flags, decode_mask=0, descriptor_counts=dict(binds),
                   min_sampled_free_bytes=min(free), max_prefill_workspace_bytes=max(workspace))
    if expected_layouts is not None:
        witness["requested_prefill_mask"] = witness.pop("prefill_mask")
    return prompts, selected, witness


def trial(plan, files, case, mode, width, expected_layouts=None):
    read = lambda suffix: json.loads(files[case+suffix])
    stage = f'{plan["root"]}/run/{plan["label"]}'
    model = plan["model_root"]+"/Qwen3.8-Flash-Next-Q2.gguf"
    server = f"{stage}/build/server-{mode}"
    argv = read(".argv.json")
    expected = options(server, model, int(argv[argv.index("--port")+1]),
                       int(argv[argv.index("--management-port")+1]), width)
    require(argv == expected and read("-exit.json") == dict(exit=0, argv=[
        "/usr/bin/python3", "-B", stage+"/source/tools/qualification/qwen-mtp-confidence/spark_deep_http.py",
        server, model, stage+"/"+case]) and read(".server-exit.json") == {"exit": 0}, "command or exit")
    for suffix in (".ready.json", ".final.json"):
        snap = read(suffix)
        state = snap["scheduler"]
        backend = snap["backend"]
        require(backend["build_id"] == plan["commit"] and not backend["mtp"]
                and backend["native_batch_capacity"] == width and backend["context_tokens"] == 262144
                and backend["engine"] == "qwen4exp-cuda" and backend["model"] == "g01-original-qwen"
                and not snap["cache"]["hits"] and state["max_active"] == width
                and state["policy"] == "cold-exclusive" and all(state[k] == 0 for k in (
                    "active", "queued", "output_blocked", "failed", "output_validation_errors")), "server state")
    require(state["completed"] == len(COMPLETED)
            and state["cancelled"] == state["executor"]["cancel_during_prefill"] == int(width == 8),
            "completion counters")
    log = files[case+".server.log"]
    lines = log.splitlines()
    result = read(".result.json")
    summary = responses(result, width)
    info, generated = schedule(list(events(lines)), result, width, state)
    prompts, selected, witness = physical(lines, generated, 0 if case == "generic" else 7, width, expected_layouts)
    require(witness["descriptor_counts"]["pp"] == info["prefill_calls"], "prefill counts")
    info.update(witness, server_log_sha256=digest(log.encode()),
                results_sha256=digest(files[case+".result.json"].encode()))
    # Peers have distinct prompt IDs and may be admitted in a different order.
    lookup = {}
    for job, ids in selected.items():
        key = digest(json.dumps(prompts[job]).encode())
        require(key not in lookup, "duplicate physical request")
        lookup[key] = dict(prompt=len(prompts[job]), generated=len(ids),
                           selected_sha256=digest(json.dumps(ids).encode()))
    require(sorted((r["prompt"], r["generated"]) for r in summary.values())
            == sorted((r["prompt"], r["generated"]) for r in lookup.values())
            and info["archive_tokens"] == summary["archive"]["prompt"], "physical and HTTP counts")
    return info, summary, lookup


def client_memory(plan, files, cases):
    servers = {}
    memory = defaultdict(list)
    for name in cases:
        proc = json.loads(files[name+".server-identity.json"])
        servers[proc["pid"], proc["start_ticks"], proc["process_group"]] = name
    for line in files["observations.jsonl"].splitlines():
        clients = json.loads(line)["clients"]
        require(len(clients) <= 1, "overlapping servers")
        for client in clients:
            key = client["pid"], client["start_ticks"], client["group"]
            require(client["owned"] and key in servers and not client["reference"], "client identity")
            memory[servers[key]].append(int(client["memory_mib"]))
    require(list(memory) == list(cases), "missing server samples or wrong order")
    for name, values in memory.items():
        require(0 < max(values) <= plan["memory_budget_mib"], "GPU client budget")
        cases[name].update(gpu_client_samples=len(values), peak_sampled_client_mib=max(values))


def review(root):
    plan, files, info = release(root)
    require(plan["cases"] == [[name, *v] for name, v in CASES.items()] and plan["reserve_gib"] == 6
            and set(info["binaries_sha256"]) == {"server-OFF", "server-ON"}
            and len(set(info["binaries_sha256"].values())) == 2, "wrong campaign")
    here = Path(__file__).parent
    template = (here / "spark-deep-http-build.sh.in").read_text()
    require(template.replace("@COMMIT@", plan["commit"]) == plan["command"], "unexpected probe")
    for driver in ("spark_deep_http.py", "c8_http_turns.py"):
        require(digest((here / driver).read_bytes()) ==
                plan["source_files"]["tools/qualification/qwen-mtp-confidence/"+driver], "driver mismatch")
    verify_build(plan, files, http=True)
    views = {k: trial(plan, files, k, *v) for k, v in CASES.items()}
    info["cases"] = {name: value[0] for name, value in views.items()}
    client_memory(plan, files, info["cases"])
    _, control, ids = views["single"]
    info["reference"] = control
    info["physical_to_selected"] = ids
    info["responses_match"] = all(v[1] == control for v in views.values())
    info["exact_streams"] = {k: sum(v[2].get(p) == out for p, out in ids.items()) for k, v in views.items()}
    info["quality"] = {k: v[1]["archive"]["both_labels_in_order"] for k, v in views.items()}
    frozen = json.loads(files["review.json"])
    require(frozen["quality"] == info["quality"] and frozen["matched_protocol"]
            == (info["exit"] == 0) == (all(info["quality"].values()) and info["responses_match"]),
            "independent and frozen review differ")
    info["selected_tokens"] = sum(row["generated"] for row in control.values())
    info["passed"] = info["exit"] == 0 and all(n == len(COMPLETED) for n in info["exact_streams"].values())
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    receipt = review(parser.parse_args().scope)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    raise SystemExit(0 if receipt["passed"] else 1)
