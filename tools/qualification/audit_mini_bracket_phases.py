# SPDX-License-Identifier: MIT
"""Measure where adding the [ DRY breaker changes scores on fixed Mini token histories."""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
import hashlib
import json
import struct

from audit_mini_decision_histories import sampler
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, read, require, sha


def breaker_tables(api):
    tables = read(EVIDENCE / "mini-bracket-dry-20261119/tables.json")
    pins = read(REPORTS / "mini-dry-square-bracket-2026-11-19.json")["settings"]["independent_table_sha256"]
    compiled = []
    for table, pin in zip(tables, pins, strict=True):
        heads = table["token_heads"]
        bits = b"".join(struct.pack("<II", head, 0) for head in heads)
        require(hashlib.sha256(bits).hexdigest() == pin, "breaker vocabulary")
        compiled.append(api["ns"]["records"]([dict(head=v, tail=[]) for v in heads]))
    require(tables[0]["token_heads"] == [b.head for b in api["breakers"]], "deployed breaker table")
    return compiled


def replay(api, tables, options, prompt, output, close, terminal):
    ns = api["ns"]
    stats = {}
    checks = 0
    window = list(prompt[-64:])
    with ExitStack() as stack:
        states = []
        for table in tables:
            state = api["P"]()
            require(api["create"](ctypes.byref(options), 248320, table, len(table),
                                  16 * 1024 * 1024, ctypes.byref(state)) == 0, "DRY allocation")
            stack.callback(api["destroy"], state)
            states.append(state)
            require(api["accept"](state, ns["u32"](window), len(window)) == 0, "prompt history")
        for i, chosen in enumerate([*output, terminal]):
            channel = "stop" if i == len(output) else "visible" if i > close else "close" if i == close else "reasoning"
            counts = stats.setdefault(channel, Counter())
            # A nonzero deduction can only target a token already in the history window.
            support = sorted(set(window) | {chosen})
            rows = []
            for state in states:
                api["prepare"](state)
                rows.append([api["adjust"](state, t, 0.0) for t in support])
            old, new = rows
            changed = old != new
            emitted = support.index(chosen)
            require(all(a <= b <= 0 for a,b in zip(old,new,strict=True)), "additional breaker increased a deduction")
            if i % 2048 == 0 or channel in ("close","stop") or (changed and counts["changed_rows"] < 3):
                for computed,tab in zip(rows,tables,strict=True):
                    FloatRow = api["F"] * len(support)
                    reference = FloatRow()
                    require(ns["ref_dry"](FloatRow(),len(support),ns["u32"](support),ns["u32"](window),
                                          len(window),ctypes.byref(options),tab,len(tab),reference) == 0
                            and list(reference) == computed, "independent DRY row")
                checks += 1
            counts.update(positions=1, changed_rows=int(changed), emitted_deduction_reduced=int(new[emitted] > old[emitted]),
                          emitted_deduction_removed=int(old[emitted] < 0 and new[emitted] == 0))
            val = api["U"](chosen)
            for state in states:
                require(api["accept"](state,ctypes.byref(val),1) == 0, "output history")
            window = (window + [chosen])[-64:]
    return stats, checks


def task(name, api, tables, options, expected_server):
    folder = EVIDENCE / name
    stage = folder / name
    proof = read(folder / "collection-verification.json")
    require(proof["inventory_verified"] and proof["external_passed"] and
            sha(stage/"strong-closure.json") == proof["strong_sha256"] and sha(stage/"plan.json") == proof["plan_sha256"], name)
    inventory = read(stage/"strong-closure.json")["artifact_hashes"]
    def load(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = load(stage/"plan.json")
    require(plan["server_sha256"] == expected_server and plan["expected_dry_defaults"] == dict(
        multiplier=1,base=1.75,allowed_length=8,penalty_last_n=64,sequence_breakers=[":","*",'"']), "control profile")
    job, = plan["evaluation"]["jobs"]
    q = stage/"q2"
    receipt, = (q/"benchmark/jobs"/job["job_name"]).glob("*__*/result.json")
    result = load(receipt)
    def end(side):
        return load(q / (job["task"] + "-" + side + ".json"))["completions"]["last"]["job_id"]
    lo, hi = end("before"), end("after")
    counts = {}
    independent = 0
    for job_id in range(lo+1,hi+1):
        wf, = (q/"request-witness").glob(f"*-{job_id}.0.witness.json")
        witness = load(wf)
        prompt, output = [load(wf.with_name(wf.name.replace("witness.json", key+".json"))) for key in ("prompt","output")]
        require(witness["retired"] and witness["physical_ids_complete"] and witness["forced_reasoning_tokens"] == 0 and
                witness["terminal_token"] == 248046 and witness["finish"] == 1 and len(prompt) == witness["prompt_tokens"]
                and len(output) == witness["output_tokens"], "native input and finish")
        close = output.index(248069) if 248069 in output else len(output)
        require(output.count(248069) <= 1 and min(close+1,len(output)) == witness["reasoning_tokens"], "channel boundary")
        channels, checked = replay(api,tables,options,prompt,output,close,witness["terminal_token"])
        independent += checked
        for channel, row in channels.items():
            counts.setdefault(channel, Counter()).update(row)
    return dict(task=job["task"], scope=name, strong_sha256=proof["strong_sha256"], source_receipt_sha256=sha(receipt),
                measured_reward=result["verifier_result"]["rewards"], requests=hi-lo, channels=counts,
                reference_checked_positions=independent)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--also", action="append", default=[], help="Additional strongly closed single-task control of the same profile.")
    args = cmd.parse_args()
    matched = read(REPORTS/"mini-three-medium-reruns-r1359-2026-11-22.json")
    api = sampler()
    tables = breaker_tables(api)
    options = api["ns"]["opts"](mult=1.0,allowed=8,window=64)
    names = [t["source"] for t in matched["trials"]] + args.also
    require(len(names) == len(set(names)), "duplicate trial")
    rows = [task(n,api,tables,options,matched["server_sha256"]) for n in names]
    print(json.dumps(dict(server_sha256=matched["server_sha256"], trials=rows,
        method="Both policies use the original physical prompts and accepted outputs. Changed rows can include unselected tokens. Neural probabilities, alternative responses and alternative task rewards are not measured."), indent=2))
