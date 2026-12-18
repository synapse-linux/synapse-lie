#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Grade two cold C8 cohorts, correlating answers, physical IDs and the narrow HC trace."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from gdn_pair.quality_cases import cases
from gdn_quality import compare_answers, digest, dispatch, oracle, score


def check(ok, why):
    if not ok:
        raise ValueError(why)


def inputs():
    return [{key: dict(model="g01-original-qwen", messages=messages, temperature=0,
                       stream=False, max_tokens=128, chat_template_kwargs={"preserve_thinking": True})
             for key, messages in cases(turn)} for turn in (0, 1)]


def hc_trace(rows, widths):
    """Match wide targets to the 97 packed up projections per target, by group count."""
    sym = "HcF16Batch8PackedKernel<10240u, 320u, true>("
    groups = []
    ids = set()
    for row in sorted(rows, key=lambda r: int(r["Dispatch_Id"])):
        if sym not in row["Kernel_Name"]:
            continue
        key = int(row["Dispatch_Id"])
        check(key > 0 and key not in ids and int(row["End_Timestamp"]) > int(row["Start_Timestamp"]),
              "duplicate or invalid projection")
        ids.add(key)
        check(row["Kind"] == "KERNEL_DISPATCH" and "lie::qwen_hip::small::" in row["Kernel_Name"]
              and int(row["Grid_Size_X"]) == 10240*32 and int(row["Workgroup_Size_X"]) == 128
              and all(int(row[k]) == 1 for k in ("Grid_Size_Z", "Workgroup_Size_Y", "Workgroup_Size_Z")),
              "wrong projection geometry")
        groups.append(int(row["Grid_Size_Y"]))
    expected = [n//8 for n in widths if 8 < n <= 16 for _ in range(97)]
    check(expected and groups == expected, "missing or extra packed target projection")
    return dict(packed=len(groups), one_group=groups.count(1), two_groups=groups.count(2))


def answers_and_widths(root, plan, name):
    def read(suffix):
        return json.loads((root/(name+suffix)).read_bytes())
    mode = "ar" if name.endswith("-ar") else "mtp"
    check(read(".server-exit.json") == {"exit": 0} and read(".argv.json") == plan["server_commands"][name],
          "unexpected server command or exit")
    check(read(".ready.json")["ready"], "server unavailable")
    lines = (root/(name+".server.log")).read_text().splitlines()
    wide, pairs = dispatch(lines, mode == "mtp")
    check(wide > 0, "C8 not exercised")
    widths = []
    for line in lines:
        if "_BATCH_WITNESS " in line:
            check(line.startswith("LIE_QWEN_"+mode.upper()+"_BATCH_WITNESS "), "unexpected mode")
            widths.append(int(line.split("target_rows=")[1]))
    answers, prompts, outputs, grades, jobs = {}, {}, {}, {}, set()
    results = read(".result.json")
    for turn, (tasks, result) in enumerate(zip(inputs(), results, strict=True), 1):
        state = result["scheduler"]
        check(state["max_active"] == 8 and state["policy"] == "cold-exclusive"
              and state["completed"] == 8*turn
              and not any(state[k] for k in ("active", "queued", "failed", "cancelled",
                                            "output_blocked", "output_validation_errors")), "incomplete cohort")
        check(tasks.keys() == result["replies"].keys(), "missing reply")
        for task, body in tasks.items():
            reply = result["replies"][task]
            check(reply["status"] == 200, "HTTP error "+task)
            response = reply["output"]
            rid = response["id"]
            check(re.fullmatch(r"chatcmpl-[0-9-]+", rid), "invalid request id")
            req, meta, prompt, output = (json.loads((root/(rid+suffix)).read_bytes()) for suffix in
                (".request.json", ".0.witness.json", ".0.prompt.json", ".0.output.json"))
            check(req == body and meta["request_id"] == rid and meta["job_id"] not in jobs
                  and meta["retired"] and meta["physical_ids_complete"], "request mismatch "+task)
            jobs.add(meta["job_id"])
            usage, metric = response["usage"], response["lie_timings"]
            check(0 < len(prompt) == meta["prompt_tokens"] == meta["prefill_tokens"] == usage["prompt_tokens"]
                  and 0 < len(output) == meta["output_tokens"] == usage["completion_tokens"] <= 128
                  and all(type(i) is int and i >= 0 for i in prompt+output)
                  and meta["cached_tokens"] == meta["live_cached_tokens"] == meta["reasoning_tokens"] == 0
                  and metric["cached_tokens"] == metric["ssd_cached_tokens"] == 0
                  and metric["decode_mode"] == mode, "token or cache mismatch "+task)
            choice, = response["choices"]
            prompts[task] = prompt
            outputs[task] = [output, meta["terminal_token"], meta["finish"]]
            answers[task] = choice["message"]["content"]
            grades[task] = (score(answers[task], oracle()[task])
                            if meta["finish"] == 1 and choice["finish_reason"] == "stop" else "truncated")
    executor = results[-1]["scheduler"]["executor"]
    check(executor["decode_started"] == executor["decode_returned"] > 0
          and executor["prefill_started"] == executor["prefill_returned"] == 16, "executor imbalance")
    drafted, accepted = executor["mtp_drafted_tokens"], executor["mtp_accepted_tokens"]
    check((drafted == accepted == 0 if mode == "ar" else drafted > 0 and 0 <= accepted <= drafted),
          "proposal counters")
    record = dict(passed=sum(v == "pass" for v in grades.values()), grades=grades,
                  drafted=drafted, accepted=accepted, wide=wide, pairs=pairs,
                  target_rows=Counter(widths), input_digest=digest(prompts), output_digest=digest(outputs),
                  text_digest=digest(answers), per_case={k: digest(v) for k, v in outputs.items()},
                  output_tokens=sum(len(ids[0]) for ids in outputs.values()))
    return record, widths


def evaluate_tasks(root, plan, name):
    record, widths = answers_and_widths(root, plan, name)
    if name == "quality-packed":
        with (root/"hcq_kernel_trace.csv").open(newline="") as stream:
            record["trace"] = hc_trace(csv.DictReader(stream), widths)
    return record


def unprofiled(root, signature):
    """Audit the replacement HTTP responses only. This cannot satisfy a trace gate."""
    plan = json.loads((root/"plan.json").read_bytes())
    check(__debug__ and hashlib.sha256((root/"plan.json").read_bytes()).hexdigest() == signature
          and json.loads((root/"tokens.json").read_bytes()) == inputs(), "workload mismatch")
    check(json.loads((root/"preflight-server.stdout").read_bytes()) == plan["assets"]["server"]["identity"],
          "server mismatch")
    for step, name in zip(plan["work"], ("preflight-server", "quality-packed"), strict=True):
        state = json.loads((root/(name+"-exit.json")).read_bytes())
        cmd = json.loads((root/(name+"-command.json")).read_bytes())
        check(name == step["name"] and state["actual_exit_code"] == 0 and state["error"] is None
              and cmd["argv"] == step["argv"] and cmd["env"] == dict(
                  PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib", **step["env"]),
              "unexpected command or exit")
    check(cmd["argv"][0] == "/usr/bin/python3" and cmd["env"]["LIE_DIAG_QWEN_BATCH_HC_UP"] == "1"
          and not list(root.glob("*kernel_trace.csv")), "unexpected trace or selector")
    row, widths = answers_and_widths(root, plan, "quality-packed")
    check(16 in widths and row["pairs"] > 0, "missing GDN pair")
    return dict(plan_sha256=signature, profiled=False, candidate=row)


def review(root, signature):
    def read(path):
        return json.loads((root/path).read_bytes())
    check(__debug__ and hashlib.sha256((root/"plan.json").read_bytes()).hexdigest() == signature,
          "unexpected plan")
    plan = read("plan.json")
    check(read("tokens.json") == inputs(), "workload mismatch")
    check(read("preflight-server.stdout") == plan["assets"]["server"]["identity"], "wrong server")
    for step, name in zip(plan["work"], ("preflight-server","quality-ar","quality-ordinary","quality-packed"),
                          strict=True):
        status, cmd = read(name+"-exit.json"), read(name+"-command.json")
        check(name == step["name"] and status["actual_exit_code"] == 0 and status["error"] is None
              and cmd["argv"] == step["argv"] and cmd["env"] == dict(
                  PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib", **step["env"]),
              "command or phase failed "+name)
    rows = {k:evaluate_tasks(root, plan, "quality-"+k) for k in ("ar", "ordinary", "packed")}
    comparisons = {key: compare_answers(rows[left], rows[right]) for key,left,right in
                   (("ar_to_ordinary","ar","ordinary"), ("ordinary_to_packed","ordinary","packed"),
                    ("ar_to_packed","ar","packed"))}
    return dict(plan_sha256=signature, rows=rows, comparisons=comparisons,
                matched_hc=rows["ordinary"]["output_digest"] == rows["packed"]["output_digest"]
                and rows["ordinary"]["text_digest"] == rows["packed"]["text_digest"]
                and rows["ordinary"]["grades"] == rows["packed"]["grades"])


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
