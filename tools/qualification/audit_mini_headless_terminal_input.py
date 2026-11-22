# SPDX-License-Identifier: MIT
"""Join headless-terminal shell events to the model requests made between prompts."""
from datetime import datetime
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from audit_mini_close_replays import CATALOG, DECODER, audited_stage, decode
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha


TASK = "headless-terminal"
SEARCH = "grep -rl 'HeadlessTerminal' / 2>/dev/null | head; find / -name 'test*terminal*' 2>/dev/null | head"
PROMPT = re.compile(r"\x1b\[\?2004hroot@[0-9a-f]+:/app# ")


def commands(step):
    return [c["arguments"]["keystrokes"] for c in step.get("tool_calls") or []
            if c["function_name"] == "bash_command"]


def native_trial(scope, strong_sha):
    root = EVIDENCE / scope / scope
    strong = root / "strong-closure.json"
    require(sha(strong) == strong_sha, "original strong receipt")
    index = read(strong)["artifact_hashes"]

    def checked(path):
        require(sha(path) == index[str(path.relative_to(root))], path.name)
        return path

    q = root / "q2"
    traj, = (q / "benchmark/jobs").glob(f"*-{TASK}/*__*/agent/trajectory.json")
    cast = checked(traj.with_name("recording.cast"))
    with cast.open() as stream:
        header = json.loads(next(stream))
        events = [json.loads(line) for line in stream]
    require(header["version"] == 2 and all(a[0] <= b[0] for a,b in zip(events, events[1:])), "cast clock")
    steps = [s for s in read(checked(traj))["steps"] if s["source"] == "agent"]
    ends = [datetime.fromisoformat(s["timestamp"]).timestamp() - header["timestamp"] for s in steps]
    require(ends == sorted(ends), "native clock")
    result = read(checked(traj.parent.parent / "result.json"))
    keys = [commands(s) for s in steps]
    info = dict(scope=scope, strong_sha256=strong_sha, trajectory_sha256=sha(traj),
                recording_sha256=sha(cast), agent_turns=len(steps), reward=result["verifier_result"]["rewards"]["reward"],
                search_turns=[i for i, batch in enumerate(keys, 1) if SEARCH + "\n" in batch])
    return info, q, checked, steps, ends, keys, events


def prompt_evidence(q, checked, steps, baseline):
    size = read(checked(q.parent / "plan.json"))["model_assets"]["qwen"]["stat"]["bytes"]
    evidence = []
    for turn in (10, 11):
        path, = (q / "request-witness").glob(f"*-{baseline + turn}.0.prompt.json")
        checked(path)
        req = checked(path.with_name(path.name.replace(".0.prompt.json", ".request.json")))
        body = read(req)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "physical"
            meta = json.loads(subprocess.check_output([DECODER, CATALOG, str(size), path, out], timeout=30))
            raw = out.with_suffix(".raw").read_bytes()
        require(meta["physical_output_tokens"] == steps[turn-1]["metrics"]["prompt_tokens"], "physical prompt count")
        initial = next(m["content"] for m in body["messages"] if m["role"] == "user")
        last = body["messages"][-1]
        seen = raw.rsplit(b"<|im_start|>user\n", 1)[1].split(b"<|im_end|>", 1)[0]
        require(last["role"] == "user" and seen == last["content"].strip().encode(), "complete last user message")
        for rule in ("You must end every command with a newline", "C-c for Ctrl+C"):
            require(rule in initial and rule.encode() in raw, "terminal instructions preserved")
        obs, = steps[turn-2]["observation"]["results"]
        require(obs["content"].strip().encode() in seen, "native feedback preserved")
        expect = "should end with newline" if turn == 10 else "No valid JSON found"
        require(expect.encode() in seen, "warning or rejection reached the next request")
        evidence.append(dict(turn=turn, prompt_tokens=meta["physical_output_tokens"], prompt_ids_sha256=sha(path),
                             request_sha256=sha(req), original_key_instructions_present=True,
                             complete_last_user_message_matches=True))
    return evidence


def search_interval(scope, pin):
    info, q, checked, steps, ends, keys, events = native_trial(scope, pin)
    require(info["search_turns"] == [5], "original search action")
    start, = [t for t, k, s in events if k == "o" and s.startswith(SEARCH + "\r\n")]
    returned, output = next((t, s) for t, k, s in events if t > start and k == "o" and PROMPT.search(s))
    require(ends[3] < start <= ends[4] and "headless_terminal.py" in output, "shell echoes queued write")
    enclosed = [i for i in range(1, len(steps)) if start <= ends[i-1] and ends[i] <= returned]
    require(enclosed == list(range(5, 82)), "fully enclosed native intervals")
    proc_events = [t for t, k, s in events if start < t < returned and k == "o" and s.startswith("/proc/")]
    require(len(proc_events) == 2, "two proc pathname outputs")
    last_echo, = [t for t, k, s in events if k == "o" and "print('ALL TESTS PASSE" in s and start < t < returned]
    next_output = next(t for t, k, _ in events if k == "o" and t > last_echo)
    require(next_output == proc_events[0], "no intervening recording output")
    baseline = read(checked(q / f"{TASK}-before.json"))["completions"]["last"]["job_id"]
    witnesses = []
    rejects = 0
    for i in enclosed:
        f, = (q / "request-witness").glob(f"*-{baseline + i + 1}.0.witness.json")
        w = read(checked(f))
        metrics = steps[i]["metrics"]
        require(w["retired"] and (w["prompt_tokens"], w["output_tokens"]) ==
                (metrics["prompt_tokens"], metrics["completion_tokens"]), "physical/native join")
        witnesses.append(w)
        rejects += any("Previous response had parsing errors:" in r.get("content", "")
                       for r in (steps[i].get("observation") or {}).get("results", []))

    def typed(turn):
        return "".join(s for t, k, s in events if k == "i" and ends[turn-2] < t <= ends[turn-1])

    require(typed(9) == "\x03" + "".join(keys[8][1:]) and keys[8][0] == "C-c", "native interrupt")
    require(not typed(10) and typed(11) == "".join(keys[10]) and keys[10][0] == "C-c\n", "literal spelling")
    inputs = "".join(s for t, k, s in events if k == "i" and start < t < returned)
    missing = sum(s.count("bash: C-c: command not found") for t, k, s in events
                  if k == "o" and returned < t <= ends[82])
    require(missing > 0, "shell interpreted literal text")
    info.update(input_delivery=prompt_evidence(q, checked, steps, baseline),
                search_echo_s=start, first_returned_prompt_s=returned, prompt_gap_s=returned-start,
                silence_after_truncated_test_echo_s=next_output-last_echo, proc_path_output_offsets_s=proc_events,
                fully_enclosed_turns=[enclosed[0]+1, enclosed[-1]+1], fully_enclosed_count=len(enclosed),
                enclosed_physical_tokens=sum(w["output_tokens"] for w in witnesses),
                enclosed_reasoning_tokens=sum(w["reasoning_tokens"] for w in witnesses),
                enclosed_prefill_s=sum(w["prefill_ns"] for w in witnesses)/1e9,
                enclosed_decode_s=sum(w["decode_ns"] for w in witnesses)/1e9,
                enclosed_native_parser_rejections=rejects, pty_interrupt_bytes=inputs.count("\x03"),
                literal_interrupt_with_lf_occurrences=inputs.count("C-c\n"), shell_command_not_found_on_return=missing)
    return info, keys


def recovered_actions(history, parser):
    result = []
    for number, report in [(1357, "mini-medium-eos-resume"), (1358, "mini-medium-delayed-eos")]:
        scope = EVIDENCE / f"{report}-20261122-r{number}"
        previous = read(REPORTS / f"{report}-r{number}-2026-11-22.json")
        stage, proof = audited_stage(scope, previous["plan_sha256"])
        require(proof == previous["closure"], "diagnostic closure")
        size = read(stage / "plan.json")["model_assets"]["qwen"]["stat"]["bytes"]
        for capture in sorted((stage / "capture").glob("headless*-resume")):
            case = read(stage / (capture.name + ".case.json"))
            meta = read(capture / "capture.json")
            before = read(stage / "native-inputs.json").get("before_resume_ids", [])
            output = capture / "continuation-output.i32"
            ids = [v for v, in struct.iter_unpack("<i", output.read_bytes())]
            prefix = case["prefix_ids"] + before + meta["committed_reasoning_close_ids"]
            answer = decode(prefix + ids, size)[0]
            parsed = parser.parse_response(answer.decode())
            keys = [c.keystrokes for c in parsed.commands]
            require(not parsed.error and not parsed.warning and keys == [history[8][0] + "\n", *history[8][1:]],
                    "check recovered command spellings against original turn nine")
            require(keys[0] == history[10][0], "compare to original literal PTY input")
            result.append(dict(seed=meta["seed"], action_count=len(keys), first_key_matches_native_literal=True,
                               following_keys_match_turn_nine=True, output_sha256=sha(output),
                               executed_recovered_commands=0))
    require(len(result) == 2, "two recovered headless replays")
    return result


def gufo_comparison():
    scope = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    row, = [r for r in scope["rows"] if r["task"] == TASK]
    archive = EVIDENCE / "mini-regex-reasoning-history-20261119-r1261/published-first-inputs"
    src, = [r for r in read(archive / "sources.json") if r["task"] == TASK]
    path = archive / f"{TASK}.json"
    require(sha(path) == src["sha256"] == "fee1727a386aebc14314c514d1ade8067f515cfe260aa5da44b416bb2f61a0ce",
            "published reference trajectory")
    steps = [s for s in read(path)["steps"] if s["source"] == "agent"]
    keys = [k for s in steps for k in commands(s)]
    return dict(source=src["source"], transcript_sha256=sha(path), passed=row["gufo_pass"], wall_s=row["gufo_s"],
                agent_turns=len(steps), exact_root_search_commands=keys.count(SEARCH+"\n"),
                literal_interrupt_with_lf_commands=keys.count("C-c\n"))


if __name__ == "__main__":
    require(sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f"
            and sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d",
            "token decoder identity")
    base = read(REPORTS / "mini-dry-length8-full-original-result-r1094-2026-11-15.json")
    old, keys = search_interval(base["run_label"], base["strong_sha256"])
    passed = read(REPORTS / "mini-headless-object-r1353-2026-11-21.json")["native"]
    new = native_trial(passed["label"], passed["strong_sha256"])[0]
    require(old["reward"] == 0 and new["reward"] == 1 and not new["search_turns"], "separate scored trials")
    print(json.dumps(dict(original_failure=old, original_pass=new, gufo_q4_mtp7=gufo_comparison(),
                          recovered=recovered_actions(keys, archived_tools()[2]),
                          new_model_requests=0, new_task_rewards=0), indent=2))
