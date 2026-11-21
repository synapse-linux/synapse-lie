# SPDX-License-Identifier: MIT
"""Locate complete drafts and the observed script repair in the archived Cython loop."""
import ast
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from audit_mini_close_replays import CATALOG, DECODER, EVIDENCE, REPORTS, archived_tools, audited_stage, decode, read, require, sha
from mini_physical_boundary import physical_turn_evidence


def draft_boundary(ids, model_bytes, prefix):
    """First token count that contains the complete recorded draft, including its final brace."""
    low, high = 0, len(ids)
    while high - low > 1:
        middle = (low + high) // 2
        _, thought, _ = decode(ids[:middle], model_bytes)
        if thought.startswith(prefix):
            high = middle
        else:
            low = middle
    return high


def audit():
    length = read(REPORTS / "mini-cython-length-boundary-2026-11-21.json")
    early = read(REPORTS / "mini-cython-loop-action-r1335-2026-11-21.json")
    original = EVIDENCE / length["scope"] / length["scope"]
    require(sha(original / "strong-closure.json") == length["strong_sha256"], "original closure")
    inventory = read(original / "strong-closure.json")["artifact_hashes"]

    def verified(path):
        require(sha(path) == inventory[str(path.relative_to(original))], path.name)
        return read(path)

    def witness(job, suffix):
        path, = (original / "q2/request-witness").glob(f"*-{job}{suffix}")
        return path, verified(path)

    traj, = original.glob("q2/benchmark/jobs/*/*__*/agent/trajectory.json")
    steps = [step for step in verified(traj)["steps"] if step["source"] == "agent"]
    model_bytes = verified(original / "plan.json")["model_assets"]["qwen"]["stat"]["bytes"]
    parser = archived_tools()[2]
    prompt_file, prompt = witness(11, ".0.prompt.json")
    _, request = witness(11, ".request.json")
    _, ids = witness(11, ".0.output.json")
    terminal = steps[5]["observation"]["results"][-1]["content"]
    error = "re.PatternError: missing ), unterminated subpattern at position 8"
    require(request["messages"][-1] == {"role": "user", "content": terminal} and
            terminal.splitlines()[-2] == error and re.fullmatch(r"root@\w+:/app#", terminal.splitlines()[-1]), "terminal state")
    require(sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f"
            and sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d", "decoder")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "physical"
        subprocess.run([DECODER, CATALOG, str(model_bytes), prompt_file, out], check=True, capture_output=True)
        require(out.with_suffix(".raw").read_bytes().endswith(
            b"<|im_start|>user\n" + terminal.rstrip("\n").encode() + b"<|im_end|>\n<|im_start|>assistant\n<think>\n"),
            "complete final user turn in physical prompt")

    # Inspect only the two contiguous JSON objects at the start of reasoning. No generated code runs.
    segment = ids[:4096]
    visible, thought, _ = decode(segment, model_bytes)
    require(not visible, "draft channel")
    text = thought.decode()
    at = text.index("{")
    drafts = []
    for _ in range(2):
        obj, end = json.JSONDecoder().raw_decode(text, at)
        parsed = parser.parse_response(text[at:end])
        require(not parsed.error and len(parsed.commands) == 1, "stock schema on isolated draft")
        command = parsed.commands[0].keystrokes
        lines = command.splitlines()
        require(lines[0] == "cat > /app/fix_numpy.py << 'PYEOF'" and
                lines[-2:] == ["PYEOF", "python3 /app/fix_numpy.py"], "draft script boundaries")
        nodes = ast.walk(ast.parse("\n".join(lines[1:-2])))
        regexes = [op for op in nodes if isinstance(op, ast.Call) and isinstance(op.func, ast.Attribute)
                   and op.func.attr == "sub" and isinstance(op.func.value, ast.Name) and op.func.value.id == "re"]
        for call in regexes:
            require(isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str), "literal regex")
            re.compile(call.args[0].value)
        drafts.append(dict(ends_at_output_token=draft_boundary(segment, model_bytes, text[:end].encode()),
                           compilable_literal_regexes=len(regexes), commands=len(obj["commands"])))
        at = end + len(text[end:]) - len(text[end:].lstrip())

    stage, proof = audited_stage(EVIDENCE / "mini-cython-loop-action-20261121-r1335", early["plan_sha256"])
    require(proof == early["closure"], "replay identity")
    cases = read(stage / "plan.json")["cases"]
    records = read(stage / "independent-review.json")["cases"]
    observed = []
    for case, record in zip(cases, records, strict=True):
        if case["action"] != "close":
            continue
        inputs = read(stage / case["file"])
        require(inputs["prompt_ids"][:len(prompt)] == prompt, "same physical Cython prompt")
        data = stage / "capture" / record["name"] / "continuation-output.i32"
        require(sha(data) == record["output_sha256"], "closed continuation")
        tokens = [t for t, in struct.iter_unpack("<i", data.read_bytes())]
        answer, _, _ = decode(inputs["prefix_ids"] + tokens, model_bytes)
        parsed = parser.parse_response(answer.decode())
        require(not parsed.error and not parsed.is_task_complete, "accepted open task")
        calls = [c.keystrokes for c in parsed.commands]
        if calls == ["C-c", "pwd\n"]:
            actions = ["interrupt", "print_working_directory"]
        else:
            require(calls[:3] == ["C-c", "C-c", "\n"] and len(calls) == 4 and
                    calls[3].startswith("cd /app/pyknotid && grep -rn ") and calls[3].endswith(" | head -60\n"),
                    "reviewed alias-search sequence")
            actions = ["interrupt", "interrupt", "newline", "search_numpy_aliases"]
        observed.append(dict(seed=case["seed"], actions=actions, generated=len(tokens), output_sha256=sha(data)))

    _, retry = witness(12, ".request.json")
    _, retry_ids = witness(12, ".0.output.json")
    require(retry["messages"][:-2] == request["messages"] and retry["messages"][-2]["content"] == ""
            and "maximum output length" in retry["messages"][-1]["content"], "stock retry")
    answer, thought, _ = decode(retry_ids, model_bytes)
    turn = physical_turn_evidence(steps[6], answer, thought, parser)
    repaired = steps[6]["observation"]["results"][-1]["content"]
    paths = set(re.findall(r"^Modified: (/app/pyknotid/[^\n]+)$", repaired, re.M))
    require("python3 /app/fix_numpy.py\nModified: " in repaired and len(paths) == 11, "native repair output")
    return dict(task="build-cython-ext", original_scope=length["scope"], original_job=11, strong_sha256=length["strong_sha256"],
                original_prompt_sha256=sha(prompt_file), complete_terminal_feedback_in_physical_prompt=True,
                original_decode_seconds=length["original_core_decode_seconds"], initial_reasoning_drafts=drafts,
                first_cycle_alert_at=early["original_alert"]["detected"], sampled_post_alert_replies=observed,
                original_retry_job=12, retry_output_tokens=len(retry_ids), retry_physical_commands=turn["native_commands"],
                retry_modified_paths=len(paths), candidate_terminal_commands_executed=0, new_scored_tasks=0)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
