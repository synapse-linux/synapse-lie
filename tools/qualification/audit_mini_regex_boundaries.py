# SPDX-License-Identifier: MIT
"""Check saved regex-log solutions against the original task's ASCII input rules."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "docs/development/validation"
EVIDENCE = ROOT / "evidence"
CONTROL = "halo-q2-mini-regex-bracket-20261120-r1270"
BUDGET = "halo-q2-mini-regex-budget8192-20261120-r1280"
PROMPT_PIN = "f60949f380e40f16f577113ed7470e530012fd13d1295ece7f87be2e6c642169"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_json(path, pin):
    data = path.read_bytes()
    if sha(data) != pin:
        raise ValueError(f"Hash mismatch for {path}")
    return json.loads(data)


def verify_task_prompt(trace):
    message = next(s["message"] for s in trace["steps"] if s["source"] == "user")
    instructions, marker, _ = message.partition("Current terminal state:")
    if not marker or sha(instructions.encode()) != PROMPT_PIN:
        raise ValueError("First user instructions differ")


def trajectory(name, receipt):
    stage = EVIDENCE / name / name
    inventory = checked_json(stage / "strong-closure.json", receipt["proof"]["strong_sha256"])["artifact_hashes"]
    trial, = stage.glob("q2/benchmark/jobs/*-regex-log/*__*/result.json")
    path = trial.parent / "agent/trajectory.json"
    checked_json(trial, receipt["receipt_sha256"])
    pin = inventory[str(path.relative_to(stage))]
    trace = checked_json(path, pin)
    verify_task_prompt(trace)
    return trace, pin


def saved_patterns():
    report = json.loads((REPORTS / "mini-regex-budget-r1280-2026-11-20.json").read_bytes())
    control = json.loads((REPORTS / "mini-regex-bracket-r1270-2026-11-20.json").read_bytes())
    previous, prior_pin = trajectory(CONTROL, report["matched_control"])
    current, new_pin = trajectory(BUDGET, report["candidate"])
    steps = [step for step in previous["steps"] if step["source"] == "agent"]
    screen = steps[1]["observation"]["results"][0]["content"]
    printed = screen.split("# cat /app/regex.txt\n", 1)[1].split("\nroot@", 1)[0]
    yield "medium", printed.replace("\n", ""), control["calendar_controls"]["pattern_sha256"], prior_pin

    writes = []
    for step in current["steps"]:
        for call in step.get("tool_calls") or []:
            lines = call["arguments"].get("keystrokes", "").splitlines()
            if lines[:1] == ["cat << 'EOF' > /app/regex.txt"]:
                if len(lines) != 3 or lines[2] != "EOF":
                    raise ValueError("Unexpected literal write")
                writes.append(lines[1])
    for label, pattern, record in zip(("medium_8192_first", "medium_8192_final"),
                                      writes, report["calendar_checks_of_literal_writes"], strict=True):
        yield label, pattern, record["pattern_sha256"], new_pin

    prior = json.loads((REPORTS / "mini-regex-command-and-calendar-2026-11-19.json").read_bytes())
    gufo = prior["profile_results"]["gufo"]
    pin = gufo["public_transcript_sha256"]
    saved = checked_json(EVIDENCE / "mini-regex-reasoning-history-20261119-r1261/gufo-transcript.json", pin)
    verify_task_prompt(saved)
    cmd, = [c["arguments"]["keystrokes"] for s in saved["steps"] for c in s.get("tool_calls") or []
            if c["arguments"].get("keystrokes", "").startswith("cat > /app/regex.txt <<'EOF'\n")]
    _, pattern, end = cmd.splitlines()
    if end != "EOF":
        raise ValueError("Unexpected Gufo here-document")
    yield "gufo_published", pattern, gufo["pattern_sha256"], pin


def probes():
    valid_ip = "192.0.2.255"
    first, last = "2023-02-29", "2100-11-30"
    for index in range(4):
        for value in range(301):
            for spelling in (str(value), "0" + str(value)):
                octets = ["11", "22", "33", "44"]
                octets[index] = spelling
                line = f"{first} field {index + 1} host={'.'.join(octets)}"
                yield "ipv4_octets", line, [first] if value <= 255 and spelling == str(value) else []

    for left in ("", "A", "7", "_", "["):
        for right in ("", "z", "8", "_", "]"):
            bounded = not (left.isalnum() or right.isalnum())
            yield "address_boundary", f"{first} at {left}{valid_ip}{right}", [first] if bounded else []
            yield "date_boundary", f"{valid_ip} at {left}{first}{right}", [first] if bounded else []

    for trailing in (last, "2100-11-31", "2100-11-30x", "x2100-11-30", "2100-13-01"):
        for line in (f"{valid_ip} {first} {trailing}", f"{first} {valid_ip} {trailing}",
                     f"{first} {trailing} {valid_ip}"):
            yield "last_valid_date", line, [last if trailing == last else first]

    entries = [(valid_ip, []), (first, []), (f"trace {first} {valid_ip}", [first]),
               (f"{valid_ip} {first} {last}", [last]), ("", [])]
    for a, a_dates in entries:
        for b, b_dates in entries:
            yield "line_isolation", a + "\n" + b, a_dates + b_dates


def main():
    rows = list(probes())
    if len({(family, line) for family, line, _ in rows}) != len(rows):
        raise ValueError("Duplicate control in a probe family")
    results = {}
    for label, pattern, pin, source_pin in saved_patterns():
        if sha(pattern.encode()) != pin:
            raise ValueError(f"Recovered pattern differs for {label}")
        regex = re.compile(pattern, re.MULTILINE)
        groups = {}
        for family, line, wanted in rows:
            group = groups.setdefault(family, {"tested": 0, "failed": 0})
            group["tested"] += 1
            actual = regex.findall(line)
            if wanted != actual:
                group["failed"] += 1
                group.setdefault("first_difference", dict(input=line, expected=wanted, actual=actual))
        results[label] = dict(pattern_sha256=pin, trajectory_sha256=source_pin, groups=groups)
    print(json.dumps(dict(task="regex-log", original_task_runs_added=0,
                          first_user_instructions_sha256=PROMPT_PIN,
                          first_user_instructions_scope="Exact UTF-8 bytes before the initial terminal screen in both LIE trials and the published Gufo trial.",
                          method="ASCII inputs constructed with known expected output. Each saved expression runs with Python re.findall and re.MULTILINE. February 29 is valid every year under this task.",
                          inputs_per_pattern=len(rows), results=results), indent=2))


if __name__ == "__main__":
    main()
