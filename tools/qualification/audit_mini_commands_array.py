# SPDX-License-Identifier: MIT
"""Replay DRY up to the commands value in two original, adjacent Cython replies."""
import json
import re

from audit_mini_close_replays import decode
from audit_mini_decision_histories import compare_draws, sampler
from audit_mini_early_reasoning_budget import EVIDENCE, archived_tools, read, require, sha
from mini_physical_boundary import physical_turn_evidence


SCOPE = "halo-q2-mini-cython-dry256-20261121-r1334"
STRONG = "1fb2087a5926c8e4e4e3a0fc8b0847747e558a6c485245c57c96ca2ae0a673ad"
POLICIES = ((11, 5.359375, 64), (11, 5.359375, 256))


def audit():
    stage = EVIDENCE / SCOPE / SCOPE
    closure = stage / "strong-closure.json"
    require(sha(closure) == STRONG, "original strong receipt")
    inventory = read(closure)["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = checked(stage / "plan.json")
    require(plan["expected_dry_defaults"] == dict(multiplier=5.359375, base=1.75,
            allowed_length=11, penalty_last_n=256, sequence_breakers=[":", "*", '"']), "measured policy")
    model_bytes = plan["model_assets"]["qwen"]["stat"]["bytes"]
    q2 = stage / "q2"
    trajectory, = (q2 / "benchmark/jobs").glob("*/build-cython-ext__*/agent/trajectory.json")
    steps = [s for s in checked(trajectory)["steps"] if s["source"] == "agent"]
    first = checked(q2 / "build-cython-ext-before.json")["completions"]["last"]["job_id"]
    last = checked(q2 / "build-cython-ext-after.json")["completions"]["last"]["job_id"]
    require(last - first == len(steps) == 32, "one completed call per recorded turn")
    _, _, parser = archived_tools()
    api = sampler()
    controls = list(range(1000, 1012))
    # The only prior copy of the eleven-token prefix falls outside window 64.
    history = controls + list(range(2000, 2075)) + controls[:-1]
    control, = compare_draws(api, history, controls[-1:], policies=POLICIES)
    require(control[:4] == (True, False, True, 0.0) and control[4] < 0, "window-sensitive control")
    results = []
    for turn, opener in ((18, b"{"), (19, b"[")):
        job = first + turn
        witness, = (q2 / "request-witness").glob(f"*-{job}.0.witness.json")
        record = checked(witness)
        prompt, ids = [checked(witness.with_name(witness.name.replace("witness.json", suffix)))
                       for suffix in ("prompt.json", "output.json")]
        require(record["retired"] and record["physical_ids_complete"] and record["job_id"] == job and
                len(prompt) == record["prompt_tokens"] and len(ids) == record["output_tokens"], "physical IDs")
        answer, thought, _ = decode(ids, model_bytes)
        projection = physical_turn_evidence(steps[turn-1], answer, thought, parser)
        require(projection["native_parser_rejection"] == (opener == b"{"), "native outcome")
        extracted, _ = parser._extract_json_content(answer.decode())
        commands = json.loads(extracted)["commands"]
        expected_type = dict if opener == b"{" else list
        require(isinstance(commands, expected_type), "parsed field type")
        span, = re.finditer(rb'"commands"\s*:\s*([\[{])', answer)
        require(span[1] == opener, "commands value opener")
        pos = span.start(1)
        lower, upper = 0, len(ids)
        while upper - lower > 1:
            mid = (lower + upper) // 2
            if decode(ids[:mid], model_bytes)[2]["answer_bytes"] <= pos:
                lower = mid
            else:
                upper = mid
        before, after = [decode(ids[:i], model_bytes)[0] for i in (lower, upper)]
        require(answer.startswith(after) and after.startswith(before) and len(before) <= pos < len(after),
                "physical token contains field opener")
        rows = list(compare_draws(api, prompt, ids[:upper], policies=POLICIES))
        different = [i for i, row in enumerate(rows) if row[0]]
        results.append(dict(turn=turn, job_id=job, native_rejection=projection["native_parser_rejection"],
                            native_commands=projection["native_commands"], commands_type=type(commands).__name__,
                            opener_byte_offset=pos, output_token_index=lower, inspected_draws=len(rows),
                            rows_with_penalty_64=sum(r[1] for r in rows),
                            rows_with_penalty_256=sum(r[2] for r in rows), differing_rows=len(different),
                            first_differing_index=different[0] if different else None,
                            differing_sampled_penalties=sum(r[3] != r[4] for r in rows),
                            opener_any_penalty_64=rows[-1][1], opener_any_penalty_256=rows[-1][2]))
    return dict(scope=SCOPE, strong_sha256=STRONG, trajectory_sha256=sha(trajectory),
                windows=[64, 256], window_sensitive_control_passed=True, turns=results)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
