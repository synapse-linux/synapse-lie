# SPDX-License-Identifier: MIT
"""Prepare the last possible 512-token answer on the original Cython exhaustion."""
import argparse
import json
import os
from pathlib import Path

from audit_mini_early_reasoning_budget import EVIDENCE, SUFFIX, read, require, sha


def prepare(directory):
    scope = EVIDENCE / "halo-q2-mini-cython-object-20261121-r1332"
    stage = scope / scope.name
    proof = read(scope / "collection-verification.json")
    closure = stage / "strong-closure.json"
    require(proof["inventory_verified"] and proof["external_passed"] and
            sha(closure) == proof["strong_sha256"] == "adbc075c4f77b8fae4ab2b40931fd0749d4a7c486ef8a309331421bf82972ba0",
            "original Cython collection")
    inventory = read(closure)["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = checked(stage / "plan.json")
    require(plan["evaluation"]["selected_tasks"] == ["build-cython-ext"], "original task")
    trace, = (stage / "q2/request-witness").glob("*-11.0.witness.json")
    witness = checked(trace)
    prompt_file = trace.with_name(trace.name.replace("witness.json", "prompt.json"))
    output_file = trace.with_name(trace.name.replace("witness.json", "output.json"))
    prompt, output = checked(prompt_file), checked(output_file)
    require(witness["retired"] and witness["physical_ids_complete"] and witness["finish"] == 2 and
            len(prompt) == witness["prompt_tokens"] and len(output) == witness["output_tokens"] ==
            witness["reasoning_tokens"] == witness["output_token_limit"] and SUFFIX[1] not in output,
            "physical length endpoint in reasoning")
    argv = plan["server_arguments"]
    def value(name):
        return argv[argv.index(name) + 1]

    context = int(value("--context"))
    reserve = 512
    boundary = len(output) - reserve - len(SUFFIX)
    dry = plan["expected_dry_defaults"]
    history = int(value("--dry-penalty-last-n"))
    require(0 < history < boundary and len(prompt) + len(output) == context and
            history == dry["penalty_last_n"] and "--require-reasoning-object" in argv and
            "--mtp" in argv and (value("--temperature"), value("--top-k"), value("--top-p")) == ("1", "20", "0.95"),
            "original context and sampling settings")
    penalty_argv = []
    for i, arg in enumerate(argv):
        if arg.startswith("--dry-"):
            penalty_argv.extend((arg, argv[i+1]))
    prefill = prompt + output[:boundary-history]
    forced_history = output[boundary-history:boundary]
    require(prefill + forced_history == prompt + output[:boundary], "physical common prefix")
    directory.mkdir(parents=True, exist_ok=True)
    cases = []
    for seed in (42, 19):
        for name, suffix in (("continue", ()), ("close", SUFFIX)):
            prefix = forced_history + list(suffix)
            budget = context - len(prefill) - len(prefix)
            require(budget == (reserve if suffix else reserve + len(SUFFIX)), "remaining positions")
            case = dict(context=context, chunk=int(value("--prefill-chunk")), rope=value("--rope-scaling"),
                        seed=seed, prompt_ids=prefill, prefix_ids=prefix, continuation_only=True,
                        continuation_max_tokens=budget, require_reasoning_answer=True,
                        require_reasoning_object=True, penalty_argv=penalty_argv)
            path = directory / f"cython-{seed}-{name}.case.json"
            blob = (json.dumps(case, separators=(",", ":")) + "\n").encode()
            if path.exists():
                require(path.read_bytes() == blob, "existing case differs")
            else:
                with path.open("xb") as f:
                    f.write(blob)
            cases.append(dict(file=path.name, sha256=sha(path), seed=seed, forced_close_ids=list(suffix),
                              prefilled=len(prefill), forced_prefix=len(prefix), remaining_tokens=budget))
    return dict(scope=scope.name, task="build-cython-ext", job=witness["job_id"],
                strong_sha256=proof["strong_sha256"], prompt_file_sha256=sha(prompt_file),
                output_file_sha256=sha(output_file), context=context, original_prompt_tokens=len(prompt),
                original_reasoning_tokens=len(output), original_cached_tokens=witness["cached_tokens"],
                original_core_decode_seconds=witness["decode_ns"] / 1e9, first_intervention_offset=boundary,
                original_output_tokens_after_boundary=len(output)-boundary, answer_reserve=reserve,
                replay_cold_prefill_includes_earlier_reasoning=True, original_rng_restored=False,
                historical_loop_policy="report", original_model_requests_executed=0, cases=cases)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(prepare(parser.parse_args().directory), indent=2))
