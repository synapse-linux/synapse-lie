# SPDX-License-Identifier: MIT
"""Replay native draft recognition against the hash-verified Mini request corpus."""
import argparse
import json
from pathlib import Path
import subprocess

from audit_mini_close_replays import CATALOG, EVIDENCE, REPORTS, read, require, sha


def run(binary):
    previous = REPORTS / "mini-adjacent-objects-2026-11-21.json"
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d", "Qwen catalog")
    reports = []
    hits = []
    for scope in read(previous)["scopes"]:
        stage = EVIDENCE / scope["scope"] / scope["scope"]
        strong = stage / "strong-closure.json"
        require(sha(strong) == scope["strong_sha256"], "original closure")
        hashes = read(strong)["artifact_hashes"]

        def checked(path):
            require(sha(path) == hashes[str(path.relative_to(stage))], path.name)
            return read(path)

        plan = checked(stage / "plan.json")
        ids = set()
        for op in plan["evaluation"]["jobs"]:
            lo, hi = [checked(stage / "q2" / f"{op['task']}-{side}.json")["completions"]["last"]["job_id"]
                      for side in ("before", "after")]
            require(ids.isdisjoint(range(lo + 1, hi + 1)), "task intervals overlap")
            ids.update(range(lo + 1, hi + 1))
        paths, records = [], []
        for witness in sorted((stage / "q2/request-witness").glob("*.0.witness.json")):
            w = checked(witness)
            if w["job_id"] not in ids:
                continue
            file = witness.with_name(witness.name.replace("witness.json", "output.json"))
            require(w["physical_ids_complete"] and w["retired"] and
                    len(checked(file)) == w["output_tokens"], "complete physical tokens")
            paths.append(file)
            records.append(w)
        require({w["job_id"] for w in records} == ids and len(records) == len(ids) == scope["requests"],
                "original request coverage")
        size = plan["model_assets"]["qwen"]["stat"]["bytes"]
        output = subprocess.check_output([binary, CATALOG, str(size), *paths], text=True)
        scalar = [0] * 8
        restricted = [0] * 8
        for w, line in zip(records, output.splitlines(), strict=True):
            values = list(map(int, line.split()))
            require(len(values) == 16, "eight initial burst sizes")
            at, counts = values[::2], values[1::2]
            if any(at):
                hits.append(dict(scope=scope["scope"], job=w["job_id"], physical_end_by_alignment=at,
                                 scalar_steps_by_alignment=counts))
            for phase, steps in enumerate(counts):
                scalar[phase] += steps
                restricted[phase] += steps > 0
        reports.append(dict(scope=scope["scope"], strong_sha256=scope["strong_sha256"], requests=len(records),
                            original_reasoning_tokens=sum(w["reasoning_tokens"] for w in records),
                            requests_with_single_steps_by_alignment=restricted,
                            single_steps_by_alignment=scalar))
    return dict(binary_sha256=sha(binary), tokenizer_catalog_sha256=sha(CATALOG),
                previous_cohort_sha256=sha(previous), scopes=reports, triggers=hits, production_gpu_requests=0,
                measurement="CPU replay of original physical outputs. First dispatch width 1 through 8, "
                            "then width 8 except while the native recognizer requests one token. "
                            "Variable accepted GPU burst lengths, sampled output and task reward are unmeasured.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    print(json.dumps(run(parser.parse_args().binary.resolve()), indent=2))
