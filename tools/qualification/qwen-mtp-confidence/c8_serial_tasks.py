# SPDX-License-Identifier: MIT
"""Cold original Q2 task check. No timing claims from the instrumented executable."""
from copy import deepcopy
from inspect import getsource
from pathlib import Path

from report import check

MODES = ("ar", "mtp", "prompt", "combined")
GROUPS = ("direct", "corrected")


def commands(prior, label):
    steps = [deepcopy(prior["work"][1])]
    check(steps[0]["name"] == "preflight-probe", "probe identity")
    for group in GROUPS:
        for mode, template in zip(MODES, (2, 3, 4, 4), strict=True):
            trial = deepcopy(prior["work"][template])
            name = trial["name"] = f"q2-{mode}-{group}-probe"
            argv = trial["argv"]
            check(("--mtp" in argv) == (mode != "ar"), "mode")
            argv.remove("--ignore-eos")
            argv[argv.index("--thinking")+1] = "off"
            for flag, fname in (("--tokens-file", group+".json"), ("--output", name+".jsonl")):
                path = Path(argv[argv.index(flag)+1])
                check(path.parent.name == prior["label"], "prior output location")
                argv[argv.index(flag)+1] = str(path.parents[1]/label/fname)
            for flag in ("GDN_PAIR", "BATCH_HC_UP"):
                trial["env"]["LIE_DIAG_QWEN_"+flag] = str(int(mode == "combined"))
            trial["env"]["LIE_DIAG_QWEN_BATCH_WITNESS"] = "1"
            steps.append(trial)
    return steps


def reconcile(lines, jobs):
    """Account for variable-length answers and EOS-only final executor calls."""
    cursors, counts, credit, releases = {}, {}, {}, []
    waiting = False
    empty = set()
    for line in lines:
        if not line.startswith("G01_HTTP trace "):
            continue
        _, kind, _, n, *fields = map(int, line.split()[2:])
        if kind == 0:
            job = fields[0]
            cursors[job], counts[job], credit[job] = 8192, 0, 0
        elif kind == 13:
            check(not waiting, "release without resumption")
            releases.append(fields[0])
            waiting = True
        elif kind in (3, 4):
            if kind == 3 and waiting:
                check(set(fields[::4]) == set(releases), "missing initial decoder")
                waiting = False
            for i in range(n):
                job, pos, size, _ = fields[4*i:4*i+4]
                if kind == 3:
                    check(job not in empty and not credit[job] and size > 0 and pos == cursors[job],
                          "invalid initial position")
                    counts[job] += 1
                    credit[job] = size
                else:
                    check(credit[job] and 0 <= size <= credit[job] and pos == cursors[job]+size,
                          "invalid advance")
                    if not size:
                        empty.add(job)
                    cursors[job], credit[job] = pos, 0
    check(len(cursors) == len(jobs) == 8 and not waiting and not any(credit.values()), "incomplete decode")
    for key, job in zip(cursors, jobs, strict=True):
        check(counts[key] == job["decode_calls"] and cursors[key] == 8192+job["output_tokens"]
              and (key not in empty or job["finish"] == "stop"), "terminal accounting")
    return [int(key in empty) for key in cursors]


def review_tasks(root, pin):
    require(sha256((root/"plan.json").read_bytes()).hexdigest() == pin, "plan hash")
    plan = read(root/"plan.json")
    corpus = read(root/"tokens.json")
    require(sha256((root/"tokens.json").read_bytes()).hexdigest() == plan["tokens_sha256"], "corpus")
    for group, ids in corpus.items():
        require(len(ids) == 65536 and read(root/(group+".json")) == ids, "physical inputs")
    binary = plan["retained_assets"]["probe"]
    trials = {}
    for step in plan["work"]:
        name = step["name"]
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        env.update(step["env"])
        require(read(root/(name+"-command.json")) == dict(argv=step["argv"], env=env)
                and step["argv"][0] == binary["path"]
                and read(root/(name+"-exit.json"))["actual_exit_code"] == 0, "command")
        if name == "preflight-probe":
            require(read(root/(name+".stdout")) == binary["identity"], "masked identity")
            continue
        _, arm, group, _ = name.split("-")
        mode = "ar" if arm == "ar" else "mtp"
        expected = plan["expected"]["q2-"+mode]
        jobs, inputs, sample = extract(root, name, "q2", mode, binary["identity"]["build_id"], expected)
        lines = (root/(name+".stderr")).read_text().splitlines()
        outputs, sizes = [], []
        for u, job in enumerate(jobs):
            part = corpus[group][8192*u:8192*(u+1)]
            require(inputs[u]["physical_ids"] == part and inputs[u]["physical_ids_sha256"] == digest(part),
                    "physical input drift")
            require(job["prompt_tokens"] == job["prefill_tokens"] == 8192 and job["prefill_calls"] == 4
                    and job["live_cached_tokens"] == job["ssd_cached_tokens"] == job["cached_tokens"]
                    == job["checkpoint_replayed_tokens"] == 0, "unexpected reuse")
            outputs.append(digest(job["output_ids"]))
            sizes.append(job["output_tokens"])
            require(0 < sizes[-1] == len(job["output_ids"]) <= 128 and
                    (job["finish"] == "stop" or (job["finish"] == "length" and sizes[-1] == 128))
                    and 0 <= job["mtp_accepted_tokens"] <= job["mtp_drafted_tokens"]
                    and (mode != "ar" or job["mtp_drafted_tokens"] == 0), "invalid answer accounting")
        events = trace(lines, 128 if arm == "ar" else 135, sizes)
        empty = reconcile(lines, jobs)
        service = sample["decode_service"]
        require(sum(sizes) == sample["output_tokens"] == service["tokens"]
                and len(events["widths"]) == service["calls"]
                and sum(events["widths"]) == sum(job["decode_calls"] for job in jobs), "service")
        route = [0, 46, 0, 0] if arm == "mtp" else [36, 0, 46, 46]
        require(events["gaps"] == [1]*7 and events["routes"] == [route]*32, "prompt route")
        trials[name] = dict(events=events, output_hashes=outputs, sizes=sizes, empty=empty,
                            finishes=[job["finish"] for job in jobs],
                            pairs=lines.count("LIE_QWEN_GDN_PAIR sessions=8 positions=16"))
    require(len(trials) == 8, "trial count")
    return dict(plan_sha256=pin, trials=trials)


def reviewer(prior):
    """Reuse the pinned scheduling and identity auditor with ordinary stop behavior."""
    source = prior[:prior.index("    hashes, counts = [], []")]
    for left, right in (
        ("def trace(lines, sections):", "def trace(lines, sections, sizes):"),
        ('require(tokens > 0, "empty decode")', 'require(tokens >= 0, "negative decode")'),
        ("outputs[job] == 128", "outputs[job] == sizes[list(chunks).index(job)]"),
        ("mode, build, expected, corpus):", "mode, build, expected):"),
        ('identity["reasoning_mode"] == "on"', 'identity["reasoning_mode"] == "off"'),
        ('identity["eos_policy"] == "ignore"', 'identity["eos_policy"] == "stop"'),
        ('sample["output_tokens"] == 1024', '0 < sample["output_tokens"] <= 1024'),
    ):
        check(source.count(left) == 1, "wrong prior auditor "+left)
        source = source.replace(left, right)
    source += '''    return jobs, inputs, sample

'''
    return source + getsource(reconcile) + "\n" + getsource(review_tasks) + '''

if __name__ == "__main__":
    print(json.dumps(review_tasks(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
'''
