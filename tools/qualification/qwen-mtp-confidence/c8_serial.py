# SPDX-License-Identifier: MIT
"""Compare serial Q2 MTP prompt dispatches with eight resident slots."""
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

from c1_hc_start import read_frontier
from c8_q4_exclusive import policy
from c8_q4_http import require
from report import check, read


def trace(lines):
    """Match ownership to four actual provider returns and completed decode rows."""
    active = pending = submission = None
    chunks, outputs, frontiers = {}, {}, {}
    released, retired, parts, widths, routes = [], set(), [], [], []
    gaps = [0] * 8
    serial = 0
    for line in lines:
        if not line.startswith("G01_"):
            continue
        if line.startswith("G01_CHUNK "):
            size, status, *calls = map(int, line.split()[1:])
            require(active and pending == ("pp", active, size) and submission is None
                    and status == 0 and len(calls) == 4 and min(calls) >= 0, "unpaired dispatch")
            submission = calls
            continue
        if line.startswith(("G01_PART ", "G01_HC ")):
            require(active and active not in frontiers and submission is not None
                    and pending == ("pp", active, 8192), "capture outside final chunk")
            parts.append(line)
            if line.startswith("G01_HC "):
                state = read_frontier(parts, 135)
                require(state.pop("calls") == submission[1:], "capture dispatch mismatch")
                frontiers[active] = state
                parts = []
            continue
        require(line.startswith("G01_HTTP trace "), "unexpected observer output")
        seq, kind, status, n, *fields = map(int, line.split()[2:])
        serial += 1
        jobs = tuple(fields[::4])
        require(seq == serial and status == 0 and 1 <= n <= 8 and len(fields) == n * 4
                and len(set(jobs)) == n and min(jobs) > 0 and not any(fields[3::4]), "trace loss or error")
        job, pos, size = fields[:3]
        if kind == 0:  # admitted
            require(n == 1 and job not in chunks and len(chunks) < 8, "admission")
            chunks[job] = outputs[job] = 0
        elif kind == 12:  # cold owner
            require(n == 1 and not active and not pending and not pos and job in chunks
                    and list(chunks)[len(released):][:1] == [job], "overlap or wrong FIFO")
            active = job
        elif kind == 1:  # prefill begins
            require(n == 1 and active == job and not pending and chunks[job] < 4 and
                    pos == 2048 * chunks[job] and size == 2048, "interleaved or partial prefill")
            pending = ("pp", job, pos + size)
        elif kind == 2:
            require(n == 1 and active == job and pending == ("pp", job, pos) and size == 2048
                    and submission is not None, "unfinished chunk")
            chunks[job] += 1
            routes.append(submission)
            pending = submission = None
        elif kind == 13:
            require(n == 1 and active == job and not pending and chunks[job] == 4
                    and pos == 8192 and job in frontiers and not parts, "early release")
            released.append(job)
            active = None
        elif kind == 3:  # decode begins
            require(not active and not pending and set(jobs) <= set(released) - retired,
                    "decode inside exclusive prefill")
            gaps[len(released)-1] += 1
            widths.append(n)
            pending = ("tg", jobs)
        elif kind == 4:
            require(not active and pending == ("tg", jobs), "unmatched decode")
            for key, tokens in zip(jobs, fields[2::4], strict=True):
                require(tokens > 0, "empty decode")
                outputs[key] += tokens
            pending = None
        elif kind == 11:
            require(n == 1 and job in released and job not in retired and outputs[job] == 128,
                    "bad retirement")
            retired.add(job)
        else:
            require(kind in (5, 6), "unexpected cache event")
    require(len(retired) == len(released) == len(frontiers) == 8 and not pending and not active
            and min(gaps) > 0 and max(widths) == 8, "missing owner or decode resumption")
    return dict(records=serial, owners=len(released), gaps=gaps[:-1], widths=widths, routes=routes,
                frontiers=list(frontiers.values()))


# Included verbatim by reviewer() alongside the frozen C8 extract function.
def review_serial(root, pin):
    require(sha256((root/"plan.json").read_bytes()).hexdigest() == pin, "plan hash")
    plan = read(root/"plan.json")
    require(sha256((root/"tokens.json").read_bytes()).hexdigest() == plan["tokens_sha256"], "corpus")
    corpus = read(root/"tokens.json")
    trials, probes = {}, {}
    for step in plan["work"]:
        name = step["name"]
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        env.update(step["env"])
        require(read(root/(name+"-command.json")) == dict(argv=step["argv"], env=env)
                and read(root/(name+"-exit.json"))["actual_exit_code"] == 0, "changed command")
        if name.startswith("preflight-"):
            require(read(root/(name+".stdout")) == plan["assets"][name.split("-")[1]]["identity"],
                    "build identity")
            continue
        arm = name.split("-")[-1]
        build = plan["assets"][arm]["identity"]["build_id"]
        row = extract(root, name, "q2", "mtp", build, plan["expected"]["q2-mtp"], corpus)
        lines = (root/(name+".stderr")).read_text().splitlines()
        if arm == "probe":
            events = trace(lines)
            require(sum(events["widths"]) == sum(x[0] for x in row["counts"])
                    and len(events["widths"]) == row["singles"] + row["batches"], "decode accounting")
            probes[name] = events
        else:
            require(not any(l.startswith("G01_") for l in lines), "instrumented timing")
        trials[name] = row
    require(len(probes) == 2 and len(trials) == 10, "missing trial")
    left, right = probes.values()
    return dict(plan_sha256=pin, trials=trials, probes=probes,
                same_state=left["frontiers"] == right["frontiers"],
                same_outputs=len({json.dumps(t["outputs"]) for t in trials.values()}) == 1,
                same_counts=len({json.dumps(t["counts"]) for t in trials.values()}) == 1)


def reviewer(original):
    """Keep the original physical input and clock assertions with a new policy check."""
    start = original.index("def extract(")
    end = original.index("def review(")
    body = original[start:end].replace('    identity, = events("identity")',
        '    identity, = events("identity")\n    policy(identity, events("core_ready"))')
    check('    policy(identity,' in body, "missing policy witness")
    return (original[:start] + "\nimport re, hashlib\ncheck = require\n" + getsource(policy) +
            "\n" + getsource(read_frontier) + "\n" + getsource(trace) + "\n" + body +
            getsource(review_serial) + '\nif __name__ == "__main__":\n'
            '    print(json.dumps(review_serial(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))\n')
