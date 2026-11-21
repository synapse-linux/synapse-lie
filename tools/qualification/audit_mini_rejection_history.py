# SPDX-License-Identifier: MIT
"""Compare three assistant-history encodings at the original parser recoveries."""
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from jinja2.sandbox import ImmutableSandboxedEnvironment

from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, ROOT, archived_tools, read, require, sha

GENERATION_OPEN = [248045, 74455, 198, 248068, 198]


def rejections(trajectory, parser, response_evidence):
    steps = [s for s in trajectory["steps"] if s["source"] == "agent"]
    for index, step in enumerate(steps):
        event = response_evidence(step, parser)
        if not event["native_parser_rejection_recorded"]:
            continue
        require(event["replay_matches_native_rejection"] and index + 1 < len(steps), "recovery turn")
        require(not step.get("tool_calls") and not steps[index+1].get("extra", {}).get("context_management"), "adjacent recovery")
        feedback, = step["observation"]["results"]
        require(feedback["content"].startswith("Previous response had parsing errors:"), "native feedback")
        yield index, step, steps[index+1], feedback["content"]


def main():
    if not __debug__:
        raise RuntimeError("collection readers require enabled assertions")
    turns, response_evidence, parser = archived_tools()
    pins = read(REPORTS/"mini-gufo-first-effort-and-parser-2026-11-19.json")
    public_index = EVIDENCE/"mini-regex-reasoning-history-20261119-r1261/published-first-inputs/sources.json"
    require(sha(public_index) == pins["public_transcript_index_sha256"], "public source index")
    encoder = EVIDENCE/"mini-regex-reasoning-history-20261119-r1261/gufo-439a73-tokenize"
    fixture = EVIDENCE/"mini-original-tokenizer-parity-20261112-r957/tokenizer-metadata-fixture.gguf"
    template = EVIDENCE/"mini-original-template-parity-20261112-r956/original-template.jinja"
    require(sha(encoder)==pins["encoder_binary_sha256"] and sha(fixture)==pins["tokenizer_fixture_sha256"], "pinned tokenizer")
    require(sha(template)==read(REPORTS/"mini-original-template-parity-r956-2026-11-12.json")["template_sha256"], "pinned template")
    render = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True).from_string(template.read_text()).render
    cases = []
    for item in read(public_index):
        path = ROOT/item["local"]
        require(sha(path)==item["sha256"], "published trajectory")
        data = read(path)
        for index, step, following, feedback in rejections(data, parser, response_evidence):
            cases.append(("gufo",item["task"],index,step,following,feedback,item["sha256"],None))
    cohort = REPORTS/"mini-selected-medium-core19-2026-11-19.json"
    require(sha(cohort)=="1eb6c6c10a4f520dea9050e01776eda43ce5cfb3d92807b1c7acbab456a32b1b", "selected LIE cohort")
    for task in read(cohort)["rows"]:
        if not task["native"]:
            continue
        folder = EVIDENCE/task["source"]
        native = task["native"]
        path, = (folder/folder.name/"q2/benchmark/jobs").glob("*-"+task["task"]+"/*__*/agent/trajectory.json")
        require(sha(path)==native["trajectory_sha256"], "LIE trajectory")
        records = turns(folder, task["task"], task["receipt_sha256"], native["replies"])
        for index, step, following, feedback in rejections(read(path), parser, response_evidence):
            physical = []
            for f, witness, checked in records[index:index+2]:
                ids = checked(f.with_name(f.name.replace(".witness.json",".prompt.json")))
                require(witness["prompt_tokens"] == len(ids), "physical token count")
                physical.append(ids)
            cases.append(("lie", task["task"], index, step, following, feedback, native["trajectory_sha256"],physical))

    report = []
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        command = [str(encoder),str(fixture)]
        groups = []
        for number, (engine, task, index, step, following, feedback, pin, physical) in enumerate(cases):
            # The final user ends at an explicit model role delimiter, so its
            # content can be replaced with this anchor when computing the suffix.
            anchor = [{"role":"user","content":"Anchor"}]
            options = dict(enable_thinking=True, add_generation_prompt=True, reasoning_effort=("medium" if engine=="lie" else "xhigh"))
            inputs = {"before":render(messages=anchor,preserve_thinking=True,**options)}
            for name, keep, thought in (("discard",False,False),("empty_frame",True,False),("with_reasoning",True,True)):
                assistant = {"role":"assistant","content":step["message"]}
                if thought:
                    assistant["reasoning_content"] = step.get("reasoning_content") or ""
                messages = [*anchor,assistant,{"role":"user","content":feedback}]
                inputs[name]=render(messages=messages,preserve_thinking=keep,**options)
            outputs={}
            for name,text in inputs.items():
                src = tmp/f"{number}-{name}.txt"
                dst = src.with_suffix(".ids")
                src.write_bytes(text.encode())
                command.extend((str(src),str(dst)))
                outputs[name]=dst
            groups.append(outputs)
        subprocess.run(command,timeout=90,check=True,capture_output=True)
        for case, paths in zip(cases,groups,strict=True):
            engine, task, index, step, following, feedback, pin, physical = case
            tokens = {k:read(v) for k,v in paths.items()}
            before = tokens.pop("before")
            require(before[-5:]==GENERATION_OPEN,"fresh assistant opening")
            frozen = before[:-5]
            require(all(v[:len(frozen)]==frozen and v[-5:]==GENERATION_OPEN for v in tokens.values()), "history suffix")
            delta = {k:len(v)-len(before) for k,v in tokens.items()}
            observed = following["metrics"]["prompt_tokens"]-step["metrics"]["prompt_tokens"]
            if physical:
                first, next_prompt = physical
                require(observed==len(next_prompt)-len(first) and first[-5:]==GENERATION_OPEN, "observed change")
                require(first[:-5]+tokens["empty_frame"][len(frozen):]==next_prompt, "complete LIE input parity")
            report.append(dict(engine=engine,task=task,rejected_turn=index+1,trajectory_sha256=pin,
                               observed_delta=observed,template_token_deltas=delta,
                               compatible=[k for k,v in delta.items() if v==observed],
                               complete_next_prompt_id_check=physical is not None))
    groups = {}
    for engine in ("gufo","lie"):
        rows = [r for r in report if r["engine"]==engine]
        groups[engine] = dict(pairs=len(rows), compatible=Counter("+".join(r["compatible"]) or "none" for r in rows))
    return dict(template_sha256=sha(template),public_transcript_index_sha256=sha(public_index),
                encoder_sha256=sha(encoder),metadata_sha256=sha(fixture),groups=groups,pairs=report,
                scope="Only consecutive recoveries with the rejected raw assistant message and exact next user feedback. Published Gufo physical IDs and CLI are unavailable. Compare token counts for Gufo and verify complete input IDs for LIE.")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
