# SPDX-License-Identifier: MIT
"""Replay physical medium-Mini replies through LIE's existing HTTP JSON-object grammar."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import tempfile

from audit_mini_close_replays import CATALOG, DECODER
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, load_cohort, read, require, sha


def decoded(ids, model_bytes):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "ids").write_text(json.dumps(ids))
        meta = json.loads(subprocess.check_output(
            [DECODER, CATALOG, str(model_bytes), root / "ids", root / "out"], timeout=45))
        raw = (root / "out.raw").read_bytes()
        answer = (root / "out.answer").read_bytes()
        require((len(ids), len(raw), len(answer)) ==
                (meta["physical_output_tokens"], meta["raw_bytes"], meta["answer_bytes"]), "physical inventory")
        return raw, answer


def replay(probe, frames, *options):
    data = b"".join(str(len(b)).encode("ascii") + b"\n" + b + b"\n" for b in frames)
    result = subprocess.run([probe, *options], input=data, capture_output=True, check=True, timeout=180)
    return result.stdout.decode("ascii").splitlines()


def inspect_tab(probe, parser, ids, raw, answer, offset, model_bytes):
    # An actual tab has the same decoded value as its two-byte JSON escape.
    require(answer[offset:offset + 1] == b"\t" and answer.count(b"\t") == 1 and
            raw.endswith(answer) and parser.parse_response(answer.decode()).error, "native literal tab")
    escaped = answer[:offset] + b"\\t" + answer[offset + 1:]
    fields = json.loads(answer, strict=False)
    fixed = parser.parse_response(escaped.decode())
    require(json.loads(escaped) == fields and not fixed.error and
            [c.keystrokes for c in fixed.commands] == [c["keystrokes"] for c in fields["commands"]] and
            replay(probe, [raw[:-len(answer)] + escaped]) == ["complete"], "same decoded fields after escape")

    # Use the measured, unmasked next-token distributions at this exact prefix.
    # Keep all later observed tokens fixed. Parsing does not execute any action.
    source = EVIDENCE / "mini-json-bracket-targets-20261120-r1273/transfer.json"
    require(sha(source) == "a67fa0f43d31559601e9d007d7dfebe6de42d0107f38cb48e7ca23503cc41f66", "conditional distributions")
    case = read(source)["cases"]["scheduler"]
    published = read(REPORTS / "mini-json-bracket-transfer-r1273-2026-11-20.json")["cases"]["scheduler"]
    require(case["forced_row_sha256"] == published["forced_row_sha256"] == case["cold_row_sha256"] and
            case["states"]["restored"] == case["states"]["cold"], "measured target row")
    position = case["prior_output"]
    require(ids[position] == case["original_token"] and len(decoded(ids[:position], model_bytes)[0]) ==
            len(raw) - len(answer) + offset, "physical token position")
    bad_piece = decoded([ids[position]], model_bytes)[0]
    require(answer[offset:].startswith(bad_piece), "original tokenizer piece")
    counts = {}
    for profile, state in case["states"]["restored"].items():
        mass = Counter()
        for row in state["full_support"]:
            piece = decoded([row["token"]], model_bytes)[0]
            data = answer[:offset] + piece + answer[offset + len(bad_piece):]
            parsed = parser.parse_response(data.decode())
            require((not parsed.error) == row["suffix_accepted"], "native parser control")
            if parsed.error:
                outcome = "rejected"
            else:
                outcome = "same_command_arguments" if json.loads(data)["commands"] == fields["commands"] else "changed_command_arguments"
            mass[outcome] += row["p"]
        require(math.isclose(sum(mass.values()), 1) and
                math.isclose(1 - mass["rejected"], published["measurements"][profile]["p_accepted_with_observed_suffix"]),
                "ranked support")
        counts[profile] = {outcome: mass[outcome] for outcome in
                           ("same_command_arguments", "changed_command_arguments", "rejected")}
    return dict(escaped_tab_only_native_accepted=True, escaped_tab_only_same_decoded_fields=True,
                command_count=len(fixed.commands), recorded_token_index=position,
                probabilities_with_recorded_suffix=counts, unmasked_source_sha256=sha(source))


def audit(probe):
    reference = read(REPORTS / "mini-reasoning-answer-cohort-2026-11-21.json")
    require(sha(CATALOG) == reference["tokenizer_catalog_sha256"] and
            sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f", "physical decoder")
    close = b"</think>"
    fixtures = [b"thinking", close, close + b'{}', close + b'{"s":"a\tb"}', close + b'{"s":"a\\tb"}',
                close + b'{}\n{}', close + b'{}\n']
    require(replay(probe, fixtures) == ["incomplete", "incomplete", "complete", "byte 15", "complete",
                                        "byte 11", "complete"], "grammar boundary controls")
    tools = archived_tools()
    cohort = load_cohort(*tools)
    decoded_rows = [decoded(ids, reference["logical_model_bytes"]) for _, _, _, ids, _ in cohort]
    results = replay(probe, [raw for raw, _ in decoded_rows])
    counts, mismatches, tab = {}, [], None
    for (task, turn, harbor, ids, _), (raw, answer), result in zip(cohort, decoded_rows, results, strict=True):
        status = result.split()[0]
        require(status in {"complete", "incomplete", "byte"}, "grammar result")
        counts.setdefault(harbor, Counter())[status] += 1
        if status == "byte":
            index = int(result.split()[1])
            require(0 <= index < len(raw), "rejected byte offset")
            offset = index - (len(raw) - len(answer))
            in_answer = 0 <= offset < len(answer) and raw.endswith(answer)
            mismatches.append(dict(task=task, turn=turn, harbor=harbor, raw_byte_offset=index,
                                   answer_byte_offset=offset if in_answer else None, byte=raw[index]))
            if task == "llm-inference-batching-scheduler" and turn == 29:
                require(in_answer and harbor == "INVALID_JSON", "scheduler syntax incident")
                tab = inspect_tab(probe, tools[2], ids, raw, answer, offset, reference["logical_model_bytes"])
    require(tab is not None, "missing scheduler incident")
    return dict(cohort_sha256=reference["source_cohort_sha256"], decoder_sha256=sha(DECODER),
                probe_source_sha256=sha(Path(__file__).with_name("mini-reasoning-json-prefix.cpp")),
                catalog_sha256=sha(CATALOG), classification="HOST_REPLAY_OF_PHYSICAL_OUTPUT_BYTES",
                mode="chat.json_object with thinking", replies=len(results),
                counts_by_original_parser=counts, first_refused_bytes=mismatches, scheduler_tab=tab,
                scored_tasks=0, generated_commands_executed=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    print(json.dumps(audit(parser.parse_args().probe.resolve()), indent=2))
