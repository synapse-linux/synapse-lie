# SPDX-License-Identifier: MIT
"""Join hidden end-of-turn objects to the original client's subsequent accepted action.
Only counters and digests leave the replay. No generated text is sent to a terminal.
"""
import hashlib
import inspect
import json
from pathlib import Path

from audit_mini_close_replays import CATALOG, DECODER, EVIDENCE, REPORTS, archived_tools, decode, read, require, sha
from audit_mini_reasoning_drafts import DEC, START, first_drafts
from mini_physical_boundary import physical_turn_evidence


def actions(parsed, durations=True):
    return dict(complete=parsed.is_task_complete, commands=[
        (command.keystrokes, min(command.duration, 60)) if durations else command.keystrokes
        for command in parsed.commands])


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def audit():
    cohort = next(s for s in read(REPORTS / 'mini-reasoning-draft-boundaries-2026-11-21.json')['scopes']
                  if s['scope'] == 'halo-q2-mini-high-selected-full-20261115-r1118')
    require(sha(CATALOG) == '2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d' and
            sha(DECODER) == '2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f', 'token decoder')
    stage = EVIDENCE / cohort['scope'] / cohort['scope']
    require(sha(stage/'strong-closure.json') == cohort['strong_sha256'], 'strong closure')
    inventory = read(stage/'strong-closure.json')['artifact_hashes']
    parser = archived_tools()[2]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], str(path))
        return read(path)

    plan = checked(stage/'plan.json')
    size = plan['model_assets']['qwen']['stat']['bytes']
    jobs = {}
    for entry in plan['evaluation']['jobs']:
        task = entry['task']
        limits = [checked(stage/'q2'/f'{task}-{side}.json')['completions']['last']['job_id']
                  for side in ('before', 'after')]
        for job in range(limits[0]+1, limits[1]+1):
            require(job not in jobs, 'overlapping task intervals')
            jobs[job] = (entry, limits[1])

    def generation(job):
        path, = (stage/'q2/request-witness').glob(f'*-{job}.0.witness.json')
        m = checked(path)
        ids = checked(path.with_name(path.name.replace('witness.json', 'output.json')))
        require(m['job_id'] == job and m['physical_ids_complete'] and m['retired'] and
                len(ids) == m['output_tokens'], 'physical output')
        answer, reasoning, _ = decode(ids, size)
        return answer, reasoning, m, sha(path)

    rows = []
    for hit in cohort['hits']:
        job = hit['job']
        entry, last = jobs[job]
        result, = (stage/'q2/benchmark/jobs'/entry['job_name']).glob('*__*/result.json')
        traj = result.parent/'agent/trajectory.json'
        steps = [s for s in checked(traj)['steps'] if s['source'] == 'agent']
        answer, thought, w, proof = generation(job)
        require(not answer and hit['draft_end_offsets'] == [w['output_tokens']] and
                w['reasoning_tokens'] == w['output_tokens'] and w['finish'] == 1 and w['terminal_token'] == 248046, 'empty natural stop')
        text = thought.decode()
        end, second = first_drafts(text, parser)
        require(end is not None and second is None and not text[end:].strip(), 'single final draft')
        matches = []
        for start in START.finditer(text, 0, end):
            try:
                value, pos = DEC.raw_decode(text, start.start(1))
            except (ValueError, RecursionError):
                continue
            if pos == end and isinstance(value, dict):
                matches.append(start.start(1))
        begin, = matches
        proposed = parser.parse_response(text[begin:end])
        require(not proposed.error, 'draft parses offline')
        index, = (i for i,s in enumerate(steps) if (s.get('reasoning_content') or '') == text and s.get('message')=='')
        native = physical_turn_evidence(steps[index], answer, thought, parser)
        require(native['native_parser_rejection'] and not native['native_commands'], 'empty native reply')
        prompt_path, = (stage / "q2/request-witness").glob(f"*-{job + 1}.request.json")
        next_messages = checked(prompt_path)["messages"]
        require(all(set(m) == {"role", "content"} and isinstance(m["content"], str) for m in next_messages),
                "complete native message fields")
        previous, feedback = next_messages[-2:]
        require(previous == {"role": "assistant", "content": ""}, "empty assistant message on retry")
        original_feedback = [r["content"] for r in steps[index]["observation"]["results"]
                             if r["content"].startswith("Previous response had parsing errors:")]
        require(original_feedback == [feedback["content"]] and feedback["role"] == "user",
                "original parser feedback sent on the next request")
        draft_in_messages = any(text[begin:end] in m["content"] for m in next_messages)
        # Establish a physical/native join for every following turn through the accepted reply.
        skipped = 0
        retry_chain_tokens = 0
        retry_chain_decode_ns = 0
        for n in range(job+1, last+1):
            step = steps[index + n-job]
            a, t, meta, retry_proof = generation(n)
            retry_chain_tokens += meta["output_tokens"]
            retry_chain_decode_ns += meta["decode_ns"]
            outcome = physical_turn_evidence(step, a, t, parser)
            if outcome['native_parser_rejection']:
                skipped += 1
                continue
            retry = parser.parse_response(a.decode())
            break
        else:
            raise ValueError('no subsequent accepted reply for '+str(job))
        original, recovered = actions(proposed), actions(retry)
        before, after = actions(proposed, False), actions(retry, False)
        overlap = sum(1 for cmd in set(before['commands']) if cmd in after['commands'])
        receipt = checked(result)
        verifier = receipt['verifier_result']
        exception = receipt['exception_info']
        rows.append(dict(task=entry['task'],job=job,native_turn=index+1,thinking_tokens=w['reasoning_tokens'],
            no_visible_bytes=True,commands_executed_on_empty_turn=0,draft_commands=len(proposed.commands),
            draft_marks_complete=proposed.is_task_complete,bytes_before_object=len(text[:begin].encode()),
            object_bytes=len(text[begin:end].encode()),draft_has_parser_warning=bool(proposed.warning),
            next_http_request_sha256=sha(prompt_path),retry_assistant_content_bytes=0,
            retry_user_feedback_bytes=len(feedback["content"].encode()),
            retry_user_feedback_sha256=hashlib.sha256(feedback["content"].encode()).hexdigest(),
            complete_hidden_object_present_in_retry_messages=draft_in_messages,
            next_accepted_job=n,next_accepted_turn=index+n-job+1,intervening_rejected_replies=skipped,
            retry_output_tokens=meta['output_tokens'],retry_chain_tokens=retry_chain_tokens,
            retry_chain_decode_ns=retry_chain_decode_ns,retry_commands=len(retry.commands),retry_marks_complete=retry.is_task_complete,
            common_distinct_command_inputs=overlap,same_action_including_duration=original==recovered,
            same_ordered_inputs_and_completion=before==after,draft_action_sha256=digest(original),
            retry_action_sha256=digest(recovered),witness_sha256=proof,retry_witness_sha256=retry_proof,
            trajectory_sha256=sha(traj),native_task_reward=verifier['rewards'] if verifier else None,
            native_exception_type=exception['exception_type'] if exception else None))
    require(len(rows)==6 and len({r['job'] for r in rows})==6,'six original turns')
    return dict(scope=cohort['scope'],strong_sha256=cohort['strong_sha256'],rows=rows,
        parser_source_sha256=sha(Path(inspect.getfile(type(parser)))),
        total_retry_output_tokens=sum(r['retry_output_tokens'] for r in rows),
        total_retry_chain_tokens=sum(r['retry_chain_tokens'] for r in rows),
        total_retry_chain_decode_ns=sum(r['retry_chain_decode_ns'] for r in rows),
        exact_matches=sum(r['same_action_including_duration'] for r in rows),
        ordered_input_matches=sum(r['same_ordered_inputs_and_completion'] for r in rows),
        original_task_scores_added=0,generated_commands_executed=0,
        limitations='Textual action equality neither measures alternative command semantics nor predicts a counterfactual score. No hidden draft was delivered to the client.')

if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
