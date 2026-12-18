#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile Spark Q4 HTTP slot restoration with the actual host MoE calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

from c8_http_turns_review import events
from spark_http_slots import compare
from spark_release import digest, release, require


def selectors(line, tail_min=1024):
    require(tail_min in (512, 1024), "unknown Q4 prefill threshold")
    parts = line.split()
    require(len(parts) == 10 and parts[0] == "G01_Q4", "missing Q4 binding")
    phase, rows = map(int, parts[1:3])
    path = parts[3]
    gate, down, count, *shared = map(int, parts[4:])
    require(phase in (0, 1) and 1 <= rows <= (2048 if phase else 8), "phase geometry")
    grouped = phase and rows >= tail_min
    singleton = not phase and rows == 1
    if grouped:
        expected = ("grouped", 2, 1, 2)  # paired word loads, paired scalar down
    elif singleton:
        expected = ("singleton", 0, 0, 1)
    else:
        expected = ("direct", int(not phase), 0, 2)
    require((path, gate, down, count) == expected, "routed selection")
    require(shared == [int(rows == 2048)]*3, "shared Q8 mode")
    return phase, rows, path


def dispatch(lines, tail_min=1024):
    """Count complete prefill layers. Host decode capture can be less frequent than replay."""
    prompt = decode = None
    successful = Counter()
    decode_layers = Counter()
    cancelled = []
    observed = 0
    for line in lines:
        if line.startswith("G01_HTTP trace "):
            _, kind, status, width, job, pos, size, *_ = map(int, line.split()[2:])
            if kind in (1, 3):
                require(prompt is None and decode is None, "overlapping submissions")
                if kind == 1:
                    prompt = [job, pos, size, 0]
                else:
                    decode = width
            elif kind == 2:
                require(prompt and prompt[0] == job, "unpaired prefill")
                if status:
                    require(job == 9 and status == 4 and 0 <= prompt[3] <= 48, "unexpected interruption")
                    cancelled.append(prompt[3])
                else:
                    require(prompt[3] == 48, "incomplete prefill")
                    successful[prompt[2]] += 1
                prompt = None
            elif kind == 4:
                require(width == decode and not status, "unpaired decode")
                decode = None
        elif line.startswith("G01_Q4 "):
            phase, rows, _ = selectors(line, tail_min)
            observed += 1
            if phase:
                require(prompt and rows == prompt[2], "wrong prefill owner or rows")
                prompt[3] += 1
            else:
                # A batch can include a cached first token. Only the remaining
                # rows need a numerical forward.
                require(decode and rows <= decode, "decode outside scheduled batch")
                decode_layers[rows] += 1
    require(prompt is None and decode is None and successful and decode_layers, "incomplete trace")
    return dict(host_calls=observed, completed_prefill_chunks=dict(sorted(successful.items())),
                cancelled_chunk_host_calls=cancelled,
                decode_host_calls_by_rows=dict(sorted(decode_layers.items())))


def prefill_intervals(lines):
    """Owner begin to return. Retain every physical chunk, including cancellation."""
    records = []
    pending = None
    for _, clock, kind, status, rows in events(lines):
        job, pos, size, _ = rows[0]
        if kind == 1:
            require(pending is None and not status, "unexpected prefill begin")
            pending = (job, pos, size, clock)
        elif kind == 2:
            require(pending and pending[0] == job and clock >= pending[3], "prefill return")
            records.append(dict(job=job, position=pending[1], rows=pending[2], status=status,
                                elapsed_ms=(clock-pending[3])/1e6))
            pending = None
    require(records and pending is None, "unfinished prefill")
    return records


def service_receipt(files):
    trace = list(events(files['c8.server.log'].splitlines()))
    grant, = [clock for _, clock, kind, _, rows in trace if kind == 12 and rows[0][0] == 11]
    end, = [clock for _, clock, kind, _, rows in trace if kind == 13 and rows[0][0] == 11]
    serial = next((len(rows) for _, clock, kind, _, rows in trace if kind == 3 and clock >= end), None)
    require(end > grant and serial, "no batch after replacement")
    observations = json.loads(files['c8.result.json'])
    gaps = []
    echo = {}
    for key, row in observations.items():
        if not isinstance(row, dict) or 'frames' not in row:
            continue
        chunks = [(t, c['delta']['content']) for t, frame in row['frames']
                  for c in frame.get('choices', []) if c['delta'].get('content')]
        tokens = ''.join(v for _, v in chunks).split()
        echo[key] = dict(words=len(tokens), repeated_echo=bool(tokens) and set(tokens) == {'echo'})
        if key.startswith("peer-"):
            gaps.append(max((b[0]-a[0])/1e6 for a, b in zip(chunks, chunks[1:])))
    require(len(echo) == 11 and len(gaps) == 6, "stream coverage")
    return dict(replacement_exclusive_ms=(end-grant)/1e6, first_resumed_width=serial,
                max_peer_content_gap_ms=max(gaps), words=echo)


def review(root, tail_min=1024):
    return review_record(*release(root), tail_min)


def review_record(plan, files, info, tail_min):
    require(info['exit'] == 0 and plan['cases'] == ['c1', 'c8'] and set(plan['models']) == {'q4'}
            and not json.loads(files['masked-build-exit.json'])['exit'], "not a completed Q4 trial")
    identity = json.loads(files['identity.json'])
    require(identity['build_id'] == plan['commit'] and identity['engine'] == 'qwen4exp-cuda'
            and identity['ownership'] == 'lie-owned-c17-cuda'
            and 'LIE_SPARK_Q4_GROUPED_PREFILL:BOOL=ON' in files['masked.txt'].splitlines()
            and 'LIE_SPARK_QSA_MULTISLOT_PREFILL:BOOL=OFF' in files['masked.txt'].splitlines()
            and '--wrap=lie_cuda_qwen4exp_moe_enqueue' in files['link.txt'], "binary or preset")
    require(all(digest(files[k].encode()) == v for k, v in plan['assets'].items()), "driver or input")
    frozen = json.loads(files['review.json'])
    require(frozen['matched_protocol'] and all(frozen['selected_ids'].values())
            and all(frozen['texts'].values()), "original review")
    diagnostic = compare(plan, files)
    require(diagnostic['identical_selected_ids'] == 11 and diagnostic['c1'] == diagnostic['c8'],
            "output parity")
    info["diagnostic"] = diagnostic
    info["service"] = service_receipt(files)
    info["host_dispatch"] = {}
    for case, width in [('c1', 1), ('c8', 8)]:
        argv = json.loads(files[case+'.argv.json'])
        require('--scheduler' not in argv and '--mtp' not in argv
                and str(Path(plan['model_root'])/'Qwen3.8-Flash-Next-Q4.gguf') in argv
                and all(argv.count(key) == 1 and argv[argv.index(key)+1] == value for key, value in (
                    ('--context', '16384'), ('--max-active', str(width)), ('--temperature', '0'),
                    ('--prefill-chunk', '2048'), ('--thinking', 'off'), ('--kv-live-session-cache', 'off')
                )), "server configuration")
        seen = dispatch(files[case+'.server.log'].splitlines(), tail_min)
        chunks = seen['completed_prefill_chunks']
        require(seen['host_calls'] == frozen['host_moe_records'][case]
                and len(seen['cancelled_chunk_host_calls']) == int(width == 8)
                and 2048 in chunks and 47 in chunks
                and width in seen['decode_host_calls_by_rows'], "host coverage")
        if width == 8:
            require(1268 in chunks and sum(chunks.values()) + 1 == diagnostic['prefill_calls'],
                    "partial suffix or count")
        seen['prefill_intervals'] = prefill_intervals(files[case+'.server.log'].splitlines())
        info['host_dispatch'][case] = seen
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    print(json.dumps(review(parser.parse_args().scope), indent=2, sort_keys=True))
