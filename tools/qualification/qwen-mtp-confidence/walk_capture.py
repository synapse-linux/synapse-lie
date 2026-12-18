# SPDX-License-Identifier: MIT
"""Keep a reversible JSONL receipt without storing every copy of the input prefix."""

import hashlib
import json
import re


INPUT_ARRAY = re.compile(rb'"physical_ids":\[([0-9,-]+)\]')
MAX_LINE = 2 << 20
MAX_RECEIPT = 4 << 20


def capture_walk(source, destination, corpus, frontiers):
    """Match emitted physical IDs before replacing their repeated prefix with its byte count."""
    digest = hashlib.sha256()
    pp_inputs = 0
    retained = 0
    complete = False
    while raw := source.readline(MAX_LINE + 1):
        if len(raw) > MAX_LINE or not raw.endswith(b"\n") or complete:
            raise ValueError("Invalid benchmark stream boundary")
        digest.update(raw)
        match = INPUT_ARRAY.search(raw)
        if match:
            start, end = match.span(1)
            pp_inputs += 1
            if (not raw.startswith(b'{"event":"input",') or pp_inputs > frontiers
                    or corpus[1:end-start+1] != match[1] or corpus[end-start+1] not in (44, 93)):
                raise ValueError("Benchmark input differs from retained physical corpus")
            raw = raw[:start] + b"@" + str(end-start).encode("ascii") + b"@" + raw[end:]
        elif raw.startswith(b'{"event":"input",'):
            raise ValueError("Missing physical input witness")
        if raw.startswith(b'{"event":"complete",'):
            complete = json.loads(raw) == {"event": "complete", "exit_code": 0}
        retained += len(raw)
        if retained > MAX_RECEIPT:
            raise ValueError("Benchmark receipt exceeds its allowance")
        destination.write(raw)
        destination.flush()
    if pp_inputs != frontiers or not complete:
        raise ValueError("Incomplete benchmark stream")
    return {"raw_sha256": digest.hexdigest(), "input_records": pp_inputs, "bytes": retained}
