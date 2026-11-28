# SPDX-License-Identifier: MIT
"""Synthetic executor protocol/metric tests; never inference evidence."""
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

bench = str(Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory(prefix="lie-score-") as tmp:
    root = Path(tmp)
    ids = root / "tokens.ids"
    targets = [255, 0, 128, 254, 1, 2, 3, 255, 15]
    ids.write_text(" ".join(map(str, [7] * 2048 + targets)))
    def run(name, model=":fixture:", extra=()):
        output = root / (name + ".jsonl")
        p = subprocess.run([bench, "--suite", "score", "-m", model,
            "--prompt-ids", str(ids), "--output", str(output),
            "--pp", "2048", "--tg", str(len(targets)),
            "--ctx-alloc", "4096", *extra], capture_output=True, text=True)
        rows = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
        return p, rows, output
    for name, model in [("plain", ":fixture:"), ("eos", ":eos:")]:
        p, rows, output = run(name, model)
        assert p.returncode == 0, p.stderr
        assert rows[0]["synthetic"] is True
        scores = [r for r in rows if r["event"] == "token_score"]
        assert [r["expected_id"] for r in scores] == targets
        assert [r["position"] for r in scores] == list(range(2048, 2057))
        # Independent direct softmax oracle, invariant to the fixture's
        # position-dependent common offset. Forced IDs differ from argmax.
        z = sum(math.exp(k / 256) for k in range(256))
        expected = [math.log(z / math.exp(t / 256)) for t in targets]
        for actual, wanted in zip(scores, expected):
            assert actual["argmax_id"] == 255
            assert math.isclose(actual["nll"], wanted, abs_tol=1e-12)
            assert "full_logits_sha256" not in actual
        result = next(r for r in rows if r["event"] == "score")
        assert math.isclose(result["nll_sum"], sum(expected), abs_tol=1e-11)
        assert math.isclose(result["conditional_perplexity"], math.exp(sum(expected) / len(expected)), rel_tol=1e-12)
        assert result["argmax_hits"] == 2
        assert rows[-1] == {"event": "completion", "exit_code": 0}
        before = output.read_bytes()
        again, _, _ = run(name, model)
        assert again.returncode != 0 and output.read_bytes() == before
    p, rows, _ = run("frontier", extra=("--frontier-details",))
    assert p.returncode == 0, p.stderr
    scores = [r for r in rows if r["event"] == "token_score"]
    assert len(scores) == len(targets)
    for i, (actual, target) in enumerate(zip(scores, targets, strict=True)):
        logits = [i + k / 256 for k in range(256)]
        assert actual["full_logits_sha256"] == hashlib.sha256(struct.pack("=256f", *logits)).hexdigest()
        assert actual["argmax_id"] == 255 and actual["runner_up_id"] == 254
        assert actual["argmax_logit"] == logits[255]
        assert actual["runner_up_logit"] == logits[254]
        assert actual["expected_logit"] == logits[target]
    p, rows, _ = run("nan", ":nan:")
    assert p.returncode == 1 and not any(r["event"] == "score" for r in rows)
    assert rows[-1]["exit_code"] == 1
    for name, extra in [("capacity", ("--ctx-alloc", "2048")),
                        ("unknown", ("--concurrency", "2"))]:
        p, rows, _ = run(name, extra=extra)
        assert p.returncode == 2 and not rows
    ids.write_text("7 256")
    p, rows, _ = run("invalid")
    assert p.returncode == 1 and not any(r["event"] == "score" for r in rows)
print("score benchmark synthetic protocol and numerical oracle: PASS")
