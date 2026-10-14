<!-- SPDX-License-Identifier: MIT -->
# GLM exact-ID frontier witness

The existing `synapse-lie-bench` executable has an opt-in `--suite glm-quality`
diagnostic. Its `--suite core` source, timing and report paths remain the
frozen benchmark. The new mode accepts the **same original physical-token JSON
array** as core, invokes the public LIE executor ABI, and saves the full F32
logit vector after prefill and after every emitted greedy decode token. It
reports no throughput and does not establish task quality by itself. The
first-party C17 entry wrapper keeps the frozen benchmark source and manifest
unchanged; `tools/analyze_glm53_quality.py` compares the resulting witnesses.
There is no executor ABI, scheduling or metrics-contract change.

For the fixed 16,384-token point, the input file is
`run/glm53-latent-prefill-perf-157-r2/payload/inputs/16384-physical-ids.json`
(SHA256 `86372469f5557622ac28e60b924a28611bdf40eddabae1b5a99b5a99de48a5cd`).
CPU-only preflight of both saved binaries reports 16,384 IDs and little-endian
physical-ID SHA256 `5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`.
The JSON-file and token-array hashes serve different purposes. The saved
control and candidate quality binaries are in `run/glm53-quality-r1/bench-ready/`
with SHA256 `13fa17df940fa0dde14b8976be468219f65646dea34c4a5439cc76cb4e081054`
and `4b80c11b1414a65354eca04cf1c29137f30461de45f8ebda061a73d759700e2f`.
Both use the same source and Release configuration except
`LIE_GLM53_ROUTED_FAST_SWIGLU=OFF/ON`. Previous frozen core benchmark binaries
remain retained separately.

After a fresh coordinated GPU admission, use the **same** model path and input
for both runs, then analyze only exit-0 complete witnesses. For example:

```sh
run/glm53-quality-r1/bench-ready/control --suite glm-quality \
  --model "$GLM_MODEL" --tokens-file "$FIXED_IDS" --context 32768 \
  --chunk 2048 --tg 128 --output "$CONTROL_JSONL" --logits-file "$CONTROL_BIN"
run/glm53-quality-r1/bench-ready/candidate --suite glm-quality \
  --model "$GLM_MODEL" --tokens-file "$FIXED_IDS" --context 32768 \
  --chunk 2048 --tg 128 --output "$CANDIDATE_JSONL" --logits-file "$CANDIDATE_BIN"
python3 tools/analyze_glm53_quality.py \
  --control-report "$CONTROL_JSONL" --control-logits "$CONTROL_BIN" \
  --candidate-report "$CANDIDATE_JSONL" --candidate-logits "$CANDIDATE_BIN" \
  --output "$COMPARISON_JSON"
```

The benchmark creates report and binary paths exclusively. Each JSONL
frontier contains the byte offset, count, SHA256, argmax and margin. A final
`run_complete` record is written only after the inference objects and binary
file close successfully; failed/incomplete runs are rejected by the analyzer.
The analyzer verifies binary hashes, offsets, counts, argmax and greedy output
IDs, then compares only frontiers with the same generated prefix. If output
IDs diverge, later logits are excluded because they are conditioned on
different tokens. It reports byte equality, maximum absolute/relative error
and RMSE, without inventing an acceptance threshold. For the recorded GLM
vocabulary of 154,880, the maximum 129-frontier binary is 79,918,080 bytes
(about 76.2 MiB) per arm; a stop token makes it smaller. The JSONL and F32
files are diagnostic artifacts, not an alternative PP/TG benchmark.

Offline checks: matched control/candidate builds exit 0; frozen core `--help`
is byte-identical; both saved binaries validate the fixed IDs without model
or GPU access; focused normal CTest passes 2/2 in each arm and ASan/UBSan CTest
passes 2/2 outside ptrace. The first synthetic comparison test incorrectly
encoded a non-greedy token, so its original CTest exit 8 is retained; the
corrected fixture passes. The mode then ran original antirez
GLM-5.3-Flash Q2 weights on `.157`, with the exact saved physical IDs, in
admitted window `glm53-kyojin-fast-swiglu-20261009-r2`. Both quality commands
exited 0, emitted 129 complete frontiers (prefill plus 128 decode) and passed
the analyzer's binary hash, offset, argmax and greedy-ID checks. The full
F32 files each have SHA256 recorded in
[the trial record](../config/glm53-kyojin-fast-swiglu-trial.json) and remain
in persistent local `run/glm53-kyojin-fast-swiglu-20261009-r2/evidence-remote/`
and the matching remote `run/` directory. Only their compact JSONL and
[comparison](../evidence/glm53-kyojin-fast-swiglu-20261009-r2/quality-comparison.json)
are tracked in Git.

The matched prefill frontier differs: control argmax ID 785, candidate 7984;
maximum absolute logit difference `1.8173866271972656`, RMSE
`0.36092390145050046`. The control argmax margin is `0.617279052734375`.
The output diverges at generated token zero, so 256 later frontiers are
excluded from cross-arm numerical comparison: they depend on different
generated prefixes. The independent canonical core run reproduced the same
first-token difference. This establishes a numerical change, not worse task
quality. The earlier interpretation that this alone was enough to reject the
candidate for quality preservation is withdrawn. Task-quality scoring and
recurrent-state comparison remain open; fast-exp remains default OFF.

The [2026-10-10 quality audit](GLM53-QUALITY-AUDIT.md) adds probability
distances and argmax margins to the analyzer and explicitly marks task quality
as unassessed. Only shared-history frontiers contribute; a greedy flip is not
an automatic rejection. The saved control is an equivalence reference, not an
independent task-quality oracle. Original comparison files remain unchanged.

An initial read-only `.155` reachability preflight was refused on SSH port22
after bypassing the local SSH configuration problem; it acquired no lease,
staged no file and started no GPU job.
[Exact preflight exits](../evidence/glm53-quality-155-preflight-r1.json).
