<!-- SPDX-License-Identifier: MIT -->
# Q4 prefill and the next AR decision

G01.B, ECO-P0-02/05. Keep the [faster prefill](../README.md) available
for qualification while leaving decode selection independent. Test
whether a change to the fifth 2,048-token block can still alter the
first choice at 12K after restoring the 10K snapshot. No token from
the free 10K generation is fed into that 12K prompt.

## One block at a time

All four cases use the same Q4 weights, greedy sampling, physical
prompt, capacity 262,273 and YaRN2. At 12K the next physical corpus ID
is 11. The margin below is the logit for ID 11 minus that for 1789.
A third ID can win even when the margin is positive.

| Extended blocks | First ID | Second ID | Margin | Probability of ID 11 |
| --- | ---: | ---: | ---: | ---: |
| Neither | 11 | 198 | +0.20457 | 2.959% |
| Fifth only | 198 | 11 | +0.03799 | 2.552% |
| Sixth only | 198 | 11 | +0.09649 | 2.855% |
| Both | 1789 | 11 | −0.01128 | 2.657% |

With the sixth block fixed to the default path, switching only the
fifth shifts the margin by −0.16658. With the fifth fixed to default,
switching only the sixth shifts it by −0.10808. The combined shift is
−0.21585. The effects interact. Returning to the original path for
the last block does not reproduce the original decision. Even with
identical decode kernels, a changed prompt state can alter the work
in free generation. This AR diagnostic cannot establish an MTP cost.

## Incremental AR controls

The six original-weight commands and the masked build check exited
zero. Four C1 runs used default, extended, extended, default order
with the two single-block controls in the middle. At each step the
core restores the previous prefix snapshot, processes 2,048 new IDs
and generates 128 tokens. The initial step starts cold. No prefix
cache, speculative decoding or replay. At every selected block the
observer counted 36 panel, 47 residual resume and 96 wide down
submissions on the host. Unselected blocks recorded zero of each.

The complete repeats match in all recorded scores, logit hashes,
dispatch and output IDs. All 5,120 IDs in the four long runs match
the earlier corresponding walks. At 10K the first three dense vector
hashes agree with the separate fresh 10K runs in both orders. The
first four frontiers agree across profiles. First choices can
agree even where subsequent choices differ.

| End of prompt | First changed offset from zero | Default → extended | Changed IDs of 128 | Next corpus ID | Change in next-ID negative log likelihood, nats |
| --- | ---: | --- | ---: | ---: | ---: |
| 10K | 2 | 11 → 1789 | 126 | 378 | +0.02265 |
| 12K | 0 | 11 → 1789 | 104 | 11 | +0.10764 |
| 14K | 6 | 11 → 248068 | 122 | 2022 | +0.10164 |
| 16K | 4 | 11 → 248046 | 114 | 213683 | +0.00591 |
| 18K | 1 | 1789 → 11 | 126 | 11266 | −0.08230 |
| 20K | 1 | 11 → 1789 | 125 | — | — |

The five observed next IDs have mean loss change +0.03111 nats
(extended minus default). These are correlated positions in one
corpus. The repeat in reverse order checks stability and supplies
no additional independent targets. Treat this as a warning for
quality qualification. A changed continuation alone cannot rank
the profiles. Keep the rapid prefill path selectable and keep its
decode controls unchanged. Before a default change, measure loss
on enough held-out continuations over diverse prompts and qualify
natural-stop outcomes on each path. For decode timing isolate work
on the same continuation and report free generation separately.

## Review failure and offline recovery

The submitted diagnostic and its original CPU review both retain
exit 1. The error arose in the review after all six GPU processes
had succeeded. The reviewer compared a maximum printed with
`%.9g` to a double-precision log normalizer. Seven of the 364 rows
printed a maximum slightly above the normalizer. For example,
34.5330811 represents the FP32 maximum 34.5330810546875, below
34.53308105756733. The corrected decoder reconstructs the exact
FP32 values, verifies their printed round trip and retains the
strict ordering test. A second check using C float conversion and
decimal arithmetic confirmed all seven cases. No scores were
clipped and no GPU run was repeated.

The separate [offline audit](choice_result.py) pins the original
plan, strong receipt and release, verifies the exact failure and
checks 6,656 decisions and 364 captured rows. Ordinary receipt
checks still reject this failed run. No throughput result or
production promotion follows from this instrumented run.

## Reproduce the checks

Use the integrated client from `170342c0c` and the [host witness](../route.c).
For a separate diagnostic link, compile that witness with
`-D__wrap_lie_qwen_q4_prefill_chunk_selected=observed_chunk`. Link
[choices.c](choices.c) in the same client with its existing eight
wrappers plus `--wrap=lie_core_create_prefill` and
`--wrap=lie_core_destroy`. Verify the unchanged HIP section with
`llvm-readelf`. The two isolation arms can only narrow the extended
prefill decision. They are private controls outside the installed CLI.
The [phase builder](choice_review.py) fixes the argument vectors,
order and environments. Performance measurements must omit this observer.

The observer rejects forced decisions, lost or incomplete scopes,
unexpected positions and sparse rows. It hashes each captured dense
logit vector and computes its normalization over 248,320 entries in
double precision. It checks all decision positions but records scores
only at offsets 0–6. Compare the first differing choice on an identical
history. After that point, count changed IDs without interpreting their
scores as a matched comparison. The first held-out ID is always from
the original corpus. The 20K prompt consumes the entire file.

Run the CPU fixture from the unified checkout with a C17 compiler and
OpenSSL development headers. It uses synthetic logits and no model.
The offline receipt replay needs both retained local copies, the earlier
reference evidence, the adjacent validation tree, LLVM readelf, NumPy
and Jinja2. Run with `set -e`.

```bash
r=tools/qualification/row-backing/residency/late/profile
cc -std=c17 -O1 -Wall -Wextra -Werror -pedantic -Iinclude -ffunction-sections \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  "$r/integrated/choices/test_choices.c" -Wl,--gc-sections -lcrypto -lm -o build/g01-choices-fixture
build/g01-choices-fixture
r=tools/qualification/row-backing/residency/late/profile
i=$r/integrated
v=../eco-p00-roadmap/docs/development/validation
export PYTHONPATH="$i/choices:$i/shared:$i:$r:$r/experts:tools/qualification/qwen-mtp-confidence${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest discover -s "$r"
python3 -B -m unittest discover -s "$i"
python3 -B -m unittest discover -s "$i/shared"
python3 -B -m unittest discover -s "$i/choices"
stage=evidence/g01-q4-choice-12k-20261217-r1
python3 -B "$i/choices/choice_result.py" evidence "$v" > "$stage/recheck.json"
cmp "$stage/recheck.json" "$v/g01-halo-q4-choices-2026-12-17.json"
```
