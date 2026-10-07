<!-- SPDX-License-Identifier: MIT -->
# GLM provider in the existing synapse-lie-bench

Use the existing `synapse-lie-bench`. The uncommitted GLM-specific benchmark
prototype is removed; none of its executions is GPU/performance evidence.
The [source receipt](../config/glm53-lie-bench-source.json) verifies all333 files
of the retained first-party LIE benchmark/core snapshot, including the original
`tools/lie-bench.c`, core/state suites, native reports and SVG/PNG plots.
The snapshot is copied read-only into a persistent project directory and its
sources remain unchanged. No Gufo executor or sibling DS4 artifact is linked.

The owned C17 `src/models/glm53/executor.c` implements the common executor ABI
over the original-weight GLM session. It supplies actual tokenization, original
raw token bytes, a checked single-user Low chat template, cumulative chunked
prefill, finite completed logits, greedy decode and cancellation. It validates
the entire new token range and retained prefix before mutation. Each emitted
decode token is fully consumed; original stop tokens emit nothing and preserve
the frontier. A numerical execution failure poisons the model; cancellation
suppresses completed results. Close refuses a model with a live sequence.

Only C1 is admitted. Unsupported batches, non-greedy controls, constrained
generation, tool/multi-message templates, MTP, vision and prefix-state transfer
are refused explicitly. The common C worker and reactive flow may use this
provider; no speed benefit is claimed from that connection. This composition
builds the benchmark, not a new HTTP server or complete OpenAI GLM provider.
The generic CLI's Qwen-era “thinking off” help does not change GLM's actual Low
template. Catalog `ar_ready=0` still describes catalog-only admission.

```sh
python tools/prepare-glm53-lie-bench.py EXISTING-QUALIFIED-LIE-SOURCE
cmake -S cmake/glm53 -B .deps/glm53-existing-bench \
  -DCMAKE_BUILD_TYPE=Release -DLIE_GLM53_HIP=ON -DLIE_GLM53_BENCH=ON \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DBUILD_TESTING=ON
cmake --build .deps/glm53-existing-bench -j2
ctest --test-dir .deps/glm53-existing-bench -R '^glm53_' --output-on-failure
```

Source preparation refuses an existing destination and accepts only the exact
retained first-party files. It is unnecessary when that snapshot already exists.
Build and host fixtures do not run a GPU. The five fixtures include real parser,
tokenizer and state contracts, a mock GPU lifetime fixture and an ABI control
fixture with literal mock logits. None executes a model on CPU.

Host C17 ASan/UBSan/LSan uses matching Clang C/HIP toolchains, leak detection on,
and `-DCMAKE_HIP_FLAGS_DEBUG='-g -O3'`. GPU device instructions are not sanitized:
gfx1151 device ASan is unsupported, and its initial rejected compile exit2 is
preserved. The earlier fully unoptimized GPU generation hit1200s, actual-15;
it is a timeout, not a sanitizer pass or demonstrated numerical failure.

An actual run requires [fresh coordination](COORDINATION.md). Performance stays
on .157; .155 is only for functional/correctness work. Existing core-suite syntax:

```sh
synapse-lie-bench --suite core --model ORIGINAL-GLM-Q2.gguf \
  --tokens-file VERIFIED-PHYSICAL-IDS.json --context 4096 --chunk 2048 \
  --users 1 --tg 128 --warmups 0 --repetitions 1 --kv-cache-ram-mb 0 \
  --output NEW-JSONL --graphs NEW-GRAPH-DIRECTORY
```

The physical IDs must come from real text rendered/tokenized by the checked GLM
template/tokenizer, with the text and ID hashes recorded. No synthetic token
padding, forced stop suppression or retry changes are added. For the baseline,
require exactly2048 physical prompt tokens and report actual confirmed output;
an early original stop cannot be described as TG128. The older direct-suite
prompt calibration allows a shortfall; it is not used to silently replace the
owner's exact2048 reference. Do not change or rerun qualified Q2/UD controls.

The existing bench records completed prefill/decode calls separately from
client wall/first-token latency. Session admission currently includes original
weight mapping/registration and scratch allocation; its persistent-state byte
estimate excludes HIP/allocator overhead. GLM has a sequential causal prefill
implementation at this stage, not Qwen's optimized batched prefill. A GLM rate
is a baseline for this model, not a gain relative to a different Qwen model.

Raw host evidence: `evidence/glm53-existing-bench-host-r1`. The separately
retained prototype host files do not qualify any model rate. Real GPU acceptance
and .157 performance are recorded separately when executed.
