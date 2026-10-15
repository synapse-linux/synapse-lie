<!-- SPDX-License-Identifier: MIT -->
# GLM53 integration with the canonical C17 core

The October 14 integration brings GLM source
`153f6bafef0e39b92c91b783b20a23af2a022d2e` onto `develop`
`60686141bbc9af2287b46dc83a7f72703efae45f` in
`feature/integrate-glm53-core`. The owner's CUDA corrections and the dirty Q2
reactive worktree are separate integrations. Neither is overwritten here.

## Product boundary

`LIE_GLM53_RUNTIME=ON` selects one link-time provider for both
`synapse-lie-bench` and `synapse-lie-server`. They link the same `lie_core`,
`lie_glm53_provider` and numerical session libraries. The current executor,
state, MTP, scheduling, input ownership, flow and metrics contracts are used.
Provider selection is exclusive with `LIE_GUFO_RUNTIME`.

The old `-S cmake/glm53 -DLIE_GLM53_BENCH=ON` entry now delegates to the root
build. It no longer builds `.deps/glm53-lie-bench-core`, patched frozen worker
sources or private executor headers. `ExistingBench.cmake` and historical
receipts remain as provenance for earlier binaries, not an active product path.

The GLM graph, loader and lifecycle are C17. Numerical ports use HIP/C++20.
No Gufo executor is linked; selected Gufo/Kyojin numerical code retains the
MIT licenses, source pins and file checks in [THIRD_PARTY_GLM](../THIRD_PARTY_GLM.md).
This merge does not remove the separate transitional Qwen adapter.

The October 15 behavior-preserving session split gives matrix routing,
single-token decode, batched prefill and MTP their own private C17 modules.
The shared executor source list is used by both product clients and by the
root/standalone host fixtures. Public contracts and the selected numerical
profile are unchanged. The [source checkpoint](development/validation/refactor-glm-session-split-2026-10-15.json)
records preserved function bodies and focused lifetime/graph checks;
original-model and delivery-end performance acceptance remain pending.

## Build and identity

Use prepared numerical source packages under `.deps`, or select their
read-only location with `LIE_GLM53_PORT_ROOT`. CMake still verifies every
pinned package against `config/glm53-*-port.json`. Use only independently
fetched upstream sources or this repository's recorded prepared packages.
The [historical port recipes](GLM53-LIE-BENCH.md) record their provenance.

The Qwen quant package can be reproduced from the independently fetched Gufo
pin with `python3 -B tools/prepare-glm53-qwen-kernels.py SOURCE_DIR` and checked
with `--verify`. The recipe applies two exact, first-party Q2 patches to the
upstream vector source before checking all 15 final file hashes. It does not
copy the retired worktree or require GPU access. The default HIP build, with
`LIE_GLM53_QWEN_MMQ=OFF`, builds the common bench and server; this is a build
and ABI check, not original-weight inference or qualification of the selected
Kyojin composition.

The October 14 source recovery also built the explicit
`KyojinCandidate.cmake` composition in `build/glm53-e-selected`, with GPU
visibility masked. The bench and server both report
`glm53-shared-core-cfg6cf90bec4ae8`. The selected Qwen quant, MMQ, routed,
dense and MHA packages and the Kyojin KDA package each pass their pinned
source checks. This establishes local source and link reproducibility. The
separate original-weight C1 and HTTP checks are recorded below.

Local, GPU-masked compilation of the saved experimental composition:

```sh
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  cmake -S . -B build/glm53 -G Ninja \
  -C cmake/glm53/KyojinCandidate.cmake \
  -DLIE_GLM53_RUNTIME=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  cmake --build build/glm53 --target synapse-lie-bench synapse-lie-server --parallel 1
```

`KyojinCandidate.cmake` is preserved byte for byte. It is an explicit
performance composition, not a quality-qualified default. Generic options
remain unchanged. Negative experiment sources and receipts are retained.

The source worktree audit found no staged, unstaged or untracked GLM changes,
no hidden index flags and no GLM stash. Ignored files in first-party source
directories are Python bytecode caches only. Other worktrees contain no
additional pending GLM source changes; the integration edits are isolated here.
The last eight-tile-only patch is already committed under `experiments/`.
Its object compilation is not an original-model result, so it remains an
unapplied experiment. Untracked build, run and dependency caches are not
imported. Already committed, pinned numerical source packages are retained.

Both products report `glm53-shared-core-cfg<digest>` in `--build-info`
(`--suite core --build-info` for the bench). The digest covers the sorted GLM
options and explicit HIP target in `build/glm53/glm53-profile.txt`; a caller's
`LIE_BUILD_ID` label is retained before the digest. This is configuration
identity, not a binary/source hash or hardware qualification. Save the binary
hash, source commit, compiler and input IDs with each future measurement.

## Supported and refused operations

| Area | Integrated contract |
| --- | --- |
| Execution | C1; completed synchronous prefill/AR calls through the common reactive worker. Async device readiness remains unsupported. |
| RoPE | Native only; non-native profiles are refused before model admission. |
| Sampling | Greedy, top-p 1, no penalties, bias, top-k, min-p or logprobs. Unsupported controls are refused. |
| Chat | One user message, Low reasoning, no forced reasoning budget. Empty copied tool/detail arrays are accepted by their counts. Actual tool/history requests are refused. |
| EOS | AR supports stop and explicit ignore. Stop records the selected terminal ID; ignore consumes and emits it. No EOS masking is introduced. |
| Prefill | A sequence may choose a smaller chunk than reserved capacity before its first token. Cumulative prefix and chunk checks remain in force. |
| MTP | Requires the build option, batched target path and explicit embedded predictor admission. MTP EOS-ignore and terminal-ID observation remain unsupported. |
| Optional capabilities | Vision, steering, prefix-state transfer and forced reasoning close refuse explicitly. Catalog state-layout checks do not establish live cache support. |
| Metrics | Bench and server use the same core ledger. GLM attention dispatch reports `supported=false`, not measured zero kernel counts. |

The common server defaults are still Qwen-oriented. For GLM use an explicit
model ID, C1, native RoPE, `--kv-cache-ram-mb 0`, no disk cache and no reasoning
budget. Chat requests must explicitly select `reasoning_effort: "low"`;
the generic XHigh default is refused instead of silently rendered as Low.
Tools, multi-message chat and a complete GLM OpenAI quality gate remain open.
The raw-token core bench does not render a chat template.

## Verification and limits

The original source integration used local GPU-masked checks only. The later
phase-E window below opened the original GLM Q2 model under the coordinated
five-FD barrier. Source comparison covers 74 GLM graph/numerical/profile files: only
the executor ABI bridge and capability stubs differ from the GLM source head.
The root and compatibility build entries produce the same profile digest and
neither references the frozen benchmark core.

Host fixtures cover ABI ownership, poisoning/cancellation, empty chat arrays,
stop tokens, unsupported settings, chunk limits, model-state binding and the
canonical worker's raw-token and Low-chat paths. The literal mock numerical
outputs are not a CPU model forward. Boundary tests were updated for the
existing 4096-row planners and schema-ready catalog flags. MTP trace tests
run only when MTP is compiled; they are exercised by the selected host profile.

The [validation receipt](development/validation/glm53-core-integration-2026-10-14.json)
records actual commands, failures, sanitizer results and binary identities.
The default host suite has three independently reproduced `develop` failures:
two steering peer-batch expectations and the prefill HTTP Prometheus parser.
They remain open and are not represented as a green full suite. Two Qwen
source-package checks skip because their prepared package is absent here.

The [phase-E functional receipt](development/validation/glm53-phase-e-integrated-2026-10-14.json)
records the selected common bench/server build on original GLM Q2 weights:
one C1 raw-ID 16K request, one bounded OpenAI Chat HTTP request, independent
review exit 0 and strong five-FD closure. Both products have the same build
identity; the HTTP request returned assistant `READY` and stop. The raw-ID
and Chat inputs differ, so their output IDs are not compared. This is a
functional provider witness, not a matched performance result, a broad
quality gate or qualification of unsupported capabilities. The selected
profile remains explicit and opt-in. The phase-wide performance checkpoint
waits for the remaining phase-E work, including the CUDA owner's separate
integration. Prior frozen-core measurements do not qualify this build.

## Follow-up source work

1. Move model defaults and supported capabilities into one descriptor consumed
   by bench and server. Remove the remaining Qwen-specific implicit defaults.
2. Centralize numerical dispatch by phase, original tensor type, geometry and
   workspace contract. Require an observed dispatch receipt for each new switch.
3. Port GLM chat/tool history and cache state into shared C modules, keeping
   model-specific tensor/state bindings explicit. Do not duplicate the worker.
4. Fold the separate Q2 reactive changes and the owner's corrected CUDA branch
   through the same contracts. This GLM merge does not certify those branches.
