# Synapse LIE development

The parent Synapse workspace policy applies. First-party source is MIT; keep
SPDX markers. Use Git Flow (`feature/*` from `develop`); no implicit publication.

Read [the roadmap and restart record](docs/development/ROADMAP.md) before
starting or resuming a milestone. Each goal activates only on owner instruction.

- Own this repository only. DS4 is owned by the other agent. No changes to its
  source, build, service, cache, profiles, model files or qualified evidence.
- Do not import project code/artifacts from the sibling CachyOS workspace.
  Official upstream Gufo source is fetched independently at the recorded pin.
  Read-only historical DS4 qualification data is reference evidence, not code.
- Target an autonomous LIE backend. An explicit opt-in in-process Gufo adapter
  is permitted for the initial working slice, then refactored against the other
  requirements and new developments. Do not call delegation reimplementation.
  Keep upstream types inside the adapter; LIE owns the contracts, reactive
  scheduling/resource policy and observability. `docs/BACKEND.md` defines the
  stages, replacement acceptance gates and eventual ownership of model/state.
- Core/network/scheduling/resource accounting/metrics and the eventual owned
  model executor are C17. C++/HIP is allowed inside the transitional engine and
  selected numerical ports, with provenance/licenses; no CPU model forward.
  The opt-in adapter is now HIP-linked and wired through the C worker/flow/HTTP
  path. CPU fixtures and no-model smoke are not original-weight inference,
  GPU fault qualification, memory fit or numerical/performance evidence.
- Investigate reactive scheduling inside pure inference as a separate measured
  hypothesis (docs/INFERENCE-REACTIVE.md). C1 PP/TG gains, concurrency gains and
  serving responsiveness are distinct; more callbacks/threads imply no speedup.
- No GPU run, heavyweight model hash, model conversion or remote GPU build until
  the coordinated ownership/lease protocol in `docs/COORDINATION.md` is satisfied.
  No foreign process termination, deployment, dependency installation or tuning.
- Keep CPU fixtures visibly separate from inference; never claim object
  compilation, health endpoints or an empty model list are real model serving.
- Run focused CTest and ASan/UBSan for changes to lifetimes, parsers or metrics.
  Tests use private ephemeral loopback ports and own only their child processes.
- Maintain README, `docs/PROGRESS.md`, ABI/state/metrics contracts and provenance.
  Preserve failures and actual command exit codes under local `evidence/`.
- CLI text is deterministic US English; data/protocols are locale-neutral.
  The web page is a development en_US fallback, not a localized release GUI.

## Qwen3.8 Antirez on DGX Spark — owner direction, 2026-10-12

These worktree-specific rules preserve the owner's implementation and
performance objective. They add no permission or inter-thread approval gate.

- The implementation reference is `feature/dgx-spark@89eb38d9`, including
  its pinned patched TensorFold path. Identify the path actually selected by
  the reference checkpoint: the qualified affine4/group32 path and optional
  ModelOpt/NVFP4/FP8 paths are distinct. A fast result from one is not evidence
  for another. Preserve provenance when adapting either.
- Reuse the reference algorithm and execution structure first: weight layout,
  vector loads, register fragments, MMA, staging, route grouping, split/reduce,
  phase dispatch and graph lifetime. Adapt the source-format decoder to real
  IQ2_XXS/Q2_K/Q8_0/F16/F32/BF16 tensors. Do not replace the whole algorithm
  merely because the encoding differs, or exclude a kernel for that reason.
- Original model files stay read-only. Lossless in-memory packing/reordering
  of codes and scales is allowed and should recover the reference's efficient
  layout where needed; budget it and preserve the original decoded values.
  Packing is not permission to requantize Q8 dense weights to Q2 or to claim
  that Q8-to-FP8 conversion is lossless.
- Every implementation item must name its reference file/function, candidate
  file/function, necessary format differences, and actual runtime caller.
  Present/imported, built, selected and measured are separate statuses.
  A byte-identical unused kernel does not close the item's runtime integration.
- Decide prefill and decode independently. Retain an accepted improvement in
  the phase where it helps; do not discard it because the other phase does not
  improve. The current W8A8 candidate is prefill-only. A changed prompt state
  or generated sequence can change MoE routing and observed decode time even
  with unchanged decode dispatch; do not label that an isolated kernel effect.
- An improvement with accepted correctness/quality, resource use and measured
  benefit becomes the automatic default for its supported phase/shapes. Avoid
  permanent user-facing switches for internal optimization choices. Diagnostic
  comparisons may retain overrides; do not select unqualified paths solely
  because they compile or contain Tensor Core instructions.
- The additional decode reference is the independently fetched MIT source
  `matrixfede/ds4@spark-top5-experts@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e`.
  Copy its applicable kernel execution structure and retain its license;
  adapt LIE's tensor/loan boundaries explicitly. Q2/Q4 encoding differences
  do not exclude shared Q8/F16 algorithms or adaptation of routed kernels.
  A changed floating-point reduction or greedy token sequence is a diagnostic,
  not by itself a rejection. Retain faster candidates for numerical and model
  quality assessment; require exact bits only where the contract requires them.
- Prioritize measured milliseconds in the critical path, especially routed
  experts and dense projections. Reuse retained profiles before running new
  ones. Label old-source profiles as historical; do not attribute them to the
  current binary. GPU scalar arithmetic still executes on the GPU; neither
  CUDA nor MMA instructions alone establish efficient execution.
- Batch coherent implementation work before validation. Run focused numerical
  and lifetime checks appropriate to the change, then one planned milestone
  comparison; do not repeat full-model benchmarks per file or for unchanged
  paths. Keep profiling runs separate from throughput measurements.
- Freeze comparison inputs and record build options, resolved dispatch, actual
  prompt/output counts, KV precision, MTP status, chunk, session count and
  timing definition. Kernel comparisons need fixed activations/routes; free
  generation with different tokens is only an end-to-end comparison.
- Owner clarification, 2026-10-13: gain comparisons must use exactly2048
  physical prompt tokens AND chunk2048, with the identical fixed prompt and
  output length in every arm/trial. Chunk2048 over an8K prompt is not the
  requested2K comparison. Retain prior8K evidence as historical; do not use it
  to claim the requested fixed2K gain. Numerical corner/shape fixtures remain
  separate from performance comparisons. The later owner instruction is to
  finish the implementation through SP18, preserving every intermediate phase,
  before the overall performance comparison. It supersedes the old condition
  that blocked SP18 implementation until the fixed2K speed target. Keep gain
  comparisons at fixed2K; the existing SP18 context/cohort scope stays intact.
  Do not repeat per-file model benchmarks while those integration gaps remain.
- The live `.156` deployment is frozen until a new explicit owner instruction.
  Development and authorized CUDA qualification use this worktree and `.158`.
- The owner requires chunk2048 for performance tests. Compare the complete
  active implementation with all compatible features enabled, including routed
  gate/up, down and shared Q8 together. Do not spend performance windows on
  smaller chunks or incomplete marginal variants unless the owner changes this
  instruction. Fixed-operand correctness checks precede the full-model run.
- Keep the C17 model/core/reactive owner shared by bench and future clients.
  CUDA numerical work stays on the GPU. More CPU threads, HTTP work, tokenizer
  work, MTP or vision are not substitutes for closing this C1 kernel gap; MTP
  and vision belong to the other fork unless the owner changes scope.
- The performance roadmap lives in `docs/DGX-SPARK.md`, with stable `SP01`–
  `SP18` identifiers. Update that existing checklist and `docs/PROGRESS.md`
  whenever an item closes; state its evidence. Do not renumber, silently add
  tasks, create a competing roadmap, or turn file/task counts into a claimed
  percentage of performance or algorithmic parity. New findings go into the
  matching item; propose any genuinely new scope explicitly.
- Report progress as closed implementation items, remaining concrete work,
  and separately measured PP/TG. The owner target remains approximately
  2,600 PP / 53 TG tok/s; the retained native AR reference is approximately
  2,597 PP / 32.2 TG at 8K. Do not silently lower the target or promise that
  matching an algorithm guarantees identical speed with different weights.
