# Qwen3.8 Spark merge handoff

Source: `feature/qwen38-antirez-dgxspark`; target: `develop`.
Development is paused at owner request until merge completion.

The branch retains the Spark/DS4 CUDA imports, shared core/bench integration,
fixed-continuation scoring, reactive cohort I/O fix, performance/quality evidence,
and Q4 primitives plus common-dispatch/resource integration. See the existing
SP01–SP18 roadmap in docs/DGX-SPARK.md and checkpoint in docs/PROGRESS.md.

Validation: eight focused CPU tests pass in normal and ASan/UBSan builds;
LSan disabled. New Q4 CUDA kernels are not yet CUDA-built or GPU-qualified and
the loader still refuses Q4 heads. HC-Q8 remains default-off. No new speed claim.

## Integration conflicts

Probe target: 606d78996e6638e5f45b489cab25cddef5aeddcc.
The first probe used source a9149d643477956afff8d675124245d9e5083f69;
merge-tree-final.txt records the probe including the final code checkpoint.
Both probes leave all branch refs and working trees untouched.

Resolve each side semantically: preserve develop core/HTTP/metrics contracts
and this branch's CUDA executor, shared bench bindings and GGUF tensor support.
Do not resolve entire files by blindly choosing ours/theirs. Reconcile CMake
targets and tests, then rebuild affected core/server/bench and run focused
contract/lifecycle tests. GPU validation requires its normal ownership protocol;
.156 remains frozen. This handoff is not a clean-merge or integration-test claim.

Conflicted files from the initial probe:

- `CMakeLists.txt`
- `README.md`
- `docs/BACKEND.md`
- `docs/PROGRESS.md`
- `include/lie/core.h`
- `include/lie/gguf.h`
- `src/core_input.c`
- `src/gguf.c`
- `src/models/qwen_chat.c`
- `src/monitor.c`
- `src/prometheus.c`
- `src/server.c`
- `src/worker.c`
- `tests/bench_executor.c`
- `tests/test_executor_abi.c`
- `tests/test_prometheus.c`
- `tools/core-bench.c`
