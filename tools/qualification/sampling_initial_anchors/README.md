<!-- SPDX-License-Identifier: MIT -->
# Initial sampling anchors — optional diagnostic

The server can record the first target draw of each request. Supply
`--debug-sampling-dir PRIVATE-DIRECTORY` and choose one server option.

- `--debug-sampling-initial-only` writes the first-draw file. The core observes
  a decode batch when at least one selected job is making its first draw.
  It runs that entire batch in its original order, including continuing jobs.
- `--debug-sampling-initial-targets` writes the first-draw file alongside the
  configured sampling trace. Observation continues for subsequent draws.

Sampling diagnostics are off by default. The server operator controls both modes.

The current negative seed sentinel is resolved by the selected sampler with
`std::random_device`. A trace limited to selected terminal tokens can omit the
first draw and therefore its initial RNG word. The new private sidecar records
the first observed TARGET for each job, with its actual before/after RNG words,
configured seed, position, conditions and raw-bit fingerprints. It does not call
an RNG, copy complete logit/history rows, execute a command or repair output.

## Ownership and composition

Open under an existing owner-only directory FD. The writer creates an exclusive
0600 `sampling-initial-targets.jsonl`; it never overwrites an artifact or follows
a file symlink. All scratch/job entries are allocated before installation.
The optional copied `lie_core_sampling_observer` is called exactly once for
every source callback, including after an anchor sink failure. Its context must
outlive the wrapper. The wrapper unlocks its own gate before forwarding.

In combined mode the server supplies the trace observer as `forward`.
Standalone mode installs the anchor observer alone. Installation requires
an idle core. At shutdown, remove the observer or stop/join
the owner, take the real final core sampling snapshot, close the anchor wrapper,
then close the forwarded writer. **Check both actual close returns, producer
exit, original witnesses and the final SHA256 inventory.** No GPU admission or
original-model qualification is implied by building this diagnostic. A retained
owner blocks both writer closures; the forwarded context outlives the wrapper.

Source event gaps/caps, missing or late TARGETs, deferred/forced first TARGETs,
invalid metadata and writer I/O remain diagnostic failures. The numerical path
is still forwarded. An empty healthy sidecar qualifies no inference. A first
TARGET is usable as an initial request anchor only after binding its job,
unforced/nondeferred conditions and position to the original physical prompt.
Core operation success, constraints, model/KV state and the complete entropy
timeline require their separate evidence; these metadata alone do not prove
that reproducing the initial word reproduces generation.

## Private format and limits

The header declares `synapse-lie.sampling-initial-targets.v1`, mode and limits.
Each complete line contains one private first TARGET. No logit/history arrays,
model text or commands are written. FNV-1a fingerprints use canonical
little-endian raw 32-bit words, including NaN payloads and signed zero. They
are diagnostic fingerprints, **not cryptographic authentication**. Preserve
the immutable source/binary and artifact SHA256 bindings independently.

The default file bound is32MiB, with a64MiB absolute ceiling; at most65536jobs
and16777216source callbacks are supported after the R1180 rebuild. The actual
budget is recorded in the header; readers still enforce older4194304budgets.
A bounded open-addressed table retains
one first-target state per job through close. Serialized source coverage is
not final fsync/close: the reader always reports final-I/O/producer-exit and
physical-prompt checks as unverified. In particular, a successful pre-close
footer cannot hide a later fsync/close failure.

`sampling_initial_anchor_reader.py` exports counts and flags only. Its private
Python `read()` API returns IDs/RNG words for an explicitly bound diagnostic
consumer; never print those records. This is separate from the unchanged
selected-trace schema/reader and never synthesizes a full-trace footer.

## Focused checks

When packaging a Mini run, select both `sampling_initial_anchor_reader.py`
and `sampling_trace_reader.py` from the same `tools/qualification` checkout.
Run the import check on the plan’s actual input paths and hashes before
freezing or transferring the plan.

```sh
python3 -B tools/qualification/check_mini_first_draw_bundle.py path/to/plan.json
```

R1323 paired a current anchor reader with a trace reader that predated
`MAX_SOURCE_EVENTS`. Both files matched the frozen hashes, but importing
the staged pair failed. The preflight exercises that import in an isolated
directory. [Original and corrected reader checks](../../../docs/development/validation/mini-nginx-first-draw-r1323-2026-11-21.json).

`tests/sampling_initial_anchors` provides one focused CTest for the native
contract plus wire/privacy controls. Enable `LIE_SANITIZERS` for ASan/UBSan and
the platform's default LSan. If CMake/CTest are unavailable, directly compile
the same three C17 translation units and run
`tests/test_sampling_initial_anchors.py` with the resulting binary and a private
artifact directory; record the actual tool limitation and all process exits.
No sanitizer preload/suppression, GPU library or dependency install is needed.

Fixtures cover borrowed-input preservation, interleaved/parallel jobs, optional
forwarding, all file/source/job limits, I/O faults, first-target conditions,
privacy and validly reframed semantic refusals. A coupled fixture checks that
the existing selected trace and policy are byte-identical with and without
the wrapper. Those are synthetic HOST checks, not numerical invariance or
performance evidence on an actual model.

In R1323 the offline review matched the first draws to all three original
nginx requests and verified the writer’s final I/O receipt. The earlier
nginx turn that produced an empty reply had a different physical input.
