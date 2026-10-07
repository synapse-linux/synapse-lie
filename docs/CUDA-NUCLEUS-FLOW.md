<!-- SPDX-License-Identifier: MIT -->
# Original nucleus flow through shared reactive completion

cuda_nucleus_flow.h ABI1 connects the actual shared C17 implementations of
frozen TensorFold nucleus_rows mass, unmapped one-rank shares, HOST draw and
whole-stream retry. It has no HTTP/client dependency. This advances source
conversion; main grouped/request selection and integrated GPU acceptance remain.

The original operation order is preserved:

1. Queue all ten original mass operations once, retaining scaled F64 logits
   and I64 mass. Queue count1024 shares through the HOST-width H2D.
2. Arm the existing completion on the existing queue. Observe without blocking;
   checked event readiness, not a notification/watchdog alone, permits
   retirement of that exact ticket and guard inspection.
3. Queue original I64 sum, packed cat and packet D2H. Reuse the same
   completion/event/queue with a fresh completion generation.
4. After checked retirement, prepare original HOST views and run the
   original fixed-point draw into owned staging storage.
5. If any row is uncovered, read completed HOST max(widths), retry the entire
   stream at that count and repeat both shares frontiers. Scaled/mass are
   reused; the mass prefix does not run again.
6. Expose READY only once every row is drawn. Take copies all picks atomically
   and returns the owner to IDLE, without accepted ModelState, grammar,
   request emission or client publication.

Both initial and whole-shard descriptors, consumed extents and compiled SDK
plans validate before the first mass submission, including whole-width top-k
and its original backup sort. Bounded HOST control/draw/pick storage is created
at admission. The owner creates no CUDA allocation, stream, event, worker or
timer and performs no hot allocation. Existing completion notice/watchdog file
descriptors are reused. The additive completion_stream getter checks creator/
current-device identity without adding a resource or changing public layouts.

The bridge is exclusively borrowed while a flow is active. Mass/shares/status
loans and immutable borrowed positions survive through take or checked fault
retirement. Dead GPU mass temporaries may be reused by shares on the ordered
queue; logits, scaled/mass and guard remain protected. HOST width/packet/value
roles cannot overlap queued mass roles, since HOST writes are outside GPU queue
order. Shortlist and whole-shard workspace reuse occurs across completed packet
frontiers. Metadata/result aliases, stale generations, wrong owner/device and
pending close are refused.

Submission/query/guard/draw failures retain the owner and queued loans. Abort
drains only this known borrowed queue and retires its ticket when the bridge
remains usable. Failed drain retains handles; a poisoned bridge is never reset
in flight. Close frees only owned HOST storage after checked retirement.
Normal operation has no stream-wide blocking synchronization; checked blocking
drain belongs to fault/cancellation retirement.

Three focused Debug and three ASan/UBSan/LeakSanitizer CTests pass outside
ptrace. The fixture links actual production C17 mass/shares/top-k/order/sort/
gather/cat/draw/completion code. Numerical and CUDA runtime endpoints are inert;
packet payloads are explicit synthetic readbacks. It checks 46 runtime/numerical
submission failure frontiers, SDK refusal before mass, suppressed notices/
watchdog/event readiness, corrupt packet/guard, failed drain, creator/device/
stale/alias ownership and zero hot allocation or extra event/stream/worker.
These are HOST controls, not real CUDA fault evidence.

tools/tensorfold-v061/check-nucleus-flow-host.py executes unchanged original
nucleus_rows/_draw/_stacked/one_rank and Sampling/_mix/uniform AST at pin
17c73e189f5e6a5304cda7ea37f086f9c49b4788. Mass endpoints carry only shape/dtype.
Shares is substituted at its GPU-producer boundary by explicit synthetic
packets; real NumPy evaluates its unchanged return expression. It matches
216 cohorts, 432 token/probability bit pairs, 90 whole-stream retries and
612 original completion frontiers, with one mass prefix per cohort.
Cases use rows1/2/3, widths8/1030/5001, top_p0.05/1/0.999/0.1, min_p0/0.9,
three seeds including UINT64_MAX, descending values and a tied last row.
Shares ledger/fixture extraction still matches360 original cohorts/3384
operations and21 NumPy bit/stride/alias cases. Existing65 numerical hashes
remain unchanged.

Actual failing strict fixture builds/linker configuration/patch refusal,
successful command exits and source-bound artifacts remain under persistent
evidence/nucleus-flow-dev-r1. No source/evidence is stored in /tmp.
[Source-bound receipt](benchmarks/2026-10-07/nucleus-flow/verification.json).
Raw TensorFold/PyTorch sources retain recorded provenance/licenses; no
numerical source or upstream pin changes.

The actual main sampler must still bind these components to collective logits,
BF16 greedy/group concatenation, F32 top-k/full-row groups, original
all-launch-before-group-read order and request sampling/output/verification.
Mapped-ID indexing, copy-index/single-engine branches, constructor warmup,
partial cut, remembered-prefix State/snapshot/restore and pending-State pressure
remain. Bench stays AR. No new CUDA compilation, tensor arithmetic, model/GPU
run, memory-fit, vendor equivalence or performance measurement occurs here.
Finish remaining functional implementation before current coherent SDK and
equal-input State/logit/token/stochastic/mixed/long/fault GPU qualification;
matched repeated performance follows algorithm acceptance. Vision remains
in its separate fork. Whole1:1 acceptance and a reliable completion percentage
remain unavailable until the complete branch inventory is closed.
