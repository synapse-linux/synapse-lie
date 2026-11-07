<!-- SPDX-License-Identifier: MIT -->
# R840: shared indexer word model build and actual target qualification

The masked target build,all30actual CTests and independent review pass.
The shared model now links into bench,server and the captured diagnostic client.
No GPU/model request or performance measurement is performed by this scope.

## Actual qualification

- Forty actual CPU contract compile units and30CTest executions,including
  normal,ASan/UBSan/LSan1,actual shared caller composition and provider recipe.
- Three main compile units:one C17mark policy,one common C++20executor and one
  HIP four-query scorer/dual enqueue translation unit. The R830word object is
  imported unchanged;all other numerical archive members remain exact.
- All61original strong executor ABI symbols are retained;the header and full
  three-edit source inverse are exact. The archive has56original members,two
  replaced members and two additions;all other members remain byte-identical.
- The compiled scorer is14980bytes with function SHA256
  `56f9347baaaa62fd3f2236d27edf74fa0d62b9b0155bc2f81366726787a161cf`. Every machine-function byte and
  kernel-descriptor bit except the relocated entry offset matches the selected
  four-query reference. Its complete new code-object SHA256 is
  `38976cf3922f7ff773f9a4ecbe8f9e7aed190bf16ad031ca9cfaa5f1942b9d14`. The old and new whole-image hashes
  differ;this report does not call the entire scorer image byte-identical.
- Each client contains exactly40complete images:the selected inventory with
  the four-query module replaced and the exact qualified word module added.
  Independent extraction repeats the complete-image check for all three clients.

| Client | Binary SHA256 |
| --- | --- |
| bench | `fffde4065c259a6567ac52efd8a61e56b6004c1d60e58262d394c9327b4147fe` |
| server | `6efe1e7ec0bfb0a917576e3a82dc5e1c6f11926a50a77bd38af0eafeecf00165` |
| captured | `2192f706fca1b8b5f86bec4de1008af3454cefb7b26638287d651173298a1c45` |

The native masked build-info/help preflights exit0. They are compilation/link
evidence,not model serving,inference,numerical GPU or performance evidence.
The pre-existing HcProjection size_t-to-uint32 narrowing warning is retained in
`compile-shared-executor.stderr`;its source is outside the three model edits.
No warning is disabled or numerical conversion introduced by this change.

## Closure and remaining model work

All7539artifact hashes verify after collection. Two independent external scans
find owned PID/start/groups absent and KFDempty;boot,model metadata and exact
registry/receipt links match. Observed CPU peak is71.375C
under100C. Owner-waived leases/ports stay empty;no waived check is claimed.
Driver/build/review/collector exit0;the keeper releases at2026-11-07T00:14:02.948883+00:00.
The initial read-only temperature-summary schema error is preserved separately;
this corrected publication checks the actual dictionary schema and changes no run.

Plan:`dc6a0c6adc427936c3145d998d3891a28e6e3cf480d2fab73c138443a7a7f04a`. Strong:`d74199aeada28f7456955e02520450b0b7e477bebb1122f99d7ebde0fd994758`.
Release:`32db5b2a443173e35b3cf95916a032ffe51f8ced5e18e3630a83465dc471960a`.
Evidence:`evidence/q2-ar-prefill-recovery-20261019/r840-indexer-word-model-build/verification.json`,
`analysis.json` and the collected original build/test/review/strong/release files.

- [x] Shared C17policy and common model caller CPU qualification,R839.
- [x] Actual30target CTests and full shared-model compile/link,R840.
- [x] Exact scorer machine-function/descriptor,retained ABI and full linked images.
- [ ] Actual original-model word dispatch at the final512queries ending at256K.
- [ ] Native short-context/captured/nonordinary fallback route diagnostics.
- [ ] Same-protocol warmup/ABBA PP2048/chunk2048/TG128 walk through256K.
- [ ] Default delivery if supported by model correctness/resource/performance data.

R838's isolated operator latency improvement at256K remains retained. No new
model PP/TG,quality or speedup is claimed. R757 remains the normal selected
artifact;MTP optimization remains paused. There is no active own workload,
reservation,restart or future grant. A next window requires fresh live gates.
