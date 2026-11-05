<!-- SPDX-License-Identifier: MIT -->
# R718: automatic attention builds pass; throughput benchmark remains open

Subsequent [R720 actual-model qualification](ATTENTION-TAGGED-NORMAL-MODEL256K-R720-PLAN.md)
passes both256K profile cases,including automatic early/late dispatch and the
selected native/tagged whole images. Unprofiled warmups/ABBA/final PP/TG remain
pending. The R718 table below describes the earlier CPU/build scope itself.

Status checked on 2026-11-05. The shared normal bench/server/captured build and
independent static review now pass. This is CPU/build evidence, not a new GPU
or throughput result. R715 is the latest completed original-model comparison;
normal R654 remains selected and MTP optimization stays paused.

| Check | Actual result | Evidence boundary |
|---|---|---|
| Shared C17 automatic submission, diagnostic compatibility and legacy attention recipes | 19 focused CTests pass, including normal and ASan/UBSan cases; all 12 current source hashes match | Host contracts, not GPU numerics |
| Bounded masked-build transport/extraction/lifecycle helpers | CPU checks pass; 48 invalid mutations refused; 18 retained helper bodies match | Method checks, not kernel speed |
| Public normal build | Build and independent review exit0; bench, server and captured frontend link; masked build-info/help pass | GPU is masked; no model forward |
| Actual binary contents | Both qualified function bodies and full metadata exact; all 37 native images preserved, 38 images per frontend; automatic C17 symbol present and diagnostic environment switch absent | Static selection and module identity, not actual GPU dispatch |
| Collection and retirement | 1,246 collected hashes verify; two external scans empty, KFD empty, model metadata unchanged, registry release matches | Build window released; no reservation or future grant |
| Actual automatic default GPU dispatch | Not run | Requires the original-model qualification window |
| Original-Q2 PP/TG using this automatic artifact | Not run | No R718 throughput or task-quality claim |

Successful run `lie-attention-tagged-normal-build-20261105-r718-r2`, plan
`b1b777c977ec7561a7d9ab3babf0fb29136b63d6d893b6ada38de3c3a07da8a9`.
The foreground driver exits0 after39.818s. Only one numerical HIP translation
unit is compiled; existing native numerical objects are not recompiled.
Both complete qualified function bodies and their full AMDGPU metadata match
the earlier qualified attention object. All three frontends share one exact
fatbin; all other native archive members remain unchanged.

Strong `81e2acb2ac56cec047f225a372447902a9d64edfcf033d98e21271ac00aca1e7`;
release `b756d0f9dfb23f206dc65dd71b391ee5d4e7ef2780ee4dddf8d0bb3d13664623`
at2026-11-05T07:23:53Z. Owner-waived leases and ports remain empty; no lock
reacquisition or port-scan claim. No deployment, model payload access,
installation or host tuning occurs.

Earlier failures are retained. The first transport exits127 because POSIX
quoting encountered the remote fish shell; a subsequent read-only connection
times out. Once connectivity returns, the first admitted build attempt exits1
before compilation because its package lacks required test/reference files.
Its strong/release and two external checks pass while the workload remains
failed. The corrected, independently named r2 scope includes all10,557 frozen
inputs; the reviewer rehashes them after building. No failed attempt is
retroactively marked successful.

[Retained validation identities](../../../../../development/validation/qwen-attention-tagged-normal-preparation-r718-2026-11-05.json)
bind the current source, build, independent review, binaries and release.
Exact commands, failures and collected records are under
`evidence/q2-ar-prefill-recovery-20261019/r718-attention-tagged-normal-preparation/`.

Remaining: verify actual automatic shared-core GPU dispatch, then run the
canonical original-Q2 C1 AR corpus-walk comparison with PP2048/chunk2048/TG128,
unchanged physical IDs/cache policy, full warmups and both order strata.
Publish every measured context and negative cell before selecting the artifact.

[R715's completed model comparison](ATTENTION-QK-TAGGED-MODEL256K-R715.md)
reports aggregate PP+0.181577%, retaining the8K PP-0.092580% cell. It does not
validate this newly linked default artifact. [R716/R717 HC-up preparation](HC-UP-SUBWAVE-QUALIFIER-R717.md)
still lacks GPU numerical, graph and operator timing tests; passing CPU reader
tests are not those measurements.
