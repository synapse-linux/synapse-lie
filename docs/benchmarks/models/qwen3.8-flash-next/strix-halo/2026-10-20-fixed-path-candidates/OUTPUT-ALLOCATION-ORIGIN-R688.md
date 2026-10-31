<!-- SPDX-License-Identifier: MIT -->

Follow-up [R690](OUTPUT-MODEL-LOANS-R690.md) now observes all72 actual
model payload tuples as `[0,0,0]` modulo256 in both native/private arms.
The aligned component envelope matches this model scope. R688's original
numbers and its then-missing runtime observation are retained below; no
hardware cause or new model rate follows from this metadata capture.

# R688: actual allocation-origin discriminator for the complete-tile output

Decision: **COMPONENT_ALLOCATION_ORIGIN_REVERSES_VARIANT_RANKING**. Normal R654 and the private model OFF decision
remain unchanged. R685's original-model PP regression remains the model
counterevidence; these are complete synthetic operator timings, not new PP/TG.

| Allocation case | Native ms/call | Complete-tile ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| guarded-a | 3.121952611 | 3.065520444 | -1.807592% | 11/12 |
| aligned-a | 2.112624422 | 2.117369439 | +0.224603% | 6/12 |
| aligned-b | 2.097018826 | 2.118999665 | +1.048195% | 1/12 |
| guarded-b | 3.183662839 | 3.082000467 | -3.193252% | 12/12 |

| Origin, two cases pooled | Native ms/call | Complete-tile ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| guarded | 3.152807725 | 3.073760456 | -2.507202% | 23/24 |
| aligned | 2.104821624 | 2.118184552 | +0.634872% | 7/24 |

Allocation cases run guarded/aligned/aligned/guarded. Each case retains both
kernel-first orders, two predeclared warmup pairs and twelve measured pairs;
all56 pairs and eight order strata are published. Each event contains48 calls
over three distinct banks, after equal500ms idle and192 conditioning calls.
These are repeated component graph executions, not independent model requests.
No sample removal, gain floor, context fitting or benchmark protocol change.

## Why this diagnostic exists

R683's complete-tile operator improves3.165927%, but R685 measures model
PP2048/TG128 through8K at1617.580→1614.767 tok/s. R685's target profile increases
7.155984ms; remaining35 calls also regress in all four chunks, not just the
first dispatch. Counts, full normalized prefill sequences and selected images
are verified. This diagnosis is not replaced by a synthetic speed prediction.

The old numerical fixture places16 guard elements before each payload. Its
actual captured graph pointers have W/X/Y residues32/32/64 modulo256. The
model source passes the SSM-output weight allocation and GDN/output buffers
without these fixture prefixes. At the R688 checkpoint the actual model
pointer residues had not been captured; R690 above now records them. hipMalloc
origin alone was not treated as a runtime pointer observation.

R686 changes only the device allocation view. It retains the original owned
base for release, requests255 extra bytes per allocation, and chooses the
interior view so each payload starts at a multiple of256. All original16-element
guards, 0/2/14-byte numerical weight phases, host generators, logical data,
oracle/archive code and timing loops remain exact. The two allocation-view
edits are reversible. No tensor repacking, new quantization, F16 narrowing,
K16-order change, kernel recompilation, retile or barrier change occurs.

All four sequences of84 complete output pairs are identical. Encoded source
and FP64 witness archives are identical across all four cases. The actual
32 graph loans verify their declared residue tuples; graph frames remain the
qualified twelve/native versus three/private arguments. Both exact loaded
images and function hashes match the saved R682/R683 object. The whole model
is not executing in this fixture; actual producers, values, stream cadence,
module working set and hardware cache transactions are separate questions.

Keep the private model path OFF. R690 closes the actual model pointer-origin
observation requested at this checkpoint. This fixture establishes a joint
W/X/Y-origin interaction; a hardware cause remains unmeasured. Do not add a
context cutoff.

## Verification and preserved pre-admission failure

R686 passes three CTests including ASan/UBSan/LSan allocation bounds and
composer tests:5120 valid views/eight sticky refusals per mode, plus three
composition-drift refusals. The exact numerical object is linked, not rebuilt.
R688 passes49 method controls,17 fresh-state controls,54 wrong-origin reader
controls and the actual preflight-block test. R687's stale third filename is
reproduced and rejected; both current preflight loops derive from component
binaries. Other ownership helper bodies remain intact.

R687 exited1 before admission after staging, with no GPU command or registry
event. Its original frozen files and strong failure are preserved; two external
checks verify unchanged registry/model and no owned process/KFD. There is no
R687 release receipt or claim. The R688 plan is a fresh scope pinned to the
still-current R685 release, not a restart after an observation timeout.

All four R688 fixture commands, both masked preflights, frozen reviewer and
original driver exit0. All336 complete pairs/5376 FP64 witnesses/12 graphs/
240 graph arguments pass, including native fallback rows. All
93 hashes, full saved-array CPU replay and two
independent external retirement scans pass. Full arrays remain remotely
retained, with their digests; build binaries and array archives are not in Git.
No model/task-quality, concurrency, HTTP, MTP or256K qualification is inferred.

Driver elapsed189.150s. Sampled sensor peaks:
`{"amdgpu/temp1_input": 72.0, "k10temp/temp1_input": 70.5}`. CPU bound100C. Strong/release match
the exact registry links; owned PID/start/groups absent, KFD empty, boot/model
metadata unchanged. External scans precede CPU replay; no later scan or waived
lock/port operation claimed. Waived leases=[]/ports=[]; no owned GPU job,
lease, waiter, reservation or future grant. No remote build/install/tuning,
model hash/conversion, foreign cleanup or deployment.

Numerical provenance is the existing independently pinned MIT Gufo projection
port at f783fedb9bea2ec7de941f6da4e02f4a4596b29e. New allocation/fixture glue
is first-party MIT. Existing licenses and arithmetic body are preserved.

Plan `958e8dbe848bc8ca01c4034d4cb17a573b80cbfec46e801dc00878f77a4a4396`.
Strong `f2621cb08689ac224815f9f52e33565e4f7c5fcc4a5d8d854712702bcbb80214`.
Release `2397f241a71f88af89bfc4671802e8cc1876793787eb2a93baa64264038a309a` at `2026-10-31T21:18:06.629943+00:00`.

[Every sample](OUTPUT-ALLOCATION-ORIGIN-R688-SAMPLES.csv).
[Every kernel-order stratum](OUTPUT-ALLOCATION-ORIGIN-R688-ORDERS.csv).
[R685 model result](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md).
[R683 isolated result](OUTPUT-FIXED-R683.md).
