<!-- SPDX-License-Identifier: MIT -->
# Prospective automatic encoded-row admission by capacity

R279 implements the next existing R02.scope4 candidate in the shared C17 model
owner. Source, CPU contracts and actual bench/server link selection are
qualified. Original-model selection, speed and normal admission remain open.
No GPU/model payload is accessed by this block; normal R223 stays selected.

## Selection and resource boundary

The candidate accepts exactly context capacity131201:128Kphysical prompt,
TG128and one guard token. This is one prospective qualified geometry, not an
assertion about every capacity below128K. The existing target/profile/resource
checks remain:gfx1151,original16-head metadata,BF16/160rows,buffered32readers,
three requests,5MiBencoded payload and64MiBreader ownership limit. The row cut
is still derived from the actual order boundary160000374,not half the padded
table. No numerical value/precision,cache capacity,I/O mode,thread/lock/clock,
model forward or request grouping changes.

Within the private capacity-profile build, an absent diagnostic override
enables the supported policy automatically. Explicit0disables it; explicit1
cannot enable another capacity/resource/target. Only complete2048-token C1
prefill chunks ending10K..128Kare eligible. AR,MTP,vision,other widths/multiple
registered sequences,unknown metadata and small-unique-row requests stay
native. Selection occurs once before any reader work/sequence/ticket; every
request still copies its immutable hint and lifetime/scope witnesses.

A262273capacity therefore starts and remains native across its entire
2K..256Khistory, including early frontiers. This differs from changing only
the active-frontier cutoff, which R275/R277show did not qualify later history.
No benchmark,HTTP route or caller identity is inspected. Both real clients use
the existing provider binding into the same C17constructor/chooser.

This compile profile is prospective and private. It is not enabled in the
normal product. The old opt-in262273diagnostic profile remains available with
its exact mode semantics and identical compiled policy object.

## Actual validation

-25legacy owner,27new capacity owner and11reader/stage cases pass normally;
  the same63pass with ASan/UBSan/LSan,detect_leaks1,outside ptrace,no suppressions.
-The shared fixture verifies actual automatic NULL-mode admission,explicit
  disable/invalid-mode destination preservation,all128chooser frontiers,
  resource/metadata/target refusals,unsupported capacities even under1,
  actual larger-capacity native publication,exact row bits/output guards,
  scope copies,lookahead,restore,cancellation and I/O failure.
-The smaller owner rejects a full chunk/lookahead beyond its capacity while
  preserving the accepted parent; it does not invent a native out-of-bounds
  request. The duplicate-small-unique path preserves its existing refusal.
-Both existing compile profiles,diagnostic flag0and1without the new capacity
  flag,produce complete policy objects identical before/after at-O2.
-Actual real bench/server ELF calls traverse provider preparation configuration,
  C17builder/scoped submit/chooser/stage/reader. Their selected builder has
  capacity immediate131201. Only one C17policy archive member changes; numerical
  archives and the complete HIP fatbin remain unchanged. C++ is not recompiled.
-The candidate server reuses all35current qualified HTTP/server objects. The
  receive-deadline correction and accepted automatic KV-RAM parser remain;
  neither is replaced by an older server link. Masked bench build-info/server
  help pass. These are link/contract checks, not original-model serving.

The two clients also link separate qualification products using unchanged
retirement-only reports and post-main native-image observation. There is no
new hot/phase/numerical instrumentation. Those existing observer objects are
reused byte-for-byte; actual original-model selection still needs verification.
All retained link inputs remain unchanged. Local qualification/link/observer
peaks93/86.375/85C under98C,GPUmasked,nice10,at most two compiler jobs.

## Products and remaining admission

Bare prospective bench SHA256
`5842acd2fcf7bf4b7617ce1759312b1723970b2e54c2f9e6cda3666b8c8163fc`;
server `e51771ed6ecfa858d07be3dedb1bc2e1b0c08225b98f93f0f0c0e916c51b3f76`.
Qualification bench
`9b966ca6af0de2297569078c897f4d0d13d14bf2fa7ec72b9861889968a0549d`;
qualification server
`ae09e1961b9b8c00ac6c992f4a08ae7f20351525179af9444fe12f7245b6f179`.
All retain numerical module
`dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`.

Remaining inside existing R02.scope4:

-Verify automatic original-model selection with the candidate override absent,
  actual cold policy counts,physical/native output vectors and loaded images.
-Qualify the changed capacity/resource regime prospectively with canonical
  corpus-walk-core C1AR,PP2048/chunk2048/TG128through128K,all64frontiers,
  declared process warmups and ordinaryAR/preparation/memory costs.
-Compare against the retained normal product,including first-cold and
  unsupported/out-of-envelope behavior,before enabling a normal default.
-Continue the large-capacity read-service investigation and full256K/
  broader16-family optimization objective. A capacity fallback is not a fix
  for initial cold service or proof of a physical-bandwidth ceiling.

No new GPUwindow is frozen/admitted,model quality or speed is claimed,or
normal default changed. MTP optimization remains paused. No merge,push,
deployment,remote build,installation,tuning,model conversion/hash or foreign
cleanup occurs. [Exact sources,126tests,object neutrality,link calls and input hashes](../../../../../development/validation/qwen-context-envelope-owner-2026-10-23.json).
[R277actual diagnostic and limitations](ROW-CONTEXT-READINESS-MODEL256K-RESULT.md).
