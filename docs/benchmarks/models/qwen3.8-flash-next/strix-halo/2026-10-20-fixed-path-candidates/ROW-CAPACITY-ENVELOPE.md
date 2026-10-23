<!-- SPDX-License-Identifier: MIT -->
# Prospective automatic encoded-row admission by capacity

Current attempt status, October24: R280 passed execution review and admission,
but its first warmup exited2 before model initialization because the supplied
262144-ID file exceeded capacity131201 minus TG128. All25 artifact hashes and
strong/release/external closure checks pass. No throughput result exists for
R280. The failure and all frozen inputs remain intact.

R282 plan `69fb6b87eacf85f01c4494067257517bb19d35d6d09da4f38f35abab2e54e6c4`
changes the staged input to the exact original first131072 IDs. All main/guard
physical prefixes and all executable stage inputs are unchanged. Actual saved
binary parser checks now cover this input/capacity combination with GPUs masked
and no model; the CPU reviewer and staging checks also pass. R282 was admitted
at2026-10-23T22:38:40.180792+00:00, supervisor43905/start19628813. It has now
completed all eight model processes and392frontiers, frozen review, unchanged
local replay,133hashes and external closure. Eligible10K..128K PP gains0.293%
with opposing pairs;128Kregresses0.380%in both pairs. Selection is verified,
but the policy does not restore historical throughput and stays private.
[Complete results, all samples and long-context dispatch audit](ROW-CAPACITY-ENVELOPE-MODEL128K.md).

R279 implements the next existing R02.scope4 candidate in the shared C17 model
owner. Source, CPU contracts and actual bench/server link selection are
qualified. R282 now verifies original-model selection and measures speed;
normal performance admission remains open.
The R279 CPU block accessed no GPU/model payload; normal R223 stays selected.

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

- [x] R282 verifies automatic original-model selection with no override,
  actual cold policy counts,physical/native output vectors and loaded images.
- [x] R282 measures the changed capacity regime with canonical C1AR,
  PP2048/chunk2048/TG128through128K,all64frontiers, process warmups and
  ordinaryAR/preparation costs; historical-capacity guards also complete.
- [ ] Resolve the retained timing regressions and first-cold/unsupported-path
  variability before any normal default. The completed comparison does not
  establish a stable non-regressing gain.
- [ ] Continue the large-capacity read-service investigation and full256K/
  broader16-family optimization objective. A capacity fallback is not a fix
  for initial cold service or proof of a physical-bandwidth ceiling.

R279 itself did not freeze/admit a GPUwindow,claim speed or change a normal
default. The historical R280method below is retained after its failed input
validation and complete closure; R282 above carries the corrected input.
MTP optimization remains paused. No merge,push,
deployment,remote build,installation,tuning,model conversion/hash or foreign
cleanup occurs. [Exact sources,126tests,object neutrality,link calls and input hashes](../../../../../development/validation/qwen-context-envelope-owner-2026-10-23.json).
[R277actual diagnostic and limitations](ROW-CONTEXT-READINESS-MODEL256K-RESULT.md).

## Retained normal reference and prospective original-model comparison

The hash-verified historical8Kand128Kwalks both allocated capacity262273.
Their matching first64output vectors therefore do not qualify the changed
131201capacity. The historical8Kguard must retain262273,not8193or8321.
[Exact original identities and artifact checks](../../../../../development/validation/qwen-context-envelope-reference-geometry-2026-10-23.json).

The normalR223link recipe now reproduces the entire retained ELF byte-for-byte,
SHA256 `87c4a1ac888a8002d14333abc3b198090e8c62d3e3a5b4c90370c726f9f8fd9e`.
Adding only the unchanged qualified post-main image observer produces normal
reference `0517c2075a0575d9cb1c8ab56bbf752deb949a65ba76d34f524046d1a991b7ce`.
No C17/C++/numerical object is recompiled. The reference has no private
retention API/report; that absence is explicit rather than fabricated zero
policy counters. Both clients expose their existing public core snapshots.
The candidate adds only its already-qualified cold retirement report; neither
side adds request/phase callbacks. Both numerical modules remain identical.

R280freezes six fresh walks at capacity131201:one normal and one candidate
full-process warmup,then control/candidate/candidate/control through all64
frontiers2K..128K. Candidate override is absent,so actual automatic selection
must be observed. The first fully validated retained-normal warmup supplies
the new-capacity output-equivalence reference; it is not a task-quality gate.
Two further8Kwalks preserve the historical262273capacity,check old output
vectors,and require the candidate to remain native from creation. These two
guards are not a replicated speed claim. All measured slow points remain.

Canonical shared-core corpus-walk,C1AR,PP2048/chunk2048/TG128,YARN2,RAM0,
liveOFF/SSD0and carried-prefix snapshots remain unchanged. The retrospective
128Kbenefit is not substituted for this prospective comparison. All43reviewer
negative controls,57scope/staging controls,real masked preflights,five CPU
keeper failure/disconnect modes and foreground-driver controls pass. Changed
geometry/counters in CPU parser fixtures are explicitly synthetic,not model
evidence. Original failed local gates remain in evidence. All bounds and live
ownership gates remain; leases=[],owner-waived-five-fds,no lockclaims.

Plan `c7254df7c7a0a67efab3bf4b64add5e3e5fd2651354db383389e87f664291de9`,
run `lie-q2-row-capacity-envelope-model128k-20261023-r280`.
Full command<=1500s,guard<=300s,whole<=10500s,CPU100C. Stop first failed
command/review/journal; strong owned closure,release and external verification
remain mandatory. Actual model selection/performance/default admission and
the broader256K/16-family/2300PP/37AR objective remain open.
[Frozen method, source and actual CPU exits](../../../../../development/validation/qwen-context-envelope-model128k-plan-2026-10-24.json).
