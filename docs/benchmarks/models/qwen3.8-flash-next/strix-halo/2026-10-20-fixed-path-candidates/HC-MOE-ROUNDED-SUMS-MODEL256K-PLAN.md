<!-- SPDX-License-Identifier: MIT -->
# Shared fixed-width HC model comparison through 256K — R416

Frozen plan `5d209cc3ea39291816eabd281308d2cb09a359d9323ef9e859ca0b395914becc`, source `78ba0bc4e175c4667744f6fb0d473f1ee4d09561`.
This records a prepared comparison, not GPU admission or a performance result.
R406 remains selected pending actual model launch, full-output and throughput review.

The R406 normal control and R415 shared normal candidate differ only in the
qualified HC function selected by the existing typed HIP entry. All 23 parent
HC functions, 34 other GPU images, C17 selection guards and composed executor
remain identical. The new function is byte/metadata identical to the R414
qualified component. No HC or indexer environment override is set in either
arm. Existing early IQ2/native-late selection and indexer carry from8K remain
identical. Decode, MTP and unsupported shapes retain their native routes.

Two full256K process warmups precede four full256K ABBA walks. C1 AR/noMTP,
PP2048/chunk2048/TG128 at all128 physical frontiers; capacity262273/YaRN2;
RAM0/liveOFF/SSD0 and the existing temporary-checkpoint protocol are unchanged.
Capture/restore are outside suffix PP/TG and retained in total/counters.
Six separate8K/16K/256K TG1 traces check actual launches and are excluded from
throughput. All774 frontiers and768 complete output vectors are reviewed,
including512 measured frontiers. No previous timing sample is reused.

The trace oracle requires46 actual native/fixed HC calls per prefill chunk,
complete loaded HC images, unchanged other normalized counts/geometry and
no new prefill kernel in decode. Both capture role files in each arm bind
that arm's single HC module; they are not two distinct modules. Full output
vectors are compared against the hash-bound R407 selected-reference witness
and fresh control. This checks retained-route parity, not original-F32 or
task quality. Complete signed HC/other-kernel/overlap/gap/span ledgers and all
warm/slow samples are retained. No fitted context cutoff or small-gain veto.

CPU checks pass: 232 receiver/reviewer refusal cases,
39 separate trace refusal cases, three hash-bound
saved model profiles, full14-file archive roundtrip, both masked executable
identities and unchanged21 ownership functions. Local CPU peak94.875C under98C.
Fresh read-only R414 closure/registry/KFD/model-stat/storage/resource/thermal
checks pass and repeat before stage. The current source/binaries are pinned.

Profile commands are bounded300s/900s; full walks1500s; whole window13000s,
CPU100C. Collection, frozen CPU review, owned process/group retirement, strong
closure, release and two independent external scans remain required.
Leases=[]/owner-waived-five-fds; no waived-lock operation is claimed.
No new precision reduction, model hash/copy/mutation, remote build/install,
tuning, foreign cleanup, MTP resumption, service deployment or future grant.

Control captured binary `a350d79d28ceef52f7f5f67ac17c0be5a5466511b15382ce65c203e1461c9542`.
Candidate captured binary `f8e4d7c58ea389d045043f337ce7a9984a923281388f179c71d5f16357ec2c39`.
R414 strong `a662d754bfb44d30b93997df85a9c938f547c131ffa3cd0d93ba6740ffb1c97f`;
release `67d902462a8f6d13d50628c287cde6d99bd9269bddf755c6faac37a7f4fc82a9`.

[Exact receipt](../../../../../development/validation/qwen-hc-moe-rounded-sums-model256k-plan-2026-10-26.json).
