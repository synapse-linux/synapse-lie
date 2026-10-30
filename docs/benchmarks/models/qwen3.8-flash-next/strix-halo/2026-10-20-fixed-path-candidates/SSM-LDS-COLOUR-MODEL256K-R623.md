<!-- SPDX-License-Identifier: MIT -->
# R623: full256K LDS-layout comparison in progress

Status at this checkpoint: **actual GPU admission verified;long workload live**.
No long-context throughput result or completed review is claimed. R622's
measured8K benefit remains separate;R584stays selected and MTP stays paused.

Latest verified checkpoint, **2026-10-30 17:24 UTC**: both diagnostic profiles,
both complete warmup walks and the first measured `control-a` walk exited0.
The running `candidate-a` walk had completed 11 of 128 context points, through
22,528 tokens. `candidate-b`, `control-b`, final review, closure and saved CPU
replay remain pending. These are completed-command exits and a progress
snapshot, not qualified long-context throughput.
[Exact read-only observation](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r623-ssm-lds-colour-model256k/frontier-observation-20261030T172412517225Z.json).

PlanSHA256:`be20deecbcd0e4e1045fcb34fb16d8e6b25745599dfd75e9bf92e72bb280ac4e`.
Run:`lie-ssm-lds-colour-model256k-20261030-r623`.
Remote admission:`2026-10-30T16:32:30.336987+00:00`,supervisor
`174759`/start`77909259`.
Local existing driver handle`48992`,childlauncher`1501476`/start`39939950`.
Poll this handle/scope;never restart after an observation timeout.

## Declared complete protocol

Same R622captured executable,path and GPUmodule OFF/ON;only
`LIE_DIAG_SSM_LDS_COLOUR` differs. No product or numerical rebuild. Original
Qwen Q2,physical token IDs,C1AR,noMTP,PP2048/chunk2048/TG128,RAM0/liveOFF/SSD0,
contextcapacity262273,yarn2,ignoreEOS and the existing restore/snapshot policy.
All128frontiers from2048to262144 in2048-token steps are required.

Two256K/TG1diagnostic profiles precede two full process warmup walks and four
full control/candidate/candidate/control walks. There are512measured,256warmup
and2diagnostic model frontiers. Complete output IDs are checked against the
hash-bound R612native-control reference;no historical timing is reused.
No minimum gain floor,sample exclusion or fitted context cutoff.

206CPU method refusals,24unchanged owned helpers and21fresh-state controls
pass. This proves the method/refusals,not original-weight GPU performance.
R622's20normal/sanitizer caller tests and148hash/exact saved CPU replay are
verified prerequisites and are not rerun as a new implementation.

Whole12000s,profile900s/modelcommand1500s/review300s,CPU100C,stop firstfailure.
Keeper owns collection/hash/independent review,group retirement,strong closure
and release,then external scans and exact saved CPU replay. Owner-waived
leases=[],ports=[];no waived check claimed. No remote build/install,tuning,
model payload hash,conversion,foreign cleanup or future grant.

The [machine-readable method/admission record](../../../../../development/validation/qwen-ssm-lds-colour-model256k-method-2026-10-30.json)
links the actual observation. All128context means and all768unprofiled samples
are to be published after terminal review/closure;none is inferred from the
short8K result or from an incomplete trace.
