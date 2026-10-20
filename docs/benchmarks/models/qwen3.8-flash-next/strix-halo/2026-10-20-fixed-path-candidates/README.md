<!-- SPDX-License-Identifier: MIT -->
# Fixed-path prefill candidates — October20

Original antirez Qwen3.8-Flash-Next Q2, Strix Halo gfx1151, C1 AR.
Unmodified `synapse-lie-bench --suite corpus-walk-core`; physical context
2K/4K/6K/8K, PP2048/chunk2048/TG128, capacity262273/YaRN2, prefix-cache0.
The same temporary exact checkpoint and benchmark accounting as R88 are used;
checkpoint capture/restore is reported separately from owner PP/TG time.
No MTP or task-quality result is implied.

Each experiment has saved-reference, matched-control warm and candidate warm
walks before control/candidate/candidate/control. The four timed arms use the
same newly linked binary. Rates below aggregate two samples by total measured
tokens divided by total owner phase time; they are not medians of rates.
All28 original-model jobs in R94 have identical same-input output IDs.

## GDN eight-token delivery — R94

Only `LIE_QWEN_GDN_WINDOW8=0/1` differs. ELF SHA256
`8f1a29c137c6b96e6f1d7cae7088b976f332b93f80ce82a11d4f782214430ee7`.
The saved reference is R88 ELF `5c05ded8…35bcb`; it is a separate qualification
arm, not mixed into the timed control samples.

| Physical context | Window4 PP t/s | Window8 PP t/s | PP change | Window4 TG t/s | Window8 TG t/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 |1616.219|1615.539|-0.042%|28.053|28.004|
| 4096 |1522.758|1521.107|-0.108%|28.060|28.051|
| 6144 |1499.293|1501.065|+0.118%|28.066|28.057|
| 8192 |1483.358|1482.774|-0.039%|28.062|28.069|

Decision: keep window4 by default. The synthetic complete-state/output fixture
is exact and its component latency improves1.33%, but this original-model
comparison establishes no stable end-to-end benefit. Window8 remains an
internal diagnostic option; decode and snapshot fallbacks retain window4.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r94-gdn-model/`.
Frozen plan `0636aac9bcc4fbfa25fadb2813af5d13359c669163ee5904dec263fc2229b80f`.
All75 collected artifact hashes verify; independent review, owned closure,
release and external keeper checks pass. Source/ISA/numerical detail is in the
[implementation report](../../../../../development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md#implementation-follow-up-operand-delivery-and-adjacent-hc-handoff).

## HC adjacent norm/injection fusion — R96b

Only `LIE_QWEN_HC_NEXT_INJECT=0/1` differs in the matched arms;
`LIE_QWEN_GDN_WINDOW8=0` in both. ELF SHA256
`910513cb1fda2c47cb8bec794f74638b69cf413eb6a3437fdda004ef23c05e5d`.
The saved R88 reference again supplies a separate output-identity gate.
All28 model jobs and the independent CPU reviewer pass; all75 collected
artifact hashes and external owned-release checks pass.

| Physical context | Control PP t/s | Fused PP t/s | PP change | Control TG t/s | Fused TG t/s | TG change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|2048|1613.014|1634.322|+1.321%|28.048|28.048|-0.001%|
|4096|1522.708|1537.162|+0.949%|28.064|28.053|-0.039%|
|6144|1499.469|1512.368|+0.860%|28.083|28.058|-0.089%|
|8192|1480.922|1494.710|+0.931%|28.078|28.040|-0.135%|

Both candidate PP samples exceed both control samples at every frontier.
This preliminary comparison supports testing the prefill candidate further;
its general promotion was subsequently rejected by R99 below. Decode has unchanged device
arithmetic/dispatch; its observed guard variations are reported, not called a
decode improvement or a proven causal regression. The final host selector is
also confined to the eligible prefill branch.

The synthetic complete-chain latency reduction20.95% is not the whole-model
PP gain. Its104 complete-array comparisons include residual, normalized F32,
F16 publication, next partials and in-place continuation, with104 negative
controls. R93c verifies17 artifacts locally and the1.75GB compressed raw-array
artifact remotely, including a fresh full-array CPU replay with GPU visibility
masked. The raw array archive remains unchanged on `.157` under
`run/lie-q2-hc-next-inject-20261020-r93c/arrays.gz`; local reports do not claim
that this archive was fully transferred. The partial bulk transfer was stopped,
its255 SSH exit/size/hash retained, and the unusable partial removed locally.

R97 verifies the real launch path:48 HC combines become48 fused launches;
separate materialized injection launches fall50->2. GDN-window8 is separately
seen36 times. These traces establish selection, not unprofiled throughput.

An earlier R96 attempt stopped at the live KFD ownership guard after four
completed walks. Its original message omitted the triggering PID, so an actual
foreign client cannot be distinguished retrospectively from retirement timing.
No performance claim uses that incomplete ABBA attempt. Its44 artifact hashes,
failed status and successful strong retirement/release are retained. R96b keeps
live PID/start/group identity checks, rejects unknown/foreign/reused identities,
and permits only a bounded retirement wait for a previously witnessed own PID
that no longer exists. It passes all seven walks and external verification.

R96b plan SHA256:
`179086c5f7c4777bae7c57c064604f4717570680c389cf5d1be22f2b67ae47b3`.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r96b-hc-model/`.
The user-authorized GLM-off/original-FD exceptions apply; fresh registry/KFD,
model-stat, memory, thermal and owned closure/external checks remain mandatory.
No model hash, remote build, host tuning, Harbor patch or foreign cleanup occurs.

## Full-prefill selection rejected — R98b/R99

The first final-default smoke R98b is numerically correct and proves automatic
launch selection, but its single6K candidate point is1481.947 versus
1503.424 control PP t/s (-1.43%). That result is retained, not averaged into
R96b or discarded. R99 repeats the final-binary comparison with one warm walk
then ABBA; candidate-b has no HC opt-in variable. ELF SHA256
`c4066829cb4bc256e19eb1f06af35e4145732e2037e9ab4769ad87c5e2bf9a9c`.

| Physical context | Control PP t/s | Full-prefill fused PP t/s | PP change | Control TG t/s | Candidate TG t/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
|2048|1615.527|1630.269|+0.913%|28.029|28.075|
|4096|1522.461|1536.427|+0.917%|28.045|28.065|
|6144|1497.802|1463.269|-2.306%|28.071|28.081|
|8192|1479.809|1496.902|+1.155%|28.065|28.064|

Both candidate6K samples are slower than both controls. General full-prefill
selection is therefore rejected even though2K/4K/8K improve. The35 device
`.text` sections are byte-identical to the qualified R96 product; host default
selection and cached diagnostic-option lookup differ. This excludes a changed
device instruction stream as the explanation, but does not establish the cause
of the later-prefix slowdown. No bandwidth/cache-occupancy cause is claimed.
Further attribution remains open.

R99 is a valid negative performance experiment: independent review and54
collected hashes pass; it does not pass the general performance admission gate.
Plan `0e5fc7df96dedf8362ada8179f1a3af4185d6156595c3d03d680d6240f51f051`.
The subsequent R100 policy admitted only a complete initial chunk (`rows==2048` and
`prefix_tokens==0`), plus the existing dtype/shape/target guards. Every later
prefix retained the native materialized route. This conservative initial
prefill regime was also rejected, as documented below.

## Initial-only policy also rejected — R100

The trace verifies48 initial fusions,144 later native combines,152 separate
injection launches and144 window4 GDN launches. Fusion occurs entirely before
the first native combine. Outputs and64 collected hashes pass, but the paired
phase timings still regress at later frontiers:

| Context | Control PP t/s | Initial-only candidate PP t/s | PP change |
| ---: | ---: | ---: | ---: |
|2048|1613.202|1632.886|+1.220%|
|4096|1521.675|1489.485|-2.115%|
|6144|1496.535|1474.186|-1.493%|
|8192|1479.642|1485.734|+0.412%|

The4K candidate samples are1457.677/1522.712 and6K1496.086/1452.917t/s;
the effect is not explained simply by executing the fused kernel at6K.
The cause remains open. This intermediate policy and its extra prefix selector
were withdrawn; they are not part of the delivered runtime.

## Delivered decision: native defaults retained — R101

Both implementations are available as **internal opt-in experiments**:
`LIE_QWEN_GDN_WINDOW8=1` or `LIE_QWEN_HC_NEXT_INJECT=1`, set before process
startup. They are not recommended production performance switches. Native
window4 and the existing separate HC injection remain default in both clients.
The unchanged attention/expert precision and benchmark implementation are retained.

Final selectively relinked diagnostic product:
`build/q2-fixed-path-diagnostics-r101/synapse-lie-bench`, SHA256
`325a89597b66a4f2f29ef8cf9933441188b54aa0e2fae6b11e6b35c0daa42ece`.
Its source composition matches the pinned recipes. A final unprofiled native
8K walk gives the following sanity measurements; this single walk is not an
ABBA gain claim:

| Physical context | Native-default PP t/s | Native-default TG t/s |
| ---: | ---: | ---: |
|2048|1621.290|27.964|
|4096|1526.206|28.029|
|6144|1501.959|27.991|
|8192|1485.210|28.080|

All output IDs match the saved reference. A separate8K/TG1 trace proves
zero HC-next and zero GDN-window8 launches,192 native HC combines,200 separate
injections and144 GDN-window4 launches. All32 final artifacts, independent
review and external owned-release checks pass. The `.157` window is released;
no new GPU work or future grant remains.

The [portable validation record](../../../../../development/validation/q2-fixed-path-implementations-2026-10-20.json)
pins sources, actual parent injection bytes, numerical/resource checks,
all accepted/negative comparisons and final release receipts. Four focused
CTest contracts pass normally and under ASan/UBSan. These are kernel and
original-model numerical/performance checks, not task-quality qualification.
