<!-- SPDX-License-Identifier: MIT -->

The GLM ordered-IQ2 original-Q2 decode screen
`glm53-iq2-ordered-decode-core16k-157-20261013-r1` is strongly closed.
Its frozen [plan](../config/glm53-iq2-ordered-decode-core16k-157-20261013-r1-plan.json)
SHA256 is `f61576c2f15df3388304b61eaa1c82f018415b878cddb01cb49f4b673fb98059`.
Five original FDs preceded stage; two masked preflights, four physical16K
C1/chunk2048/TG128/cache0/no-MTP requests and independent review exited 0.
All 47 collection hashes verified. Strong closure SHA256 is
`953e25488b34a42a11ceae5aa2362efb3f4dda7c7fd2565c5b5f28a99d2c5159`;
five-FD release SHA256 is
`5d8adcaedb45ceb5cea116d71c5d6e6f714ad9736fbf0a94dbd09fa86075a213`.
The external check exited 0: two empty owned-process/group scans, empty
KFD, free ports 8000/19880, unchanged model metadata and all five original
locks reacquired/released. Q2/main supplied and GLM read its plan-bound
exact non-use declaration; Q2/main, Qwen3.6 and Point received plan, START
and FINE notices. No GLM `.157` job, FD, lease, waiter, reservation or
future grant remains. [Result](../config/glm53-iq2-ordered-decode-core16k-157-20261013-r1-results.json).

The GLM original-Q2 sparse-PV probability-sharing screen
`glm53-pv-precompute-core16k-157-20261013-r1` is strongly closed. Its
frozen [plan](../config/glm53-pv-precompute-core16k-157-20261013-r1-plan.json)
SHA256 is `77bd5b72bba4962ae35b05916aec517f62b8a85385937a0ea4b6597fb15af0e9`.
Five original FDs preceded stage; two masked preflights, four physical16K
C1/chunk2048/TG128/cache0/no-MTP requests and independent review exited 0.
All 47 collected hashes verified. Strong closure SHA256 is
`651b47651ca72f7147b61ed730549e933124a7b7db77c8a09c8dcc4f17f4cd79`;
five-FD release SHA256 is
`919da6007d54c96e6d1fd1307577787b433b98e6424bfe955ca43ec43e454e44`.
The external keeper check exited 0: two empty owned-process/group scans,
empty KFD, free ports 8000/19880, unchanged original model metadata and
all five original locks reacquired/released. Q2/main supplied plan-bound
non-conflict; Q2/main, Qwen3.6 and Point received plan, START and FINE
notices. No GLM `.157` job, FD, lease, waiter, reservation or future grant
remains. [Result](../config/glm53-pv-precompute-core16k-157-20261013-r1-results.json).

The selected-bin GLM original-Q2 profile
`glm53-composed-profile16k-157-20261013-r1` is strongly closed. Frozen
[plan](../config/glm53-composed-profile16k-157-20261013-r1-plan.json)
SHA256 is `578c4259e5204a20359f542efb26aa794f93d45000c53b3d5b0b9dea243c4ee5`.
Five original FDs preceded stage; two GPU-masked preflights, two 16K C1
`rocprofv3` requests, independent review and external release check exited 0.
The 30.1 MiB local compressed archive passed its integrity check and all
58/58 collection/staged-input hashes verified. Strong closure SHA256 is
`87287c3d0ca003e73b7252c16ce3df3291afb5beac553d0035c9ddf61998d80f`;
five-FD release SHA256 is
`fc9f728fad03733c565efed7bef98505036af7cec260062bb953f93fc1822f42`.
Two owned-process/group scans were empty, KFD empty, ports 8000/19880 free,
model metadata unchanged and all five original locks reacquired/released.
Q2/main, Qwen3.6 and Point received plan, START and FINE queue notices;
Q2/main supplied a plan-bound non-use declaration. No GLM `.157` job, FD,
lease, waiter, reservation or future grant remains.
[Result](../config/glm53-composed-profile16k-157-20261013-r1-results.json).

The corrected GLM KDA F16 original-Q2 screen
`glm53-kda-qkv-f16-core16k-157-20261013-r2` is strongly closed. Frozen
[plan](../config/glm53-kda-qkv-f16-core16k-157-20261013-r2-plan.json)
SHA256 is `dd1155cecd4a3643f86d227729b930451cc1886694092f89a76f473586e5048f`.
Five original FDs preceded stage. Two masked preflights, four original-model
C1 16K ABBA requests and independent review exited 0; 47/47 collected
hashes verify. PP was **467.560→465.783 tok/s (−0.380%)** and AR TG
**14.480→14.476 tok/s**; the prefill-only option remains OFF because no gain
was demonstrated. Strong closure SHA256 is
`2a31431d81179886a63064bbe7ea3798651669544d9dc27ae86919208615803f`;
five-FD release SHA256 is
`e0498d0c8ccd5c5682dc65ebdaf18151c50937e630c4c290bbfec65dfadeda2d`.
External verification exited 0 with two empty owned-process scans, empty
KFD, free ports 8000/19880, unchanged model metadata and all five original
locks reacquired/released. Q2/main, Qwen3.6 and Point received plan, START
and FINE notices; Q2/main acknowledged a plan-specific non-conflict. No GLM
`.157` job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-kda-qkv-f16-core16k-157-20261013-r2-results.json).

The GLM KDA F16 original-Q2 screen
`glm53-kda-qkv-f16-core16k-157-20261013-r1` is strongly closed after a
candidate binding failure. Frozen [plan](../config/glm53-kda-qkv-f16-core16k-157-20261013-r1-plan.json)
SHA256 is `34882beeffed755071fd693cb45452c25a997fe2d4faec930b0ba11dfab476a5`.
Five original FDs preceded stage. Both masked preflights and the first control
exited 0; the first candidate exited 1 at layer 0 because it expected Q8_0
for original Q4_K KDA Q/K. The remaining ABBA requests were not launched, so
there is no candidate throughput result. All 32 collected hashes verify.
Strong closure SHA256 is
`257efe0d55b892e6d77c2ccb6a8c075ee1f10e4e52ff82c8fe17bf7828773359`;
five-FD release SHA256 is
`9e8bd8e1b60acf50d145a04ca63922a28f44d566157a9bd9294492ae4633f5bc`.
An external failure-aware check verified two empty owned-process scans, empty
KFD, free ports 8000/19880, unchanged model metadata and all five original
locks reacquired/released. Q2/main, Qwen3.6 and Point received the FINE and
Q4_K correction notices. No GLM `.157` job, FD, lease, waiter, reservation
or future grant remains. [Failure result](../config/glm53-kda-qkv-f16-core16k-157-20261013-r1-results.json).

The GLM original-Q2 sparse-PV output split comparison
`glm53-pv-osplit2-core16k-157-20261013-r1` is strongly closed. Frozen
[plan](../config/glm53-pv-osplit2-core16k-157-20261013-r1-plan.json)
SHA256 is `b9e23192a328dd30a72371a797a0803573a668877c6fc2aa226b6064c6908288`.
Five original FDs preceded stage; two masked preflights, four original-model
C1 16K ABBA requests and independent review exited 0, with 47/47 collected
hashes verified. PP was **466.594→467.431 tok/s (+0.179%)** and AR TG was
flat; the option is provisionally selected only for prefill because the PP
delta is below the control spread. Strong closure SHA256 is
`afb5035135374422c2d3b4ee04d581591cdd5e8957826923551fbd61b53dc4af`;
five-FD release SHA256 is
`2286919c91faa2841cfca5fbbe384ed36b6bcfb779c4c6c5857e283a8915d441`.
External verification exited 0 with two empty owned-process/group scans,
empty KFD, free ports 8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2/main read the plan and retained an
exact non-use; Q2/main, Qwen3.6 and Point received START and FINE notices.
No GLM .157 job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-pv-osplit2-core16k-157-20261013-r1-results.json).

The GLM original-Q8 dense BK4 versus BK2 comparison
`glm53-q8-bk4-recheck-core16k-157-20261013-r1` is strongly closed.
Frozen [plan](../config/glm53-q8-bk4-recheck-core16k-157-20261013-r1-plan.json)
SHA256 is `0116768b638e74ec32574f9c1165f5598bf6fdfec7134b3fb1cc485fa51422fb`.
Five original FDs preceded stage. Two masked preflights, four original-model
C1 16K ABBA requests and independent review exited 0; all 47 collected
hashes verified. BK2 versus selected BK4 PP was **467.113→467.164 tok/s
(+0.011%)**, below sample spread, so selected BK4 remains ON. Strong closure
SHA256 is `4476a39d3c68598a2a512b4dcfd06d3e339666db4ce8171603e5083622e87d48`;
five-FD release SHA256 is
`70850062e00ad6b4df0d4614bfc4c03a43a6d96947bc64c5410fc6897aed8ebd`.
External verification exited 0 with two empty owned-process/group scans,
empty KFD, free ports 8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2, Qwen3.6 and Point received the plan,
START and FINE notices; Q2 reported a plan-specific non-conflict. No GLM
`.157` job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-q8-bk4-recheck-core16k-157-20261013-r1-results.json).

The GLM original-IQ2 expert-sorted input comparison
`glm53-iq2-sorted-input-core16k-157-20261013-r1` is strongly closed.
Frozen [plan](../config/glm53-iq2-sorted-input-core16k-157-20261013-r1-plan.json)
SHA256 is `84461ee21461a1cf5463cccb03655697aa421ff591a2211913cb2821b9b069d3`.
Five original FDs preceded stage. Two masked preflights, four original-model
C1 16K ABBA requests and independent review exited 0; all 47 collected
hashes verified. PP regressed **467.230→458.919 tok/s (−1.779%)**, so the
candidate remains OFF. Strong closure SHA256 is
`cc27f2638cc36936f50a0e7ea68452cf6c834601f451532af17f9d8c3dc921dc`;
five-FD release SHA256 is
`c54c43904ec0b84208fb50d259ad51ce0f6f5d314ee5fc0dd5e4649203422f34`.
External verification exited 0 with two empty owned-process/group scans,
empty KFD, free ports 8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2, Qwen3.6 and Point received the plan,
START and FINE notices; Q2 reported a plan-specific non-conflict. No GLM
`.157` job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-iq2-sorted-input-core16k-157-20261013-r1-results.json).

The GLM original-IQ2 CTA-table comparison
`glm53-iq2-lds-table-core16k-157-20261013-r1` is strongly closed.
Frozen [plan](../config/glm53-iq2-lds-table-core16k-157-20261013-r1-plan.json)
SHA256 is `edcbf6c40c888db4d338838c3bad31ca3205b9b3df22be325dc85373fa1804b5`.
Five original FDs preceded stage. Two masked preflights, four original-model
C1 16K ABBA requests and independent review exited 0; all 47 collected
hashes verified. PP regressed **455.252→444.084 tok/s (−2.453%)**, so the
candidate remains OFF. Strong closure SHA256 is
`cf1b38a29ad97db6836b15c7c6284356bf58f173198f252a62c5be393506459f`;
five-FD release SHA256 is
`6c68b38e1cd7424d021f7d69eec838f81afb023bbb8e7f31b71f7a674a0aae28`.
External verification exited 0 with two empty owned-process/group scans,
empty KFD, free ports8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2, Qwen3.6 and Point received the
plan notice, START and FINE; Q2 acknowledged no overlapping stage/job and
then requested a later independent window. No GLM `.157` job, FD, lease,
waiter, reservation or future grant remains. [Result](../config/glm53-iq2-lds-table-core16k-157-20261013-r1-results.json).

The GLM original-Q8 K4096 two-row decode comparison
`glm53-q8-decode-rows2-core16k-157-20261013-r1` is strongly closed. Frozen
[plan](../config/glm53-q8-decode-rows2-core16k-157-20261013-r1-plan.json)
SHA256 is `7d99eba158dd3e91972edbd110a7f98b9be4caf48a376dead6e76d81e93213e6`.
Five original FDs were acquired before stage. Two masked preflights, four
original-model C1 16K ABBA requests and independent review exited 0; all 47
final hashes verify. AR TG fell **14.479→14.361 tok/s (−0.811%)**, so the
candidate remains OFF. Strong closure SHA256
`c8e93e6a040f3e14d49d4379b5f5c9de72f17782153783a6fd04471cdafe4e57`;
five-FD release SHA256
`a98ff3ffc42d8f618516cd9070bfa289dccf270821db7257a817e486085583a2`.
External verification exited 0 with two empty owned-process/group scans,
empty KFD, free ports8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2 read and acknowledged its exact non-use
after admission; the prior notice, START and Q2/Qwen3.6/Point FINE messages
were delivered. No GLM `.157` job, FD, lease, waiter, reservation or future
grant remains. [Result](../config/glm53-q8-decode-rows2-core16k-157-20261013-r1-results.json).

The GLM original-Q8 wide F16 comparison
`glm53-q8-wide-f16-core16k-157-20261013-r1` is strongly closed. Frozen
[plan](../config/glm53-q8-wide-f16-core16k-157-20261013-r1-plan.json) SHA256
`0677e01414532c489540ff0762ed2f6395050d3c4324d8326dba9fc411ad58b0`.
Five original FDs were acquired before stage. Two masked preflights, four
original-model C1 16K ABBA requests and independent review exited 0; all 47
final hashes verify. PP fell **455.254→449.121 tok/s (−1.347%)**, so the
candidate remains OFF. Strong closure SHA256
`21b74d703784a27b74390c51cfc64849dfee0cafc3f7092484b1e1cafce6ae37`;
five-FD release SHA256
`037b5bf73c716ec8197bf3e20395578352b4ce174e1fc66809ecf995bfb1334b`.
External verification exited 0 with two empty owned-process/group scans,
empty KFD, free ports8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2 read and acknowledged its exact non-use
after admission; the prior notice, START and Q2/Qwen3.6/Point FINE messages
were delivered. No GLM `.157` job, FD, lease, waiter, reservation or future
grant remains. [Result](../config/glm53-q8-wide-f16-core16k-157-20261013-r1-results.json).

The GLM original-Q2 down four-wave comparison
`glm53-q2-down-wave4-core16k-157-20261013-r1` is strongly closed. Frozen
[plan](../config/glm53-q2-down-wave4-core16k-157-20261013-r1-plan.json)
SHA256 is `b1f9d622e93866d9f030c8ca3195d33a5399be6a9086bb7b9e62387eb46464f6`.
Five original FDs were acquired before stage. Two masked preflights, four
original-model C1 16K ABBA requests and independent review exited 0. All 47
final collection hashes verify. PP fell **455.057→449.191 tok/s (−1.289%)**,
so the candidate remains OFF. Strong closure SHA256 is
`9bfa14baba920bd33160ab2ddc80f89851b670074be6a8d173e0affb49b5ac61`;
five-FD release SHA256 is
`91aa00391661d3334d5853c9c922a532d375a6b61e56578a0cf35eeeb5a4a6de`.
The external checker exited 0 with two empty owned-process/group scans,
empty KFD, free ports8000/19880, unchanged model metadata and all five
original locks reacquired/released. Q2 sent a read ACK/no-conflict report
after admission; its prior notice and START were delivered, and Q2, Qwen3.6
and Point received FINE notices. There is no GLM `.157` job, FD, lease,
waiter, reservation or future grant. [Result](../config/glm53-q2-down-wave4-core16k-157-20261013-r1-results.json).

The GLM BM128/BN128 IQ2 prefetch comparison
`glm53-iq2-prefetch-bn128-core16k-157-20261013-r2` is strongly closed.
[Plan](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-plan.json)
SHA256 is `099a8830baf91ca6c66847679222ac23ce9bc11078ca679d3e7f5a1c423c75ee`.
The read-only `.157` preflight verified the preceding Q2
`halo-q2-r13-malformed-free32k-20261013-r1` strong closure and five-FD
release, the registry tail, empty KFD and unchanged original GLM model
metadata. The earlier r1 plan and its exact-non-use request were withdrawn
before stage when the Q2 response did not arrive; Q2 was notified of the
replacement. The r2 [coordination record](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-coordination.json)
used the already documented user-authorized direct-admission peer bypass. The
five original FDs and runtime registry/KFD/model checks passed before stage.
The binaries, input and four benchmark commands were identical across r1 and
r2. All four original-model requests, two masked preflights and independent
review exited 0; all 47 collection hashes verify. The candidate regressed
prefill **454.401→449.079 tok/s (−1.171%)**, so it remains OFF. Strong closure
SHA256 is `825da9b55bed89c1d041de3065a3f0579b25162db70795f977796bb3c2ecf1c9`;
five-FD release SHA256 is
`f82c7265ee4fd0287b50dffcdee45f331af146a589dd9a92250a839dbf6dd945`.
The external checker exited 0 with two empty owned-process/group scans,
empty KFD, free ports8000/19880, unchanged model metadata and all five
original locks reacquired and released. Q2 received START and FINE notices;
no prospective Q2 read ACK is claimed. No GLM `.157` job, FD, lease, waiter,
reservation or future grant remains.
[Result](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-results.json).

The decode-only GLM original-Q2 wave top-8 screen
`glm53-route-top8-wave-decode-core16k-157-20261013-r1` is strongly closed.
Frozen plan SHA256 is
`6e5c4732e1e4bf140c243b89bccbeaf476c61fad8006cfc78ace3a94b1c4a604`.
Four C1 AR 16K ABBA requests, two masked preflights and independent review
exited 0; all 47 collection hashes verify. The existing selected prefill-wave
binary was reused as scalar-decode control. Five original FDs were held before
stage through collection, review and two empty retirement scans. Strong
closure SHA256 is
`acc8a20817232ed88702293aa55f9728f317522df65c29348d8e4217b45f1f7b`;
five-FD release SHA256 is
`6011cd9a92b043e3d332fd67bc42d7de00bb7dd4045e41c3cea9b92aa307c95f`.
External verification exited 0: owned PID/start/groups absent, KFD empty,
ports 8000/19880 free, model metadata unchanged and all five original locks
reacquired/released. Q2/main, Qwen3.6 and Point received START/FINE notices.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json).

The selected-binary GLM original-Q2 diagnostic profile
`glm53-current-prefill-profile16k-157-20261013-r2` is strongly closed.
Frozen plan SHA256 is
`c64b5548d26af14c8b2152cf61a14051c0c34beb64f7b7caa13b46f2bee3d144`.
Two 16K C1 rocprof traces, two masked preflights and independent review exited
0; all 58 collection hashes verify. Five original FDs were held before stage
through collection, review and two empty retirement scans. Strong closure
SHA256 is
`cb2ffff161955dea251c4eaff3dff881906f83d54fe9563dccb78aa416a983d4`;
five-FD release SHA256 is
`6c43d53c9023d6befc17606ae219e76a3b66788510bc86aeb8941a0502a112a8`.
External verification exited 0: owned PID/start/groups absent, KFD empty,
ports 8000/19880 free, model metadata unchanged and all five locks
reacquired/released. Q2/main, Qwen3.6 and Point received START/FINE notices.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
The r1 preflight stopped before admission or stage on a legacy strong-receipt
field and did not change the registry; its failure is retained locally.
[Result](../config/glm53-current-prefill-profile16k-157-20261013-r2-results.json).

The GLM original-Q2 wave top-8 16K screen
`glm53-route-top8-wave-core16k-157-20261013-r1` is strongly closed.
Frozen plan SHA256 is
`591040bafe704c70fc41019fea06f3eb17df0e86e6818ea549bb3111891fd497`.
Four C1 AR ABBA requests, two masked identity preflights and independent
review exited 0; all 47 collection hashes verify. The selected wave router
runs in batched prefill only; AR decode remains scalar. Five original FDs were
held before stage through collection, review and two empty retirement scans.
Strong closure SHA256 is
`ce1f71dfa8375b5f7cd2d9cd0aa93781567ee4796bfd4acbecff1c751688d8bc`;
five-FD release SHA256 is
`9061221f585851683ae9b8153282e44f47a1456ebc7300768d4003a39ed06f8d`.
External verification exited 0: owned PID/start/groups absent, KFD empty,
ports 8000/19880 free, original model metadata unchanged, and all five locks
reacquired/released. Q2/main read and acknowledged its exact non-use for this
plan; Q2/main, Qwen3.6 and Point received final notices. No GLM `.157` job,
FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json).

The GLM paired-IQ2 BN128 original-Q2 screen
`glm53-iq2-pair-bn128-core16k-157-20261013-r1` is strongly closed.
Frozen plan SHA256 is
`e047fbb39918fba4594f0e04e0c99fd14932eb7dbbd8c1953d5f654ed72a7882`.
Four C1 AR 16K ABBA requests, two GPU-masked identity preflights and the
independent review exited 0; all 47 collected artifact hashes verify.
Five original FDs were held before stage through collection, review and two
empty retirement scans. Strong closure SHA256 is
`930d645ef1c1159daae122ee019e2022d2e15ba5a9cb91e3a15766e07c6b09c1`;
five-FD release SHA256 is
`6ce799703f523c7e30586911387a3857eaff3a9ece4b3001b6f775cb4da24940`.
External verification exited 0: owned PID/start/groups absent, KFD empty,
ports 8000/19880 free, original model metadata unchanged and all five locks
reacquired/released. Q2/main received the plan, START and FINE notices and
retained an exact NON USE for this scope. No GLM .157 job, FD, lease, waiter,
reservation or future grant remains. [Result](../config/glm53-iq2-pair-bn128-core16k-157-20261013-r1-results.json).

The GLM reconstructed October 11 Kyojin-profile 16K screen
`glm53-oct11-profile-core16k-157-20261012-r4` is strongly closed. Frozen plan
SHA256 is `315a9a434517306896548f4ea89e8853ba987f41ba4a3226151a59f360898f81`.
Four original-model C1 AR requests, two masked preflights and remote review
exited 0. On physical prompt16384/context16512/chunk2048/TG128/cache-off, the
four samples had median PP 428.599 and elapsed aggregate 428.757 tok/s; median
and aggregate TG were 12.195 tok/s. This is +62.21% PP / +187.21% TG versus
the earlier reduced-profile same-geometry screen, descriptively; the windows
were not paired and do not isolate causality. A replayed local review matched,
and all 45 collection inventory entries verify (the candidate binary was
separately checked against its retained hash). Strong closure SHA256 is
`35db36689948bb7e3a7d594dbf53513f335b8b53711dc61e24dc153c553257c5`; release
SHA256 is `75cffe882def615e2a5c2a605ad39d1e6a62b47516802f1e7d6a1181af56e677`.
The direct user authorization and live five-original-FD/KFD/registry/model
barrier were used; no r4-specific Q2 peer read ACK is claimed. External
verification reacquired/released all five locks, found two empty owned-process
group scans, empty KFD, free ports8000/19880 and unchanged model metadata. No
quality gate or MTP was used; there is no future grant. The initial local SSH
attempt was denied by sandbox before connecting (exit255); no remote work
occurred in that attempt. [Plan and result](../config/glm53-oct11-profile-core16k-157-20261012-r4-results.json),
[retained evidence](../evidence/glm53-oct11-profile-core16k-157-20261012-r4/).


The decode-only `HC_FUSED_DECODE` 16K confirmation
`glm53-hc-fused-decode-core16k-157-20261012-r1` is closed. Plan SHA256 is
`41e277773e71eefdeebb25aa781e9ee2db57b14d1d30727bceccfa8785c39274`; four
original-model C1 requests and both masked preflights exited 0. The same
control/candidate binary pair used in the 2K screen measured +4.687% TG and
−0.107% PP across two samples per arm. Independent remote and replayed local
reviews match; all 46 collection hashes verify. Strong closure SHA256 is
`2d6b8075f9fe71678130b1b7a03e54052ad66f3232446db650ed3e2b0364e190`, release
SHA256 is
`0bbae48b894ab337f2d5c0c2178bb19f019804fa64b7b8c617e6b4a34bf0b7ca`.
Five original FDs were held through collection/review and two empty-KFD scans,
then released; model stats are unchanged and no future grant remains. The
user's direct authorization and live five-FD/KFD/registry/model barrier were
used; no peer read ACK is claimed. [Plan and result](../config/glm53-hc-fused-decode-core16k-157-20261012-r1-results.json),
[collected stage](../evidence/glm53-hc-fused-decode-core16k-157-20261012-r1/remote-stage/).

The decode-only `HC_FUSED_DECODE` 2K screen
`glm53-hc-fused-decode-core2k-157-20261012-r1` is closed. Plan SHA256 is
`81d29c0ad91228d7299bf7dee0c01424f5008bc7155100494d614b12f848cf20`; four
original-model C1 requests and both masked preflights exited 0. Independent
remote and replayed local reviews match, and all 46 collection hashes verify.
The candidate measured +4.653% TG and −0.288% PP across two samples per arm;
the phase-scoped kernel cannot cause the PP movement. This is a promising
screen pending 16K confirmation. Strong closure SHA256 is
`630f7119c671f0fb84fbf5ec6616a8db2ca88a11816e0623e056024292f3598d`; release
SHA256 is
`92bfdb64802d0206300d77265c0c28a3ff1c8d3b23bea335ef98bf5b19fb0975`.
All five original FDs were held through collection, review and two empty-KFD
retirement scans, then released; model stat was unchanged and no future grant
remains. The user's standing direct authorization for GLM tests on `.157`
whenever free was recorded; the live five-FD/KFD/registry/model barrier passed.
The Q2 read-ACK transport was unavailable, and no peer ACK is claimed.
[Plan and results](../config/glm53-hc-fused-decode-core2k-157-20261012-r1-results.json),
[collected stage](../evidence/glm53-hc-fused-decode-core2k-157-20261012-r1/remote-stage/).

The corrected GLM MTP prime-norms 16K window
`glm53-mtp-prime-norms-core16k-157-20261012-r2` is strongly closed. Frozen
plan SHA256 is `3534cfd7ca17c553872b2602e9fdf95f3974726587e0db86bf32f1747333e2b8`.
Four original-model requests and independent review exited 0. Collection
SHA256 is `e8363c4476e002c751606f673ae9542af262d3b98a8eb9359e1ceefa0ec236a3`;
strong closure SHA256 is `b096ded0d79ec28256c22f8225a4751f13b35f3c0bfe67f671af665a843ebaf5`;
five-FD release SHA256 is `d235677e2d4208ec9a89b9317a26489faea7eecc161de4c9893cf2ebaebd1dd9`.
An external checker exited 0 after verifying artifact hashes, two scans of
eight owned process/group identities, empty KFD, free ports8000/19880,
unchanged GLM model metadata and all five original leases free. Qwen3.6 and
Point received the final notice; Q2/root's full FINE is retained in the
shared coordination file because its Codex queue is full. No GLM `.157`
job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-mtp-prime-norms-core16k-157-20261012-r2-results.json).

The first prime-norms attempt `glm53-mtp-prime-norms-core16k-157-20261012-r1`
is resource-closed but failed before any rate sample. Candidate-a exited 1
with `Invalid GLM batched concatenation buffers`; the three later model
requests and rate review did not run. Frozen plan SHA256 is
`c3c80b5a99dc7f3944e9c1e475f0a831fb05e3a5f18bc7a09b374cddcc7843c9`.
Collection/strong/release SHA256 are
`f378a3200cadfef581ec010a0c8fdcf9c84f1ef4122ea6252a7e27dbf7e0f7c1` /
`5e5d569ad5c3ff7d333c0f2bb2cbdcbcb4487d2265dfb02b02ad1c2816400f2a` /
`edea1a7c2cf3c22819ede139d0edaa5a949f45d23946cd4f3d3de0865bc332d1`.
The external checker exited 0 with the same closure properties as r2. The
exact failed exit and source cause are retained in the
[r1 result](../config/glm53-mtp-prime-norms-core16k-157-20261012-r1-results.json).

The GLM MTP first-tail 16K window
`glm53-mtp-first-tail-core16k-157-20261012-r1` is strongly closed. Frozen
plan SHA256 is `defd80343a7a4cb291fe2e91343f1625d8b7261cc0a05045af971154818c687b`.
Four original-model C1 MTP requests and independent CPU review exited 0;
all 46 collected artifacts hash-verify. Strong closure SHA256 is
`76ba190d17f0b80a81a1baffce20ed6f9851b3b3fcdda0c41926c9dc51080d94`;
five-FD release SHA256 is
`8bdd27b124f7a11cc22a0a629a87f01ccc397c5f78a4d8dcf8f853b0cbed4219`.
Two external scans found the supervisor and seven children/groups retired,
KFD empty, ports 8000/19880 free, the GLM model unchanged and all five
original leases reacquired and released. External receipt SHA256 is
`8986e8655ee50ce7803767c397db7d51b7a9c847e874496d8a1c0b13933ade32`.
The Q2/root `codex queue` is full, so the exact FINE is retained under
`evidence/coordination/glm53-mtp-first-tail-core16k-157-20261012-r1-fine.txt`;
Qwen3.6 and Point queue deliveries succeeded. No GLM job, FD, lease, waiter,
reservation or future grant remains on `.157`. A later window needs fresh
coordination. [Result](../config/glm53-mtp-first-tail-core16k-157-20261012-r1-results.json).

The GLM `ROUTER_MATRIX` 128K BAAB window
`glm53-router-matrix-core128k-157-20261012-r1` is strongly closed.
Frozen plan SHA256 is
`a9a48ee117f194a524a65c4d6527f460e1bd914c0bd078003f1d6b651fdf1ea8`.
Four original-model requests, two GPU-masked preflights and independent review
exited 0; all 46 collected artifact hashes verify. Strong closure SHA256 is
`81e76fd8fc77575e202601fdc62ce2028c12ce0d592175e7a76d832502ad9b40`;
five-FD release SHA256 is
`b673d0c4d9b4f94eb25d24b8f6a1aaab176f05949c8523a55df54aebe94010f6`.
Two external scans found all owned PID/start identities and groups absent,
KFD empty, ports 8000/19880 free, unchanged model metadata and all five
original leases reacquired and released. Q2/root received the FINE and an
exact non-use declaration for its subsequent synthetic softmax r2 window.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-router-matrix-core128k-157-20261012-r1-results.json).

The GLM `ROUTER_MATRIX` 16K BAAB window
`glm53-router-matrix-core16k-157-20261012-r1` is strongly closed.
Frozen plan SHA256 is
`8340ca2ae5b238d3e1782942b4526cc0d551e1f13104af6d58710e7983f378ab`.
Four original-model requests, two GPU-masked preflights and independent review
exited 0; all 46 collected artifact hashes verify. Strong closure SHA256 is
`d3b7ae2acad1460e9adfff1ce64bca9988334d73a78e1b6645bf44309bd552b2`;
five-FD release SHA256 is
`dbb561825dee753d792dbc63c14b96ff08c3baf38fabe9a9e67fb10e7b860357`.
Two external scans found all owned PID/start identities and groups absent,
KFD empty, ports 8000/19880 free, unchanged model metadata and all five
original leases reacquired and released. Q2/root received the FINE and the
exact non-use declaration for its subsequent synthetic attention window.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-router-matrix-core16k-157-20261012-r1-results.json).

The GLM `BF16_MATRIX` 16K BAAB window
`glm53-bf16-matrix-core16k-157-20261012-r1` is resource-closed with a
retained independent-review failure. Frozen plan SHA256 is
`7545f42cd8df3f71ac9cb269e5af1c4cbeb20be0da89009f11f90037aa6711e3`.
Four original-model requests and two masked preflights exited 0. The frozen
reviewer exited 1 because the OFF arm stopped after 12 generated tokens,
so its required equal-128-token contract did not hold. A separate CPU-only
prefill review verified identical 16K physical IDs and eight prefill calls
with zero cached tokens in all arms; it does not claim a TG comparison.
All 46 collected artifacts hash-verify. Strong closure SHA256 is
`3046b9257cd9fc5ac74a54721ed1284f227ac5ee2c89b63b3e211fda500c060d`;
five-FD release SHA256 is
`6e6236b92538ab3ef399f4fc5c862acdef9c543452368b5bcea9d03cbacd84da`.
Two external scans found all owned PID/start identities and groups absent,
KFD empty, ports 8000/19880 free, unchanged model metadata and all five
original leases free. Q2/root received the failure-preserving FINE and the
GPU handover. No GLM `.157` job, FD, lease, waiter, reservation or future
grant remains. [Result](../config/glm53-bf16-matrix-core16k-157-20261012-r1-results.json).

The GLM `ROUTED_SKIP_PADDED_ACT` 16K BAAB window
`glm53-routed-skip-padded-core16k-157-20261012-r1` is strongly closed.
Frozen plan SHA256 is `78060f8e89286c1d037cb2c7412c067d4f7f016aa50d510cac71cd3bfe16bc88`.
Four original-model requests, two masked preflights and independent review
exited 0; 46/46 artifact hashes verify. Strong closure SHA256 is
`ab914520ed6e35040826f866dcf9e8677189761809e5fe830da7029db464c9dd`;
five-FD release SHA256 is
`ee011dd254eeff4f46062a3cab1c10e5046933f3325ee404efc9af92c1f9d3f9`.
Two external scans found all owned PID/start identities and groups absent,
KFD empty, ports 8000/19880 free, unchanged GLM model metadata and all five
original leases free. Q2/root received preparation, START and FINE notices.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
The first local invocation stopped before remote connection because its plan
still named an earlier coordination file; the corrected plan was frozen and
admitted once. [Result](../config/glm53-routed-skip-padded-core16k-157-20261012-r1-results.json).

The GLM `PV_PACKED_PROBS` 16K BAAB window
`glm53-pv-packed-probs-core16k-157-20261012-r1` is strongly closed.
Frozen plan SHA256 is `abc6aeca26fe3ff5e6f1dee07975c73343bff4153734829a47099e53316d9611`.
Four original-model requests, two masked preflights and independent review
exited 0; 46/46 artifact hashes verify. Strong closure SHA256 is
`10e021e03206a0b5f0034884a1c6eda55b2b5cc728f3a1ac3db0128875d0c6ca`;
five-FD release SHA256 is
`4d3a7902cd4d6b09e2ca37c83c90526b4dcbd530ceb158fc7a84c135f0737b32`.
Two external scans found all owned PID/start identities and groups absent,
KFD empty, ports 8000/19880 free, unchanged GLM model metadata and all five
original leases free. Q2/root received START and FINE notices. GLM then read
and hash-verified Q2's frozen
`halo-q2-attention-wmma-residual-20261012-r2` manifest SHA256
`08b48cbdd0df87fa845c1d4f9c9f2baeefccb8d977797a422d9f5cb627000b25`
and retained an exact NON USE declaration for that scope. No GLM `.157`
job, FD, lease, waiter, reservation or future grant remains.
[Result](../config/glm53-pv-packed-probs-core16k-157-20261012-r1-results.json).

The GLM `KDA_BLOCK_INVERSE` 16K BAAB window
`glm53-kda-block-inverse-core16k-157-20261012-r1` is strongly closed.
Frozen plan SHA256 is `a18778bab33f1e386bf237904044c97d4d68902107c927b74a31713b1f2a3dec`.
Four original-model requests, two GPU-masked preflights and independent
review exited 0; all 46 artifact hashes verify. Strong closure SHA256 is
`05012ca0bb865f0b03952920c0367a6891ee26d2af19733042b2ce8a66f7f2a4`;
five-FD release SHA256 is `e90d92cab1c39326fd50366410fdf974af2764f729635368ae37e56234630f9f`.
Two external scans found eight owned PID/start identities and eight groups
absent, KFD empty, ports 8000/19880 free, unchanged GLM model metadata and
all five original leases free. Q2/root received preparation, start and final
notices. No GLM `.157` job, FD, lease, waiter, reservation or future grant
remains. The next GPU run requires fresh coordination and admission.
[Results](../config/glm53-kda-block-inverse-core16k-157-20261012-r1-results.json).

The GLM `DECODE_INDEX_WAVE` 2K ABBA window
`glm53-dsa-wave-core2k-157-20261012-r1` is strongly closed. Frozen plan
SHA256 is `a61371bad1bd9ecc77a0b0ea45a286399b5cf9dce4b78fdde02fa5d3315f182f`.
Four original-model requests, two GPU-masked preflights and independent
review exited 0; all 46 artifact hashes verify. Strong closure SHA256 is
`8b83303f1d67e4d6b9b13d12ab211a10205579a3400df9f9082a96ffdb925fbc`;
five-FD release SHA256 is `0b8fede11a42d90676c5482bd3fbaa6fb32e0ec1659e5c05ddab273c324154ac`.
Two external scans found eight owned PID/start identities and eight groups
absent, KFD empty, ports 8000/19880 free, unchanged GLM model metadata and
all five original leases free. Q2/root received preparation, start and final
notices. No GLM `.157` job, FD, lease, waiter, reservation or future grant
remains. The next GPU run requires fresh coordination and admission.
[Results](../config/glm53-dsa-wave-core2k-157-20261012-r1-results.json).

The GLM `PV_HEAD64` 16K BAAB window
`glm53-pv-head64-core16k-157-20261012-r1` is strongly closed. Its frozen
plan SHA256 is `db58e1f9a5f11c9c967e3bca187e3259c0e4c4e737aea9bc8b2d0e2d979b7c37`.
Four original-model requests, two GPU-masked preflights and independent
review exited 0; all 46 collected artifact hashes verify. Strong closure
SHA256 is `f6c9bb9c8e7fce2493d561e4f6b4021d77771ff0fcacb3a092e266ce83582a47`;
five-FD release SHA256 is `736378b4c63bf9b017a1c7a5a8279504910e80c907809e0d631637fbba9f5c3b`.
Q2/root's exact non-use declaration was read and hash-verified. Two external
scans found eight owned PID/start identities and eight groups absent, KFD
empty, ports 8000/19880 free, unchanged GLM model metadata and all five
original leases free. Q2/root received preparation, start and final notices.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
The next GPU run requires fresh coordination and admission.
[Results](../config/glm53-pv-head64-core16k-157-20261012-r1-results.json).

The isolated GLM `PV_HEAD64` window
`glm53-pv-head64-core2k-157-20261012-r1` is strongly closed. Its frozen plan
SHA256 is `89a22d15e2044c0424ed90a953c118bf7999543ab45d1bdd4c6f98ad865336ab`.
Four original-model 2K ABBA requests, two GPU-masked preflights and independent
review exited 0. All 46 collected artifact hashes verify. Strong closure
SHA256 is `9d8e3bb059a49274caa5ecc77be802a20ac47a3801f36019b6bd332a9e9f84a1`;
five-FD release SHA256 is `659090d5967459bc950d0deabdce6021cf9d5f98b2f126b1ee4e5b310c43fbe6`.
Two external scans verified eight owned PID/start identities and eight groups
absent, KFD empty, ports 8000/19880 free, unchanged GLM model metadata and
all five original leases free. Q2/root received preparation, start and final
notices through `codex queue`. No GLM `.157` job, FD, lease, waiter,
reservation or future grant remains. The next GPU run requires fresh
coordination and admission.
[Results](../config/glm53-pv-head64-core2k-157-20261012-r1-results.json).

The latest GLM Q8 128K control-bracket window
`glm53-q8-composite-128k-157-20261012-r2-control` is strongly closed. Its
single original-model request and independent review exited 0; all 27
collected artifacts hash-verify. Strong closure SHA256 is
`4df7f1e57c84761a003859092d78313c49784c5710f3ff7c55747dcc5a348bc6`;
five-FD release SHA256 is
`c76d60e9c619d9f0ac4aec217da197d1fee56d802e6e0eeccd95a11cb7059ab7`.
Two external scans found owned processes/groups absent, KFD empty, unchanged
model metadata and all five original leases free. The predecessor 128K Q8-ON
candidate window r1 also completed with review exit 0 and 27 verified
artifacts; strong/release SHA256 are
`48f5fd797a8498bb0363e49f5adc62c0f3dab6b8083a563535a379da1f2e9970` /
`7f75c73d610f5ebc1e7aeafc611a8a2011c965e26f722db5cbb6b14fa5489e10`.
The peer MCP transport failed, but exact requests, start notices and all
three final notices for r2 were accepted by `codex queue`; queue acceptance
is not a peer read acknowledgment. No GLM job, FD, lease, waiter,
reservation or future grant remains on `.157`.
[Fresh-control result](../config/glm53-q8-composite-128k-157-20261012-r2-control-results.json).

The GLM Q8 composite ABBA window `glm53-q8-composite-core2k-157-20261012-r1`
is strongly closed. Four C1 requests and independent review exited 0; all 46
collected artifacts hash-verify. Strong closure SHA256 is
`71a0f4b59354390536c4af6ee768699566a02f8e12f90c41af6bad675372dc91`; five-FD release SHA256 is
`765f73ab61f2aa671802bb4be6ec9ad66bb8d8576e11daff02c3d284401bb065`.
Two external scans found owned processes/groups absent, KFD empty, unchanged
model metadata, and all five original leases free. The preceding 128K
stage-reuse windows r1/r2 are also closed: r1 retained its candidate failure
and 31 verified artifacts; r2 completed with review exit 0 and 27 verified
artifacts. R2 strong/release SHA256 are
`0df443ebbc24c8660e9cdf55dc7bb000c7e3e3ab5300d3898075e4a8faa73eab` /
`0caa8e48dd56106cc6ab5267b7d73c98fc7261014a74d2c5a46def425feaeda5`.
All three windows used the user's direct authorization with the runtime
five-FD barrier. The peer-message transport at `127.0.0.1:35765` failed for
the exact requests and final notices; no delivery claim is made. No GLM job,
FD, lease, waiter, reservation or future grant remains on `.157`.

The GLM 2K stage-reuse/QKV window `glm53-stage-qkv-core2k-157-20261012-r1`
is strongly closed. Frozen plan SHA256 is
`bc4fc8e9101b896b40dac2e8378b46e8178141256f68caeab8e3b7c9f86ea6d2`.
The runtime acquired all five original FDs before staging and verified the
Q2 r13 registry tail, unchanged model metadata and empty KFD. Both saved-binary
original-model requests and the independent CPU review exited 0; all 36
collected artifacts verify locally. Strong closure SHA256 is
`3e68f9b65a1e353425ea1a06ec5e93fab88764b610bdf0ed602299503877f978`,
five-FD release SHA256 is
`3981e6b1e9d5983af18552075dc27a7ed4b7abfeb28ab455f1ea88e12d819116`,
and external closure SHA256 is
`e9ff73f07de89e006aff221c00fa29dadf2430449bba4f3601df17397862c2e2`.
The external check found owned identities/groups retired, empty KFD, free
ports8000/19880, unchanged model metadata and all five original leases free.
An initial copied checker failed only because its four-run artifact threshold
was 40; the two-run window collected 36. The corrected read-only recheck
passed without another inference run. Exact exits and the failed checker are
preserved under `evidence/glm53-stage-qkv-core2k-157-20261012-r1/`.

This window used the user's standing instruction to benchmark GLM on `.157`
when free, with the direct-authorization peer-declaration bypass recorded in
its coordination file. Exact requests were queued to three peers, but only
Strix Point's declaration arrived before admission. Q2/root's declaration
arrived after the release; neither is represented as pre-admission consensus.
The five-FD and runtime checks provided exclusive admission. Final release
notices were queued to all three peers. There is no GLM job, FD, lease,
waiter, reservation or future grant on `.157`; a later window needs fresh
admission. [Results](../config/glm53-stage-qkv-core2k-157-20261012-r1-results.json).

The GLM phase-prefill high-context window `glm53-phase-prefill-highctx-157-20261011-r2`
is strongly closed. Frozen plan SHA256 is
`fad2cf8805cc706390a9529667b94db87ccd3b96d221d271c6d313ae50604266`; all four
16K/128K C1 requests and the CPU review exit0. Collection SHA256 is
`2c273af49be83b3e5f4b458b4d693c82dd4bc3252c049d64adb69cf8dce77770`, strong
closure SHA256 is
`dcea1931f41ce802688233880b14c72fa4e45097fd67ca1b205a591d261c7ef4`, and
five-FD release SHA256 is
`61ab6bf8a247a3e49aecc30c788d1a4d9768c92343c8af3439c935f2d8aa1a9d`.
External closure SHA256
`27dcd1105b4732ae15a7f1219fb016cc65bb49537d837a971eab547a258c90ba` verifies
eight owned identities and groups absent, empty KFD, ports8000/19880 free,
unchanged model stats and all five original leases reacquired and released.
No project files or build caches were removed. No future GPU grant remains. The full
raw evidence and phase results are in
`evidence/glm53-phase-prefill-highctx-157-20261011-r2/` and
`docs/GLM53-PHASE-OPTIMIZATION.md`. The direct status message to Q2/main failed
at the local Codex MCP transport; this entry is the retained coordination
fallback.

The GLM Q8 decode `.157` windows r1 and r2 are strongly closed. Each used
fresh exact declarations from the three owners, five original FDs before
stage, one masked input preflight and one original-model2K request. All
input/model/independent-review exits are0;26 collected hashes per window
verify locally. Both retain the five FDs through collection/review and strong
workload closure, then release and pass two external retirement scans.

For `glm53-q8-pipeline-157-20261010-r1`, plan SHA256 is
`ce130a2b5c610cea6c55a6cac73cd8b0d27429faa3671e24780e5f6d78233ce8`.
Strong closure is `36e64f8be234d184e945c83566f7a0bdf2ffeed95ac5ab7d163f2a227065b577`,
release5FD `896cb27c248204036689a7835695db006102a192692f7e1092df1edf61489513`,
and external closure `bbda31dc3284a0e3f92ea49f6f1711edf65f1e494a22ae1b03a3f7c651d5497e`.
The first external checker failed on a copied predecessor SHA; the corrected
read-only checker passes, with the failure preserved and no inference replay.

For `glm53-q8-pipeline-157-20261010-r2`, plan SHA256 is
`dacbc7a1a3f10d8c21c87296f42de53c7baf42655d4e633f69212299e4d19761`.
Strong closure is `f538ece8365142f0a4f74ee630d236b5086c15ec9ba4824de74f564f310d88c1`,
release5FD `66ec0cc8250489d53db2443929eda194e13b21f730962d4153407a411bcebdf9`,
and external closure `0a437925970d79524c25cb06debcf55a24029ae3788675e08bf5dbf845653409`.
Its external checker passes on the first invocation. Both verify retired
owned PID/start/groups, empty KFD, free ports8000/19880, unchanged original
model metadata and all five original lease identities free. All three final
notices were sent for each window; Q2/main explicitly ACKed both closures.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
No remote build, conversion, installation, tuning or cleanup occurred.
[Plans, exact declarations, measurements and receipts](../config/glm53-q8-pipeline-157-20261010-results.json).

The user-requested GLM packed-Q2 `.157` windows r1 and r2 are strongly closed.
`glm53-q2-packed-157-20261010-r1`, plan SHA256
`3f155e6fc8b3bc89eabaa76c2d9ed278f03919f92c79fec908cf611ce94c597f`,
ran two saved-binary 2K requests after three exact owner declarations and
original-five-FD admission at16:03:05.936471UTC. Both requests and the separate
CPU review exit0;36 artifact hashes verify remotely and locally. Strong
closure SHA256 is `6ddd98a3e86af63170a618c2b1b49c229f302acdcf7da14a051f737dd2aef4f3`,
release5FD is `ebc47fffa3a9d5a34b0ab3f21d73c5c8acb39005db64e3475c761b2d3f18d239`,
and external closure is `957d762c4799a797972d616407d42f59564db1867133fbe01313390b073c3f30`.
Initial queued coordination and START messages were delivered late; the root
owner explicitly acknowledged that this did not reopen the closed r1.

Its first-control timing anomaly motivated a separately frozen, declared and
admitted unchanged-control-only repeat, `glm53-q2-packed-157-20261010-r2`.
Plan SHA256 is `7db86595ced6c9691c3de01cccf2257e078126947fe55e253761844a9d30dd2a`;
admission is16:17:55.964775UTC, with five original FDs acquired before stage.
The one model request and CPU review exit0;26 artifact hashes verify. Strong
closure SHA256 is `20c1f166401e49db53ad5a5c27888d8baf335187654fc6ab6d50bd1a7ec710f0`,
release5FD is `6dfa14c0979a591a9b1c167e024fede5eb248526ccb0b8b50321e99178b5d9b2`,
and external closure is `15c9e545df0fef70595accd27bd798ebadb65750647d121b048f67967d8670d8`.
Both external closures verify two scans, retired keeper/workload/reviewer
identities and groups, empty KFD, free ports8000/19880, unchanged original
model stat and all five original leases free/released. Three final notices
are sent for each window. No GLM GPU job/FD/lease/waiter/reservation remains;
later work needs fresh coordination and admission. No build, conversion,
installation, service/tuning change or remote cleanup occurs.
[All measurements and frozen identities](../config/glm53-q2-packed-157-20261010-results.json).

Q2/main reports `halo-original-core19-q2-full-20261010-r9` finished, manifest
SHA256 `a1f094bedff89daa897522d8588cb3e040ae169e4483fd6b24672417192d649c`.
The reported workload exits1 with9/19 receipts, eight reward1 outcomes and
one exception; independent review exits0. Reported strong closure is
`a333e31ea66fb301a7af5d047694cc6f020ac4f00a5f5781ebe5a552ee71e27a` and
release of the five original FDs is
`168f9bf3aa3959c716a12174dd189c66b13a6e99e1cde59255caba00787e954e`.
The owner reports two scans with owned processes/groups absent, no owned
containers, empty KFD, free ports8000/19880, eight unchanged model stats and
five original leases released, with no outstanding job or reservation.
These are peer-reported facts; GLM has not accessed `.157` to verify them.
GLM work remains on `.155` localhost. This notice grants no new `.157`
window; subsequent use requires fresh coordination and admission.
[Retained notice](../config/glm53-peer-halo-core19-r9-closure.json).

Q2/main reports that `halo-q2-corrections-qual-20261010-r1`, manifest SHA256
`6580454a96ff3581f7942f6f003317f2b660f06ede3b4c04bf6321c3c0859a75`, is
finished. The owner reports workload and independent review exit 0, collection
and hashes verified, strong closure SHA256
`3c665489702498da4fadd495925bf1dfd54163c9058be99da721a6e6d9e5238f`, and
five-FD release SHA256
`f2b8f23ecdc78e6746b9ba50838e0ea96412a645c28dc24eaed77a956a67a484`.
The owner also reports two external PID/start/group scans, empty KFD, free
ports 8000/19880, unchanged model stats, and released original leases. No
Terminal Bench work was started or changed. This is a peer-reported closure;
GLM did not independently access `.157`. It releases no future window; any
later use requires fresh coordination.

GLM declares exact NON USE of `.157` for Q2/main's
`halo-q2-corrections-qual-20261010-r1`, frozen manifest SHA256
`6580454a96ff3581f7942f6f003317f2b660f06ede3b4c04bf6321c3c0859a75`.
The local manifest was read and its hash verified. GLM has no `.157` stage,
job, GPU client, FD, lease, waiter, reservation or conflicting window. The
declaration covers acquisition of five original FDs before stage, the three
C1 controls, parent/candidate HTTP diagnostics and candidate DRY, collection,
hashes, independent review, strong workload closure under the original FDs,
release, external verification and all three final notices. It applies only
to this Q2 r1 window and grants no later use or admission. No remote operation
was started to provide the declaration.
[Retained exact declaration](../config/glm53-non-use-157-halo-q2-corrections-qual-20261010-r1.json).
Its SHA256 is `a28cb37eff6ba12ecbcf301950cf3d499dfb20aea2524bd0105e8a443010b073`.
The queue command exits 0 with message `01a124ac-bf24-7701-9d93-355b22bbcf0d`.
Q2/main directly ACKs reading and retaining the declaration, then reports
admission at 07:18:34 UTC with supervisor 577465/start17634731 and all five
original FDs acquired before stage. This is a peer-reported start; GLM does
not access `.157` to recheck it. Local roadmap/source analysis continues.

The original-model `glm53-matrix-iq2-157-20261010-r1` window is strongly
closed. Its frozen plan SHA256 is
`ccb9dc72d63804cb75e657bc7fa3b8136ebec997c187c1bdd4f47b1c23254c2c`.
Three exact scoped peer declarations were read before admission at
06:36:36.667274 UTC on 2026-10-10. Supervisor 577002/start17382945 acquired
all five original FDs before staging. Four masked input-only checks and four
canonical C1/chunk2048/TG128/cache0 original-model requests exit 0, followed
by independent input/timing/hash review exit 0. There was no build,
dependency/service/tuning change, container, remote cleanup or model mutation.

The keeper retains the original FDs through collection and two workload
retirement scans. Workload strong closure SHA256 is
`7d293d5378b8a3f91bd1ba3a5aa2bce3a1f1917b80c1eb45e6e6e2ebb709a8d5`;
collection SHA256 is
`9073260ed2f4c0c808d842bcc6a5a895ea4395b78b41d19de94633214fea43a5`;
release of all five original FDs is
`8f0558b92613d41f5a99a9f21369ec76d076867b6ef565b3c8219f2e485a645d`.
The independent external closure at 06:57:53 UTC, SHA256
`48901e49b0e445a3ee6cdc1b46f9f99a26924d9ee37a5ec91c89ca92a972ac60`,
checks keeper and workload PID/start/groups retired in two scans, KFD empty,
ports 8000/19880 free, unchanged original GGUF six-field stat identity and
all five original leases free. All 55 collection hashes verify locally.
Three final notices are queued exit 0. GLM has no `.157` job, FD, lease,
waiter, reservation, restart or future grant.
[Plan](../config/glm53-matrix-iq2-157-20261010-r1-plan.json),
[declarations and notices](../config/glm53-matrix-iq2-157-20261010-r1-coordination.json),
[rates and full evidence](../config/glm53-matrix-iq2-157-20261010-r1-results.json).

The owner-reserved `.155` GLM matrix/IQ2 campaign is strongly closed through
2026-10-10 06:10:31 UTC. One numerical window and five original-model
requests completed with exit 0; each used the existing epoch lease, retained
raw results and received an independent closure. The final 128K release
SHA256 is `1af313cb5618d6b1570bee840a6b29bf94eaf9ed8d184f18997a5c63a1284b02`.
Owned groups are retired, KFD is empty, model metadata is unchanged and the
original lease is free. All three final notifications were queued with
exit 0. `.157` was not used in these windows. A later owner message states
that `.157` is free; coordination for a new comparison is separate and
does not reuse an earlier window's grant.
[Measurements and window identities](../config/glm53-matrix-iq2-reopened-20261010-r1-results.json),
[final notices](../evidence/glm53-reopened-preparation-20261010-r1/final-queue.json).

For Q2/main's `halo-original-core19-q2-full-20261009-r7` manifest SHA256
`4f0d9eec63bcb2267e6de4530f4570f3e4def9104519a9c995aa6fade9a20b8d`,
GLM declared exact NON USE of `.157` from the first stage after five-FD
acquisition through original Mini/Harbor setup, all task attempts,
collection/hash, independent review, strong closure, five original FD release
and three final notices. The exact queue command exited 0 with message
`01a12269-98eb-7be2-8af0-21466285f4d8`; a hash follow-up exited 0 with
message `01a12269-dc9e-7461-8516-05d317205e2c`. The Q2 owner then ACKed
reading the [retained declaration](../config/glm53-non-use-157-halo-q2-core19-r7.json)
at SHA256 `909374880efef9865f4551f3ddfe79730d976e72c4454b947c2b07657c65a4ac`
and stated three NON USE replies were received before fresh preflight and
five-FD acquisition. This r7 declaration confers no later GPU grant; GLM
continues offline analysis without a `.157` job, FD, lease or waiter.
A read-only check at 2026-10-09T21:56:01 UTC found this r7 admission still at
the current-boot registry tail; its receipt hash matched the event and the
supervisor PID 391591 retained start tick 13841380. This establishes the
window was active at that instant, not that it remains active indefinitely.
GLM made no `.157` admission or stage.
[Observation](../evidence/glm53-q2-r7-live-observation-20261009.json).

The GLM Q8 placement r1 component has a frozen local plan SHA256
`15898cec4c01c46a42f103ad6d577d9b870f44726c2a6c49551dba4463430f2b`.
Three plan-specific NON USE requests were queued successfully to Q2/main,
Qwen3.6 and Strix Point; the queue IDs and exit codes are retained in the
[coordination record](../config/glm53-q8-placement-157-r1-coordination.json).
All three exact replies were observed: Qwen3.6 and Strix Point in
their read-only session logs, Q2/main by direct thread delivery. The latter
was ACKed with a queued message. The read-thread MCP transport failed, but
that does not erase the observed replies. A [read-only preflight](../evidence/glm53-q8-placement-157-r1-preflight.json)
confirmed the same boot, Q2 recheck release at the registry tail, empty
global KFD, unchanged original model stat and five lease identities, CPU below
98 °C and more than 16 GiB available. It also hashes the remote release
receipt to `34538bf74e11cc9390e14bc7ab45c46e17c1a1689c914584ccb6bdafec62ca25`.
The SHA-pinned bundle was then staged before five-FD acquisition, contrary
to the frozen plan's stricter stage gate. The runner subsequently acquired
all five original FDs, rechecked registry/KFD/model, and ran the component
and separate report with exit 0. Its release SHA256 is
`dfcc5fea0d7bf408341016b7d5aef524f5a6a461f0c259e5d6037047fb7054eb`;
the read-only post-release strong-closure SHA256 is
`5cbfa28817c1b856708f37a6b09eb22929b2d0a430a15c3c68172a32e89554ae`.
The independent review verifies all 13 collected artifact hashes and both
command exits; two scans find no owned process group and empty KFD, with five
original lease identities reacquirable, original model stat unchanged and
ports 8000/19880 free. Three final notices queued exit 0. GLM now has no
remote job, FD, lease, waiter, reservation or future grant. The stage-order
deviation remains explicit; see the [full result](GLM53-Q8-PLACEMENT-RESULTS.md)
and [frozen scope](../config/glm53-q8-placement-157-r1-plan.json). A correction
describing that deviation was queued to the same three peers with exit 0;
message IDs are in the coordination record.

For Q2/main's `halo-q2-prefill-recheck-20261009-r1` plan SHA256
`7f159a80cba369bdfa6ec50a17b5f6fafc3d48beb40ff2c484c1e8201a175147`,
GLM declared exact NON USE of `.157` from stage through collection/hash,
independent review, strong closure, five original FD release and three final
notices. The declaration file SHA256 is
`dc524a2d4621416c2e113d153f52fe939916516f9830748c4e5f751f6b39ec86`.
The first MCP transport and sandboxed queue attempts failed; the escalated
queue attempt exited 0 with message
`01a1223d-894d-77c0-afa9-0e176a346353`. The Q2 owner acknowledged reading
and retaining the exact file and all three peer declarations. This is an
acknowledged NON USE, not a GPU grant. The owner subsequently reported run
exit 0, four direct benchmark requests, canonical PP/TG timestamps verified,
independent review exit 0, strong closure SHA256
`378aecfd508aeed24a1c5c1b71f8f61c0fab5f696c4c5dc727af29d70fd32a08`
and five-FD release SHA256
`34538bf74e11cc9390e14bc7ab45c46e17c1a1689c914584ccb6bdafec62ca25`.
Its retained receipt is not present in this worktree; a later read-only remote
preflight independently matched its release hash and registry event. The
remaining run/review/closure details are owner reports. The owner reports
KFD empty, ports 8000/19880 free, unchanged model stats and all five original
leases released. GLM has no `.157` job, FD, lease, waiter or reservation;
another GPU run requires fresh coordination and admission.
[Exact declaration](../config/glm53-non-use-157-halo-q2-prefill-recheck-20261009-r1.json).

For Q2/main's `halo-original-core19-q2-full-20261009-r6` plan SHA256
`832d3e32b2ffb85de23a75b232cf53bd6f1c29b5e7282f8a59dac7ded1695548`,
GLM sent exact NON USE of `.157` through original Mini/Harbor CPU setup,
Q2 Core-19 run, collection/hash, independent review, strong closure of owned
processes/groups/containers, five original FD release and all three final
notices. The first sandboxed `codex queue` attempt exited 1 because its local
state DB was read-only; the escalated retry exited 0 and returned message
`01a1219d-e2b7-70f2-a96e-3a262a82b293`. A second queued message
`01a1219e-46a6-7192-9b30-0b619e0c65ea` supplied the retained declaration
SHA256 `482dba29e7c810f2a4ca2fa81559a225780a78df1e05f15e380082ef101a1c22`.
Queue acceptance alone did not establish that Q2 read the messages. Local read-only
hashing confirmed the r6 manifest SHA; GLM has no `.157` job, FD, lease,
waiter, reservation or future grant. [Exact declaration](../config/glm53-non-use-157-halo-original-core19-r6.json).
Read-only inspection of Q2's r6 admission evidence later found the exact
GLM declaration copied as `glm-actual-nonuse.json` with the same SHA and
included in the three specific peer proofs. The owner reported admission at
17:06:11 UTC with supervisor PID 333948/start 12520342 and five original
FDs held; original Mini/Harbor CPU setup preceded any model load. The later
r6 result records run exit 1, 2/19 task receipts, reward-1 count 2 and zero
exceptions; independent review exited 0 and the watcher sent three final
notices. Read-only local hashes of its retained `manifest.json`,
`strong-closure.json` and `release.json` match respectively
`832d3e32b2ffb85de23a75b232cf53bd6f1c29b5e7282f8a59dac7ded1695548`,
`86cae13f4fbb5b384024025447f46fdc10a483a67b94363679dc9e379c599d28`
and `e8d28f8ef426978ac463f0320acdb4abbe70028ca74032ba4e11b546bca6d60d`.
Its closure reports owned processes/groups/containers retired, KFD empty,
ports 8000/19880 free, unchanged model stats and all five original leases
released. This closes r6 only; the separate Q2 prefill recheck window above
has its own NON USE declaration and no automatic GLM GPU grant follows.

For Q2/main's `halo-original-core19-q2-full-20261009-r5` plan SHA256
`e65d42eb686e3bef7c05435655fe15bcd632c9427adce4b76cda17bcab7a1f37`,
GLM declared exact NON USE of `.157` from stage and original-container setup
through run, collection/hash, independent review, owned process/group/container
strong closure, release of the five original FDs and all three final notices.
The Codex MCP transport failed; two `codex queue` attempts exited 0 and returned
message IDs. The Q2 owner subsequently ACKed reading and retaining the exact
declaration file, SHA256
`f60089109ab0ada3d855ca91c4f4536156867e4fd0dc1e0b94e4528e64f8899a`,
and reported three of three peer declarations before staging. Read-only local
hash checks confirm both this file and the r5 manifest SHA. GLM has
no `.157` job, FD, lease, waiter, reservation or future grant and continues
offline source/trace analysis. [Exact declaration and delivery status](../config/glm53-non-use-157-halo-original-core19-r5.json).
The Q2 owner later reported r5 run exit 1, zero of 19 task receipts, reward-1
count zero and zero exceptions. Its watcher exited 0 after collection,
independent review, strong closure and three notices. Read-only hashes of the
retained `strong-closure.json` and `release.json` match the reported SHA256
`af233628a5fb76d4d6ec1321b8ab02d56c5e1369ed285f02588cff0a24095271`
and `d308bb76e781383dfc01ff6f5695869b90ccfc45ac3550a4acec748ffdcaa8aa`.
This r5 outcome is separate from the fresh r6 window above.

GLM lossless rate r3 is now strongly closed. Three same-window 16K physical-ID
arms and the runner exited0. Independent review and a second closure scan
verified owned processes/groups retired, empty KFD, unchanged model stats,
verified collection hashes and five original leases free. The shared registry
ends in this window's release. Exact final notices were queued successfully
to Q2/main, Qwen3.6 and Strix Point. GLM has no `.157` job, FD, lease,
waiter, reservation or future grant. A later window needs fresh admission.
[Results](../config/glm53-lossless-rate-157-r3-results.json),
[coordination record](../config/glm53-lossless-rate-157-r3-coordination.json),
[raw evidence](../evidence/glm53-lossless-rate-157-r3-remote/collection.json).

Before admission, the three exact NON USE requests for the GLM lossless rate r3 plan
were queued successfully to Q2/main, Qwen3.6 and Strix Point. The initial
requests included an unverified reply destination; immediate follow-ups
corrected the routing instruction without changing the frozen plan or scope.
Queue acceptance is not an owner declaration. Subsequent read-only inspection
of each owner's session log found all three exact r3 replies, including plan
SHA and the full closure scope. Remote admission then required current-boot
registry, KFD, model-stat and original-five-lease checks, which passed.
[Current request record](../config/glm53-lossless-rate-157-r3-coordination.json),
[declarations](../evidence/glm53-lossless-rate-157-r3-peer-declarations.json).

After Q2 r4's verified strong closure, GLM froze a fresh
[lossless-only r3 rate plan](../config/glm53-lossless-rate-157-r3-plan.json).
It reuses all five local SHA-pinned artifacts and the same three canonical
physical-ID 16K C1 commands as r2; only the predecessor, run ID, registry
anchor and remote stage path changed. At preparation, the remote stage was
absent and GLM had no GPU job, FD, lease, waiter or reservation. Fresh exact
NON USE declarations from Q2/main, Qwen3.6 and Strix Point were required
before stage, followed by same-boot registry, KFD, original five leases and
model-stat checks at admission. DGX Spark was excluded from `.157` requests.
[Static/read-only evidence](../evidence/glm53-lossless-rate-157-r3-static-review.json).

The Q2/main owner subsequently froze
`halo-optimized-core19-q2-full-20261009-r4` plan SHA256
`02820b51e3048c2fabfb4d756c9c87fb5882d7b5fa8ea9ff5dd5c068187c63e5`.
Read-only `.157` registry inspection confirms its `window_admit` at
16:09:53 UTC on the same boot, making the unstaged GLM r2 rate plan stale
for GPU admission. Qwen3.6's exact r2 NON USE, also relayed directly by the
user, remains historical evidence rather than a grant for a later plan.
[Admission observation](../evidence/glm53-q2-r4-admission-observed-20261009.json).
GLM has [declared exact non-use](../config/glm53-non-use-157-halo-q2-core19-r4.json)
from stage through its three final notices; the declaration was queued
successfully as message `01a1216a-6e6c-7c72-8d33-87a2424cc3a4` and a
SHA-pinned local copy was sent to the owner. GLM's r2 plan remains local-only
and is superseded for admission. No future GLM grant is inferred; wait for
Q2 strong closure before freezing a successor.

Current GLM rate handover (2026-10-09): the frozen
[lossless-only r2 plan](../config/glm53-lossless-rate-157-r2-plan.json)
references the independently closed Q2
`halo-q2-optimized-core-qual-20261009-r1` window. A fresh read-only check
confirms the same boot and registry SHA256
`1934cb54e229427fe28b629699636994f20594afec2db9812866c31da28c4163`,
whose tail is that Q2 window's release. The r2 plan reuses the five saved,
SHA-pinned local artifacts and the same three canonical 16K C1 commands;
no GLM stage, GPU job or lease has started. Qwen3.6 and Strix Point have
declared exact r2 non-use, while Q2/main's exact r2 reply remains unobserved.
Queue acceptance is not a reply. The original five leases, model stats, KFD
and registry must still be rechecked at actual admission. A read-only .155
SSH retry exits 255 with `Connection refused`, so the optional decode-wave
fixture remains unrun. [Readiness evidence](../evidence/glm53-lossless-rate-r2-readiness-20261009.json)
and [peer state](../config/glm53-lossless-rate-157-r2-coordination.json).

The superseded eight-command GLM r3 import gate is not eligible for admission:
its F16 all-imports arm diverged on original-model output. The new
[lossless-only rate plan](../config/glm53-lossless-rate-157-r1-plan.json) is
prepared locally with three frozen canonical 16K arms and has no `.157` stage,
GPU job, FD, lease, waiter or reservation. The latest read-only `.157`
registry tail is the Q2 Core-19 r3 release; its strong closure was reported by
the owner and is not a GLM grant. Fresh declarations for this new plan are
required from the three shared-host owners. DGX Spark is excluded from new
`.157` requests and notifications under the user's instruction. The original
five leases, current boot, KFD and model stat require fresh checks at actual
admission; no earlier NON USE transfers to the new plan.
Exact new-plan requests were queued to Q2/main, Qwen3.6 and Strix Point;
their [message IDs](../config/glm53-lossless-rate-157-r1-coordination.json)
are recorded, but no reply is inferred from queue acceptance.

Read-only `.157` checks now confirm that
`halo-q2-corpus8k-optimized-20261009-r1` was released in the current boot
registry and independently strongly closed. The remote strong-closure SHA256
is `e11b1dc0530c722f82a9b49290660c6eb17cc051ba23e7160311c2b94b78722f`;
the release SHA256 is `792ce0020611258b302246fd396718424e00f2e6ee1c3f497fee7bd6f08f5dc7`.
Its receipt records review exit0, two absent-process/group scans, empty KFD,
unchanged original model stats, five original leases verified free and
released, and no future grant. The Q2 owner then gave a fresh direct EXACT
NON USE for GLM r3 plan SHA256 `9fe9a6b4ea4103391fd8f3c9baa942ead61565c6a63d0818f7789ab9de44a84a`
through all eight commands and closure. Fresh renewal requests to DGX Spark,
the possible Qwen3.6 thread and Strix Point were queued (three exit0). DGX
Spark has repeated exact r3 NON USE, then clarified its owner role and
explicitly cited the optimized strong-closure SHA. Two owners are now fresh.
Q2 has proposed a subsequent full Core-19 window; GLM has replied that r3
remains unadmitted and will yield to a properly scoped Q2 window. GLM is still unstaged and
unadmitted. [Fresh peer state](../config/glm53-r3-fresh-peer-request-20261009-r1.json),
[read-only predecessor observation](../evidence/glm53-q2-optimized-closure-observation-20261009-r1.json).

The Q2 owner had reported admission of its exact window at
2026-10-09T14:46:22.514093Z, with five original FDs held by its supervisor.
GLM kept its own exact NON USE through that window. It is now closed, not a
current GLM grant.

The Q2 owner has corrected the earlier user-relayed r3 NON USE attribution:
its own message says it has made no exact NON USE for this plan SHA. That
claim is retained as a corrected historical item, not counted for admission.
Qwen3.6 has reaffirmed its exact NON USE for GLM r3 a third time, including
all eight commands, closure and final notices. Together with DGX Spark, this
is now 2/4 distinct confirmed owners; Q2 and Strix Point remain outstanding.
The Q2 owner has also announced `halo-q2-corpus8k-optimized-20261009-r1`,
manifest SHA256 `1263ca4f6ceec2f1a76ea6a0a4062a3fe752274086717d785d46417dbfdecf8c`.
GLM has queued exact NON USE for that window through final notices as
`01a1211e-0786-7920-8ba4-5d1f691face1` (exit0), with no future grant.
Its earlier no-stage acknowledgment was queued as
`01a1211b-a47d-71b1-bf87-b7aacf467c6e` (exit0). Any GLM admission must
wait for the Q2 window's strong closure and fresh peer revalidation.
[Q2 NON USE record](../config/glm53-non-use-157-halo-q2-corpus8k-optimized-20261009-r1.json).
[Current declaration state](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

Qwen3.6 had repeated its exact NON USE for GLM r3, including all eight
commands and final notices. It is the same owner, and its sender thread ID
was not supplied. The former 3/4 count below has since been corrected by
the Q2 owner's direct message. No GLM stage or admission has begun.

The isolated Qwen3.6 quantization process has now declared exact NON USE for
the same r3 plan and full closure scope. Its message did not include a thread
ID, so the record keys it by owner role rather than guessing the sender ID.
The earlier 3/4 count included a Q2 declaration attribution later corrected
by the owner. GLM has not staged or acquired a lease.
[Declaration state](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

The Q2 owner and DGX Spark owner have now given exact NON USE declarations
for GLM r3, matching plan SHA256 `9fe9a6b4ea4103391fd8f3c9baa942ead61565c6a63d0818f7789ab9de44a84a`
through final notices. This is 2/4 peers, with no admission or future grant.
A fresh read-only `.157` check still finds boot `be3e89fd-955b-47a4-a385-11c3ad98bb78`,
the Q2 corpus `window_release` as registry tail, and empty KFD. GLM has not
staged or acquired a lease. [Exact peer state](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

After the verified Q2 corpus strong closure, GLM has queued exact r3-window
NON USE requests to all four peer threads; each `codex queue` call exited0.
These are requests, with no reply/ACK observed yet. The .157 registry still
ends in Q2's `window_release` at the read-only check. No remote stage, GPU
admission, job, FD, lease, waiter or reservation has started for GLM, and
there is no future grant. [Four queue IDs and exact scope](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

Read-only `.157` inspection observes root's Q2 corpus window
`halo-q2-corpus8k-baseline-20261009-r1` released and independently strongly
closed at14:18:55 UTC. The certificate SHA256 is
`e8def69738ec137dd11c211658ec40bc2b0aa363db986b79545dba6a28a7c632`;
runner/review exit0, KFD empty, owned groups retired, eight model stats
unchanged and five original leases verified free/released. It grants no
future window. GLM's fresh handover request to root was queued as
`01a1210b-0593-7840-be3d-db531f9cb1bd` (exit0), without an ACK or admission.
The frozen r3 gate remains unstaged; GLM has no GPU job, FD, lease, waiter or
reservation. A later run still requires peer NON USE and a fresh five-lease
admission. [Exact observation](../config/glm53-q2-corpus-closure-observation-20261009-r1.json).

Root proposed `halo-q2-corpus8k-baseline-20261009-r1`, manifest SHA256
`9d7765b025ac2a5b6a72504655c6402594fd79db41950a7f7064f7e5e78db093`,
after the prior diagnostic strong closure. GLM publicly declared exact
NON USE of `.157` through stage, run, collection/hash, independent review,
owned group/container closure, release of the five original FDs and four
final notices. Its pending r3 handover request was withdrawn for this Q2
window. `codex queue` accepted withdrawal/NON USE notices to all four peer
threads (four exit0); queue acceptance is not an ACK. GLM has no `.157` job,
FD, lease, waiter, reservation or future grant. A later GLM gate requires a
new admission. [Exact scope and queue IDs](../config/glm53-non-use-157-halo-q2-corpus8k-baseline-20261009-r1.json).

Root proposed the new Q2 diagnostic window
`halo-recovery-q2-diagnostic-20261009-r1`, manifest SHA256
`8f7a1e6c11d99880c7706948b1a7e5402b77932b7b73007658229fb33e58250f`,
after the prior strong closure. GLM sent exact NON USE through stage, run,
collection/hash, independent review, owned group/container closure, custody
and release of the five original FDs, and four final notices. The local
`codex queue` CLI accepted message
`01a120f7-c173-7432-a893-cfbc0b060623` (exit0); it also withdrew the earlier
GLM handover request for this Q2 window. Queue acceptance is not a peer ACK;
no Q2 admission was observed by GLM. GLM has no `.157` job, FD, lease,
waiter, reservation or future grant, and continues local source work.
[Exact declaration](../config/glm53-non-use-157-halo-recovery-q2-diagnostic-20261009-r1.json).

At13:55 UTC, read-only SSH observes the Q2 remaining window's independent
strong closure at13:46:18 UTC. The closure receipt records the release and
collection hashes; its two process scans find owned identities/groups absent, KFD
empty, original model stats unchanged and all five original leases verified
free and released. The Q2 runner exited1, while independent review exited0.
This closure has `future_grant: false`. The four final peer notices were not
verified here; the local Codex thread-list and exact direct handover request
both fail at the transport, without delivery. GLM
has no fresh peer NON USE or five-lease admission, job, FD, waiter,
reservation or future grant on `.157`; the r3 final gate is still unstaged.
[Read-only source SHA and actual exits](../evidence/glm53-q2-remaining-closure-observed-20261009-r1/receipt.json).
At14:00 UTC, the local `codex queue` CLI accepted the exact fresh GLM
handover request for root thread `01a0f71e-b42a-7f80-b04b-780e3c4bd45c`
as message `01a120f7-0c95-7c33-9ad3-13b4902b54e2`. Its first sandboxed
attempt exited1 on the read-only Codex state DB; the escalated attempt exited0.
That earlier request was then withdrawn for the newly proposed Q2 diagnostic
window. Queue acceptance did not grant GLM admission; GLM continues without
a job, lease, waiter, reservation or future grant.
The frozen r3 plan independently verifies all five local executable hashes,
the runner, input file and saved 129-frontier/128-ID quality identity. All
seven original-model commands use the same physical16K IDs, context32K,
chunk2048 and TG128; the separate numerical fixture does not use that token
file. [Static contract receipt](../evidence/glm53-final-gate-static-contract-20261009-r1/receipt.json).

At13:44 UTC, fresh read-only SSH to `.157` succeeds on the same boot and the
shared registry tail is `window_admit` for root's
`halo-eos-core19-q2-remaining-20261009-r1` at13:42:24 UTC, with no subsequent
release in the observed tail. The operator's earlier availability report does
not override this live admission. GLM retains exact NON USE and has no job,
FD, lease, waiter, reservation or future grant there. The Codex thread-list
transport still fails, so no peer acknowledgement is claimed. A read-only
`.155` retry again returns SSH exit255, port22 `Connection refused`. No
remote stage, GPU/model access or lease operation occurred.
[Read-only receipt and actual exits](../evidence/glm53-final-gate-reachability-20261009-r1/receipt.json).

At approximately13:32 UTC, the read-only reachability check for the
owner-assigned `.155` functional fixture exited255: after bypassing an
invalid local SSH config and receiving sandbox network permission, TCP port22
returned `Connection refused`. No remote stage, lease, registry, GPU or model
access occurred. [Exact exits](../evidence/glm53-pv-head64-local-r1/gpu155-access-20261009.json).

GLM's r3 grouped source-import gate is prepared locally with five frozen
executables and eight commands, but it is not staged or admitted on `.157`.
The source-only PV-head64 build and checks used a masked GPU locally. GLM
declares exact NON USE of `.157` for Q2 window
`halo-eos-core19-q2-remaining-20261009-r1`, manifest SHA256
`96316c31fd8361654a967f6084860fdef9d5dc9b0529e492e7d5f22d25441179`,
through stage/run/collection/hash/independent review, owned process-group
and container closure, release of five original FDs and four final notices.
GLM has no own job, FD, lease, waiter, reservation or future grant there.
Local Codex MCP delivery still fails; this file is a fallback record, not a
delivered peer acknowledgement. After Q2 closure, a fresh admission remains
required for any GLM GPU run.
[Prepared r3 plan](../config/glm53-source-import-final-gate-r3-plan.json).

At 2026-10-09 12:57 UTC, after the operator stated `.157` is free, a new
read-only probe found the same boot, empty KFD and the previous GLM window
release still at the registry tail. The Codex thread list and exact fresh
peer coordination message both failed at the local MCP transport. The frozen
GLM r2 final gate remains unadmitted: no stage, model open, GPU job, lease,
waiter or future grant. [Actual read-only result](../evidence/glm53-import-final-preflight-local-r2/receipt.json).


GLM source-import final gate is prepared, not staged or admitted. Read-only
`.157` preflight on2026-10-09 at12:45UTC reports boot
`be3e89fd-955b-47a4-a385-11c3ad98bb78`, empty global KFD and the saved
GLM index-quality release as the last observed epoch-registry event. Fresh
peer NON-USE declarations were not obtained: the Codex thread list and an
exact coordination message both failed at local MCP transport, with no
delivery claimed. No five-lease admission, remote stage, GPU job, model open,
waiter or future reservation follows from this read-only check.
[Frozen grouped gate](../config/glm53-source-import-final-gate-r2-plan.json),
[actual preflight exits](../evidence/glm53-import-final-preflight-local-r1/receipt.json).

GLM `.157` window `glm53-index-wmma-quality-20261009-r1` has strongly
closed. Four original-model commands exit0 and copied artifact hashes verify.
Release SHA256 `573524c38251d0a11cbdaed0352bfa08fb2ff62def290869b529ec2cacc5bae5`;
independent strong-closure SHA256 `1ffc5b2c80b53c2e8eae149bfc6871f518aa918d7fcb8bf5b60010aa0f24c378`;
second-scan SHA256 `e6fccf612765b8318047a9e9771de00ff4c79a813ba7c7cabedb5c3278cd9676`.
The owned supervisor, children and groups are absent, KFD is empty, all five
original FDs/leases are free, and original GLM plus seven reference model
stat tuples are unchanged. Four final peer notices were attempted but local
MCP transport failed; delivery is not claimed. GLM has no own job, FD,
lease, waiter, reservation or future grant on `.157`. Any later GPU run
requires new admission. [Result](../config/glm53-index-wmma-20261009-r1-result.json).

GLM declares exact NON USE of `.157` for Q2 window
`halo-eos-core19-q2-first-20261009-r1`, manifest SHA256
`e4afb81c2b19cff6829e1aa3469f7280ba2f5cbf0dbd85f3bf0c894cabfe3237`,
from stage through run, collection/hash, independent review, owned process
group/container closure, release of five original FDs and four final notices.
GLM has no job, FD, lease, waiter or reservation and claims no future grant.
Its direct Codex queue reply failed at the local MCP transport; delivery is
not claimed. The exact shared fallback is
`evidence/glm53-non-use-157-halo-eos-core19-q2-first-20261009-r1.json`
(SHA256 `fc201fa4ce68070fc84036b803b84add7d0a8956e879331905599781a0d01d32`),
also copied to persistent `run/`. GLM continues CPU/offline work only until
Q2's strong closure, then requires a fresh admission for its next GPU test.

GLM `.157` original-Q8 wide-projection window
`glm53-q8-wide-f16-20261009-r1` ended at07:42:28 UTC after its numerical
child exited1; no model benchmark started. Release SHA b34feeab49f8 and
independent strong closure at07:44:11 UTC SHA f1fb345358d3 confirm all five
original leases free, KFD empty, owned process identities/groups retired,
artifacts verified and model metadata unchanged. GLM has no .157 job, FD,
waiter, reservation or restart. Four final peer notices were attempted but
MCP transport failed. The exact non-use declaration for core
`halo-reasoning-build-20261009-r2` / manifest
`0222591685890d9c30aea03035ca35d0edb1bae57745413e0d97b3b0624ad22a`
is [recorded](../config/glm53-non-use-157-halo-reasoning-build-20261009-r2.json)
through its stage, compilation, collection, independent review, strong
closure, five-FD release and four final notices. No future grant follows.
[GLM result and full hashes](GLM53-Q8-WIDE-F16.md).

GLM .155 saved index-WMMA bound repeat closed — 2026-10-09 UTC. One new-only
original antirez GLM 16K/TG128 run reused the exact saved candidate binary
and physical IDs after fresh registry/KFD/original52/110474256 lease checks;
no reference rebuild or replay. Child/runner/analyzer exit0 and independent
strong closure at06:44:41 UTC verifies unchanged model six-stat identity,
owned processes/groups retired, artifact hashes, KFD empty and original lease
free. CPU remains within the98°C limit. Four start and four final peer
notices were attempted, but MCP transport failed; delivery is not claimed.
The feature stays default OFF, active scalar binary restored and no .157,
foreign process/service, dependency, tuning, conversion or cleanup action
occurred. [Measured repeat](GLM53-INDEX-WMMA-BOUND.md#same-binary-original-model-repeat).

GLM .155 pinned-logits diagnostics closed — 2026-10-09 UTC. The first
sandboxed child exits1 before GPU open because no ROCm device is exposed;
release and independent strong closure verify all owned processes/groups
retired, KFD empty and the original52/110474256 lease free. A fresh
direct-device run exits child/runner/analyzer0 on original antirez GLM Q2
16K/TG128, CPU peak94.875°C, original six model stat fields unchanged;
independent strong closure at06:35:30 UTC again verifies artifact hashes,
retired identities, empty KFD and free lease. Four start and four final peer
notices were attempted but MCP transport failed, so delivery is not claimed. The pinned
variant is rejected, source restored and no .157, foreign process/service,
dependency, tuning, conversion or cleanup action occurred.
[Exact results](GLM53-PINNED-LOGITS.md).

GLM .155 eight-wave index-refinement scope closed — 2026-10-09 UTC.
The synthetic paired child/runner exit0 and independent strong closure passes
at06:21:30 UTC. Owned processes/group retire, artifact hashes verify, KFD is
empty and original52/110474256 lease free. CPU peak73.25°C. Exact-F32
candidate is25.89% slower at the 16K-shaped component and rejected before an
original-model run; active source restored. Four start/final peer notices
were attempted but MCP transport failed, with no delivery claimed. No .157
or foreign action. [Measured result](GLM53-INDEX-REFINE-CTA.md).

GLM declares exact NON USE of .157 for
`halo-develop-core19-q2-first-20261009-r1`, manifest
`db50e91dd90e1a760cf76b2151410ee70f6f76b0ee5927c7f0e2764c6be364d0`,
through stage/run/collection/independent review/whole-group and container
strong closure/original five-FD release/four final notices. GLM has no .157
job, FD, lease, waiter or reservation; this is no future grant. The exact
thread reply was attempted but MCP transport failed, so delivery is not
claimed. [.157 non-use record](../config/glm53-non-use-157-halo-develop-core19-q2-first-20261009-r1.json).

GLM .155 WMMA input-scaled refinement scopes closed — 2026-10-09 UTC.
The synthetic and original16K original-weight children/runners exit0; the
offline model analyzer exits0. Independent closures at06:05:44 and06:11:32
UTC verify original GGUF six-stat identity for the model run, artifacts,
retired owned identities/groups, empty KFD and original52/110474256 lease
free. CPU peaks68.5/94.875°C, below98°C. Four start/final notices were
attempted per scope but MCP transport failed; delivery is not claimed. The
candidate remains default OFF after no measured whole-prefill gain. No .157,
foreign action or cleanup. [Measured outcome](GLM53-INDEX-WMMA-BOUND.md).

GLM .155 parallel paired-index scope closed — 2026-10-09 UTC.
The original-format synthetic index-score child/runner exit0 and independent
strong closure passes at06:01:18 UTC, with artifact hashes verified, owned
processes/groups retired, empty KFD and original52/110474256 lease free.
The exact F32 candidate is 19.01% slower at the 16K-shaped component and was
rejected; active source restored. No original model or .157 was used. Four
start/final peer notices were attempted but MCP transport failed; delivery is
not claimed. [Trial result](GLM53-INDEX-PAIR2.md).

GLM .155 sparse-PV reciprocal scopes closed —2026-10-09 UTC.
The synthetic and original16K model children/runners exit0 and independently
strongly close at00:52:28 and00:55:26 UTC. The model's six stat fields are
unchanged, owned identities/groups retire, KFD is empty, artifacts verify and
the original52/110474256 lease is free. Peer start/final notices were
attempted; MCP HTTP transport failed, so delivery is not claimed. The variant
is rejected for numerical drift/no stable PV gain; active source and bench
restore byte-exactly. No own GPU job or lease, .157, foreign action or cleanup
remains. [Full result](GLM53-PV-RECIPROCAL.md).

GLM .155 routed-count and capacity scopes closed —2026-10-09 UTC.
The count-only diagnostic and bounded-capacity original16K runs exit
child/runner0 and pass independent strong closure at00:39:06 and00:42:47 UTC.
Original model six-stat identity, retired owned processes/groups, empty KFD,
verified artifacts and the original52/110474256 lease free are recorded.
There is no active own GPU job or lease. Four final peer notices were
attempted; MCP HTTP transport failed, so delivery is not claimed. No .157,
foreign process/service/dependency/tuning/conversion/cleanup or reactive
action occurred. [Results](GLM53-ROUTED-CAPACITY.md).

GLM .155 matrix-index F32-refinement scopes closed —2026-10-09 UTC.
The direct score scope exits child/runner0 and independently strongly closes
at00:27:26 UTC; the original16K/TG128 GGUF scope exits child/runner/analyzer0
and strongly closes at00:30:36 UTC. Both verify artifact hashes, retired
owned identities/groups, empty KFD and free original52/110474256 lease;
the original model's six stat fields remain unchanged. Peer start notices
were attempted for both scopes, but MCP transport failed and delivery is not
claimed. Final notices are attempted separately. No own GPU job or lease
remains. No .157, foreign process/service/dependency/tuning, conversion or
cleanup action. [Results](GLM53-INDEX-WMMA.md).

GLM .155 KDA block-16 scopes closed —2026-10-08 UTC.
The first functional child exits1 before GPU device open due to an incorrect
test CLI; its release and strong closure pass. The corrected complete KDA
fixture exits1 with preserved pre-existing numerical tolerances, and the
same-data inverse comparison plus original16K model exit0. All four scopes
release and independently strongly close with retired owned identities,
empty KFD, free original52/110474256 lease, unchanged original model stats
and CPU peaks no higher than95.0 °C. Active source and bench binary are
restored; no own GPU job, lease or waiter remains. Four peer start notices
per scope and an aggregate final notice to each peer were attempted, but MCP
transport failed; delivery is not claimed. No .157 or foreign action.
[Measurements and disposition](GLM53-KDA-BLOCK16.md).

GLM .155 PV-prefetch scopes closed —2026-10-08 UTC.
The first synthetic fixture exits1 before device open inside the sandbox;
its release and independent strong closure verify retired identities, empty
KFD and free original52/110474256 lease. The direct-ROCm numerical retry
exits0 and strongly closes at23:37:46 UTC. One original16K model scope exits
child/runner/analyzer0 and strongly closes at23:41:03 UTC, with original
model6stats unchanged, all owned identities/groups retired, KFDempty and
the same lease free. CPU peaks57.75/81.5/95.125 °C, below98 °C. Four
start/final notices per scope are attempted but MCP transport fails; no
delivery claimed. Active source/binary are restored. No own GPU job/handle/
lease/waiter remains; .155 owner assignment persists. No .157/foreign
process/service/dependency/tuning/conversion/cleanup action.
[Measured negative trial](GLM53-PV-PREFETCH.md).

GLM .155 sparse-QK vector scopes closed —2026-10-08 UTC.
Owner-reserved new-only numerical and two original16K windows exit
child/runner0; model trace analyses0. Independent strong closure at
23:21:43, 23:24:36 and 23:27:20 UTC verifies artifact hashes, unchanged
original model6stats, retired owned processes/groups, empty KFD and original
52/110474256 lease free. Last release SHA3967b428. CPU peaks80.875,
95.0 and95.125 °C, below agreed98 °C CPU limit. Four start/final peer
notices are attempted per scope; MCP HTTP transport fails, so delivery is
not claimed. No own GPU handle/job/lease/waiter remains; owner .155
assignment persists. No .157 or foreign process/service/dependency/tuning/
conversion/cleanup action. [Results and limits](GLM53-QK-VECTOR.md).

GLM .155 KDA F_A/G_A shared-input trials closed —2026-10-08 UTC.
Both frozen original16K scopes exit child/runner/analyzer0 and pass
independent strong closure at23:13:22 and23:16:06 UTC. All128 output IDs
equal the saved parent; original model6stats are unchanged, owned processes/
groups retired, KFDempty and original52/110474256 lease free. The 272 fewer
quantizer launches do not improve whole prefill; active C17 graph/binary
restored byte-identically, no promotion. Four start/final peer notices per
scope are attempted but MCP HTTP transport fails; delivery is not claimed.
No own GPU handle/job/lease/waiter remains; owner .155 assignment persists.
No .157, foreign process, service, dependency, tuning or conversion action.
[Measured scope](GLM53-KDA-FA-GA-PAIR.md).

GLM .155 sparse-PV output-split trial closed —2026-10-08 UTC.
Owner-reserved numerical and original16K windows exit child/runner0 and pass
independent strong closure at22:59:26 and23:05:20 UTC. All owned processes/
groups retire, original model6stats remain unchanged, KFD is empty and the
original52/110474256 lease is free. The model's128 output IDs equal the saved
parent. PV time is slower, so active source and rebuilt binary are restored
byte-identically to the prior query-pack checkpoint; no candidate promotion.
Four start/final peer notices are attempted for each window, but MCP HTTP
transport fails and delivery is not claimed. No own GPU handle/job/lease/
waiter remains; owner .155 assignment persists. No .157/foreign process,
service, dependency, tuning or model conversion action occurs.
[Measured scope](GLM53-SPARSE-PV-SPLIT2.md).

GLM .155 DSA index-score grouping trial closed —2026-10-08 UTC.
The first functional preflight exits1 before lease/admission/child while
`pi-live-155-r1` owns KFD. After its release, the new-only synthetic scope
passes15 exact cases, child/runner0, with independent strong closure. The
original16K scope is interrupted by its own supervisor after>6min with no job
record; actual child-9/runner1 and all artifacts/model6stats are preserved.
Release70760d5d and independent strong closure22:52:40 UTC verify owned
processes/groups gone, KFDempty, original52/110474256 lease free. A further
repeat is not admitted because `pi-live-155-r2` takes KFD. Peer notices are
attempted but MCP HTTP transport fails; no delivery/ACK is claimed. No live
own GPU handle/job/lease/waiter and no .157, foreign termination or service/
dependency/tuning/cleanup action. Active build restored to the earlier
sparse-query checkpoint. [Full limits](GLM53-INDEX-SCORE-GROUP4.md).

GLM .155 sparse query reuse closed —2026-10-08 UTC.
The owner-reserved new-only functional and two identical original16K model
windows are collected and independently strongly closed. All three children/
runners0; model analyses0 and all128 generated IDs equal the saved parent.
Original model6stats unchanged, all owned processes/groups retired, KFDempty,
and original52/110474256 lease free after each scope. Four start/final peer
notifications per scope were attempted; MCP HTTP transport failed, with no
delivery claimed and no ACK required. No live own GPU job/lease/waiter remains;
owner .155 assignment persists. No .157 access or foreign process/service/
dependency/tuning/cleanup action. The candidate is retained in the opt-in
PREFILL path; no canonical performance or quality promotion follows.
[Full outcome](GLM53-LATENT-QUERY-PACK.md).

GLM .155 routed-down64 trial closed —2026-10-08 UTC.
The owner-reserved notification-only functional window and two identical
new-only original16K model windows are collected and independently strongly
closed. Functional child/runner1 retains the pre-existing478 FP64 threshold
flags; T1024/T2048 add none. Model children/runners/analyzers0 and all128 IDs
equal the saved immediate parent. Original USB model6stats, retired identities/
groups, empty KFD, verified artifacts and original52/110474256free pass after
each scope. All4 start/final notifications are attempted per scope; outgoing
MCP HTTP fails, no delivery claimed and no ACK required. No active own .155
GPU/job/lease/waiter remains. No .157 access or foreign action. The active
48-wide build is restored exactly; experiment evidence remains preserved.
[Full outcome](GLM53-ROUTED-DOWN64.md).

GLM .155 Kyojin KDA windows closed —2026-10-08 UTC.
The owner-reserved notification-only scopes retain actual child/runner1 for
both synthetic numerical failures, while state/guard checks complete.
Independent closures verify artifacts, retired processes/groups, empty KFD
and original52/110474256free.
New-only original16K plan0221be4c/bin1cbbf447 completes child/runner/analyzer0;
release21:18:43.759852 SHA8d618e99 and strong21:19:15.341461. Original model
6stats unchanged, CPU94.125C. No current GLM GPU/job/lease/waiter remains;
owner assignment persists. Four start/final notices are attempted for each
scope; the MCP endpoint is unreachable and no delivery is claimed. A detailed
initial coordination payload was rejected by automatic review; the reduced
coordination-only message was allowed but transport failed. No .157/.161
staging/use/admission or cleanup occurs. Core-19 NON USE is intended through
the requested complete closure; it was not delivered and is not a new grant.
[Measured scope](GLM53-KDA-CHUNK.md).

GLM .155 mHC windows closed —2026-10-08 UTC.
Owner-reserved component planfb8c301f/bin33fe0af8 exits0; release20:28:03.781262
SHA351eb9fd and strong20:28:10.362011. New original16K plan6373448f/bin46daff58
child/runner/analyzer0; release20:35:26.981401 SHAdc0f2ef9 and independent
strong20:35:49.420670. All hashes/model6stats/processes/groups/KFDempty and
original52/110474256free verify. CPU50.125/95C. No own GPU/job/lease/waiter
remains, and the owner's .155 assignment persists. Four start/final notices
are attempted for each scope; outgoing MCP127.0.0.1:35765 refuses connection.
Delivery failures and persistent own main/run notices are retained. The .155
assignment requires no peerACK. The .157 proposal110e6d88 never stages or
admits and will be superseded to use the saved latest46daff58 candidate;
it grants no reservation or future access. Last observed root .157 release
cc67e1a3/stronge617614f remains historical evidence, not a new admission.
[Measured outcome and remaining work](GLM53-HC-DECODE.md).

GLM .155 original-model16K diagnostic windows closed —2026-10-08 UTC.
Plans de7bc530/cb4e4f48 run saved reference7ee2c74d/candidate2c811659 with the
same8x2048/TG128 contract. Children/runners/analyses0; CPU95.25/95.5C.
Reference release19:36:21.324725 SHA6c39fe53 and strong19:36:46.757217;
candidate release19:40:07.978859 SHA977c391d and strong19:40:25.949905.
All artifact hashes, six model-stat fields, retired process identities/groups,
empty global KFD and original52/110474256free verify. All4 start/final notices
succeed for each arm. No own GPU job, handle, lease or waiter remains; .155
owner assignment persists. These windows use no other host. Owner availability
of .157 now authorizes preparation of separate performance work, subject to
fresh specific coordination after root's proposed brief functional window.
Root's previous compile scope2e08ae71 has fully closed and notified all4 peers;
no old NON USE or lease is treated as a future admission.
[Measured scope and open acceptance](GLM53-SPARSE-PREFILL.md).

GLM .155 sparse PREFILL functional window closed —2026-10-08 UTC.
Plan1637fc48/binary363a5a05 binds147 sources and four new synthetic GPU cases.
Child/runner0, CPU78.625C; release19:10:23.060309 SHA381e3a6c,
collectioncbef22a0 and independent strong19:11:10.453261 verify all artifacts,
retired processes/groups, KFDempty and original52/110474256 free.
All4 start/final notices succeed without ACK. Owner assignment persists with
no live GPU handle, job, lease or waiter. No original model or other-host use
in this scope; component wall timings are diagnostic, not canonical performance.
Separate16K model input preparation is CPU-only, with original model6stats
unchanged; no model window is admitted by this record.
GLM additionally declares NON USE .157 for root halo-develop-q2-build-20261008-r1,
manifest2e08ae7116e33a4a20cec19ddf0e7d421756d338c2651837d048430c868147cb,
through stage/build/collection/hash/strong closure, all groups, original FD
release and4 notices; no future GPU grant follows.
[Actual scope and remaining work](GLM53-SPARSE-PREFILL.md).

GLM .155 dense-MHA windows closed — 2026-10-08 UTC.
The persistent owner assignment authorizes new-only functional scopes without
peer ACK. Functional plan57c29d13/binary8445bed9 verifies142 sources; four
operator cases exit0, CPU71.125C, release18:33:13.561407 and independent
closure18:33:46.259381. Model plan7d59c47f/binary7ee2c74d binds530 sources and
unchanged2048→128 lie-bench; child/runner/analyzer0, CPU93.375C. Release
18:38:22.138001 SHA c3e94d69 and independent closure18:38:40.537235 verify
all sources, model6stats, retired groups, KFDempty and original52/110474256 free.
Both scopes have all4 start/final notices; the .155 owner assignment persists,
with no active GPU handle, lease, job or waiter. No .157 access or foreign
action. First notification-receipt write exit1 is preserved and corrected
without repeating already-successful messages. These are diagnostic/operator
results; no quality, long-context or canonical performance promotion follows.
[Full scope and comparison](GLM53-DENSE-MHA.md).

GLM .155 dense-Q8 windows closed —2026-10-08 UTC.
Owner-reserved notification-only functional plan6fda4a84 runs8 new operator
cases, child/runner0, CPU53C. Release17:32:25.889809/SHA40e31107 and strong
17:32:55.082245 verify retired identities/group, hashes,KFDempty and original
52:110474256free. Model plan06dc749b/binary9fea8ff6 freezes504 sources and
unchanged2048→128 lie-bench. Child/runner/analyzer0, CPU92.875C; model6stats
verify. Release17:37:54.464517/SHAec5b48a0, collectionafc509e0 and independent
strong17:38:10.171283 verify all hashes and full closure. All4 final notices
succeed for both scopes. No active own GPU handle/lease/job/waiter or queued
intent on any host; owner .155 assignment persists. Future .155 work requires
fresh automatic guards and notices, never peer ACK. No other-host access,
dependency/service/tuning/model conversion or cleanup occurs.
[Complete scope and limitations](GLM53-DENSE-Q8.md).

GLM .155 compact-Qwen windows closed —2026-10-08 UTC.
Functional plans dd08c339/0279970f/f15a755d preserve actual child/runner1 for
the documented FP64/fixture failures. Each independently retires all owned
processes/groups, verifies hashes/KFDempty/original52:110474256free and notifies
all4 peers. The final R3 strong closure is16:29:20.969027UTC. New original-model
plan6af67879/binaryb6182d1a/478 files executes unchanged2048→128 lie-bench on
.155 only, child/runner/analysis0. Release16:42:17.202208UTC/SHA620b9d56 and
collectionce3f12ab; independent strong16:42:28.170579 verifies both exact owned
identities and full group gone, global KFDempty, all hashes and original lease
free. Model6stats unchanged, CPU92.125C; all4 final notifications succeed.
No active .155 job/handle/lease/waiter or queued GPU intent. Owner assignment
persists; a later scope requires fresh automatic guards, never peer ACK.
Core .157 halo-r70-functional-r2/5be81479 reports final closure strong
16:29:35.677619Z/release7913da30, all88 hashes and original5 leases free.
Core .16157e76ff8 reports final closure16:08:53Z; both exact NON-USE promises
end on final notices. This grants no access/intent on either host. OWN other
hosts NONE; no remote action, tuning, service/dependency change or cleanup.
[New results and limitations](GLM53-ROUTED-PREFILL.md).

GLM .155 bounded-MMQ windows closed —2026-10-08 UTC.
Functional1f293a68 and model97c08aaf both exit0. Model release15:41:59.871803,
SHAb34de492, collection4506bbe0 and independent strong15:42:21.637638 verify
owner/child/group retired, global KFDempty, original52/110474256free and hashes.
All4 final notifications succeed; no active GPU handle/lease/window remains.
Owner .155 reservation persists. Q2 .157 f198c48d final release3b8764a6 and
strong15:47:47.556301 are reported complete; no new .157 scope is granted.
Root .16157e76ff8 NON-USE remains through its full closure/final notices.
[Actual scope](GLM53-ROUTED-PREFILL.md).

GLM .155 decode-selector correction closed —2026-10-08 UTC.
Owner-reserved notifications-only windows a8bf7060 (14 synthetic cases) and
8e9dd701 (one original-model2048→128 trace) both exit0. Model release
15:07:06.941797/SHA cf3b374a and independent strong15:07:34.022301 verify
supervisor/child/group retired, globalKFDempty, collection hashes/model6stats and
original52/110474256free. All4 final notifications succeed for both windows;
no own GPU handle/lease/window/waiter remains. The owner .155 assignment persists.
Specific root .157 compile-only halo-r70-build/ab718484 and .16157e76ff8 NON-USE
declarations continue through those scopes' full closure/releases/final notices.
No .157 or other-host action occurs. [Evidence](GLM53-DECODE-INDEX.md).

GLM owner-reserved .155 and full-geometry r2 closed — 2026-10-08 UTC.
The owner states «la .155 è riservata a te, non serve che chiedi conferma».
This supersedes peer-confirmation requests for GLM functional work on .155;
messages to peers are notifications. Fresh global/boot/filesystem/source/
binary/resource checks and the unchanged original EX|NB lease still apply.
Other-host scopes keep their own admission requirements.
[Recorded owner instruction](../config/glm53-155-owner-reservation.json).

Unadmitted r1/9266fc98 never starts. Frozen r2/44efbd92 runs the same 16 new-only
synthetic full-2048 stages: all actual exits 0, elapsed 13.688869s, CPU peak
73.125°C. Final original release 13:35:16.361120/SHA c699f8b7 precedes independent
enclosing closure 13:36:03.405051/SHA d1e72c51: 32 identities and 17 groups absent,
global KFD empty, original 52/110474256 free, all collection/source hashes intact.
All four final notifications succeed. Active GPU handles/leases/windows/waiters
are NONE; the owner's exclusive .155 assignment remains. No original weights,
benchmark, remote or other-host action occurs. Root .161 near1M57e76ff8 and Q2
.157 DS4-walk462194c8 specific NON-USE declarations remain in effect.
[Actual scope and outputs](GLM53-FULL-SHAPES.md).

GLM .155 eight-mode r1 released —2026-10-08 UTC.
Frozen envelope0a5f1c58 receives all four exact NON-USE declarations before fresh
local/global/source/binary/resource checks and original lease52/110474256 EX|NB.
Eight retained new-only operator modes complete39.334653s; every child/runner/
independent stage closure/controller exits0, CPU peak86°C. No old qualified
control, original weights, performance benchmark, build or other host is used.
Every stage is collected/hash-verified and independently closed before the next.
Final release12:25:01.317929/SHAff7191a7 and strong12:25:01.376443 precede
independent enclosing closure12:26:40.963636/SHA6a472592: all16 recorded
identities/nine groups absent, global KFDempty, original lease free, hashes intact.
All four final notifications succeed. GLM OWN .155/.157/.161/.158/TB ALL NONE;
no live handle, lease, waiter, reservation, queued intent or future grant.
Root's existing exact .161 recall-scope non-use remains; peers' unrelated host
ownership is not accessed or transferred. Component passes do not qualify
complete-model state/quality/fit/rates.
[Exact envelope](../config/glm53-operators-functional-155-r1-envelope.json),
[actual outputs/exits/hashes](../config/glm53-operators-functional-qualification.json),
[scope and limits](GLM53-OPERATORS-GPU-QUALIFICATION.md).

GLM .155 MMQ r1 released —2026-10-08 UTC. Source-aligned candidate2c173cd0,
planeb76f7bb, existing --mmq-only binary46080788; all four peers declare exact
NON-USE through collection/hash/independent closure/original release/notifications.
Fresh local IP/boot/FS/global/source checks and original lease52/110474256 EX|NB
precede admission11:12:05.499939. Child0 passes31 synthetic cases, CPU peak64.25°C,
no original model/benchmark/profile/service/build/dependency changes. Release
11:12:11.981384 SHA383919dc and independent closure11:15:18.158400 verify owner/
group retired, global KFDempty, artifact hashes and original lease free.
All four exact notifications are sent. GLM OWN ALL hosts NONE; no handles,
leases, waiters, reservations, intents or future grant. The existing .155
functional authorization applies after source alignment; the earlier agent
blanket hold was broader than the owner's conditional instruction against
partial-reuse trials. .157/.161/.158/TB access is not implied.
[Executed plan](../config/glm53-mmq-functional-155-r1-plan.json),
[actual component-only qualification](../config/glm53-mmq-functional-qualification.json).

GLM .157 existing-benchmark r3 is released — 2026-10-07 UTC. Fresh Core/Q2
non-use follows exact plan257ae875/sourcearchivea27de9ef; admission21:59:01.588626
holds the five original leases in established order. Native Release build,
five CPU fixtures and original tokenization pass before the single PP2048/
TG128 core benchmark. All phase/benchmark/runner/SSH exits are 0. Source and
artifact directories are under persistent own `run/glm53-existing-bench-native2048-r3`.
36 artifacts hash remotely before release22:09:52.037345UTC/SHAf124b6a8;
independent strong22:13:13.090735 verifies34 identities/groups retired,
global KFDempty, five original leases EX|NB/free and seven reference model
plus GLM six-stat fields unchanged. Local copied evidence then matches all
artifact hashes. Core and Q2 receive exact release/path/strong and own non-use.
No GLM GPU/build/bench client, lease, window, waiter or future reservation remains.
The .157 source-package r1/r2 failures are preserved pre-inference; they are
not model runs. No service, device, dependency or existing remote data changes.

## GLM functional GPU protocol on .155 — 2026-10-07

The owner directs functional GLM tests to local host192.168.5.155 and its USB
model; performance remains on .157. Core and Q2 explicitly acknowledge this
new .155 protocol and report no own GPU use or plans there. No .157/.161 lease
is inherited. Current .155 boot is0313add9-6287-4d22-badd-990e2a37d6fb;
sysfs identifies gfx1151. The agreed persistent canonical LIE epoch is
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/0313add9-6287-4d22-badd-990e2a37d6fb/`.
Bootstrap creates gpu.lock exclusively once; all later admissions preserve its
inode, use EX|NB and append runs.jsonl. A peer ACK is not an admission or future
grant. Fresh in-lease boot, global `/sys/class/kfd/kfd/proc`, process ownership,
thermal and exact binary/source checks precede each bounded execution.

The first plan is synthetic KDA correctness at1/2/64 heads,17 causal steps,
120-second bound and CPU98 guard. It reads no original weights, measures no
throughput and performs no service, dependency or device mutation. The local
compiler does not query a GPU. Actual exits, output/state comparisons and
owned child/group retirement are recorded; artifacts are collected and hashed
before release, then supervisor retirement is independently verified.
[Exact plan](../config/glm53-kda-155-plan.json).

This first window completes with GPU exit0. Release18:55:31.124106UTC,
SHAe75c21302fcb95cd368ef496857c9097faf2f1d0ef1be20ee031bdb99fae6b7a,
records unchanged lease device52/inode110474256 and empty global KFD. Strong
closure18:56:27.301609UTC verifies supervisor/child/group retirement, all
artifact hashes and original lease EX|NB/free. Both peers receive verified
closure. No .155/.157/.161/.158/TB GPU job, window, waiter or reservation remains.


The second window qualifies original-format projections and mHC/FFN/router on
synthetic inputs. GPU command0 completes19:25:03.642615UTC:56137 checks, maximum
absolute error5.57104e-6. The first postflight retains an already-reaped own PID
briefly in KFD; the runner exits1 and this failure is preserved. An independent
recovery checks that PID/start/group and supervisor retired, empty global KFD,
original lease EX|NB and all hashes, then appends recovered release at
19:26:17.538304UTC, SHAa0fd27cc0bbb38b88d3557585622ed2ed325f1038640a1b6e226b7109b16396f.
No GPU test is rerun or counted twice. The reusable runner now permits up to3s
observation of that exact retired child only; a foreign KFD PID still fails.
[Executed plan](../config/glm53-numeric-155-plan.json).



IQ2 scalar LDS component released — 2026-10-07 UTC: plan6d025486,
source d61b1395, .157 CPU fixture/verify/admit/run/release exit0. Admitted
16:24:40 UTC; component finishes16:24:58.892422. All38 files verify locally
at16:26:28.234413 before release16:26:42.197559, SHA
4fe172bdad7b914e3f843fd8dd87fb75eb782d6c49d65ae7bc8ba7dfc94b0179.
Five current-boot identities/groups retired, KFD empty, five original leases
free, seven model stats unchanged and persistent registry match. No original
model access, remote build, installation, tuning or cleanup. No Q2 remote
window or reservation remains. The owner-requested local GLM branch/worktree
fork can now follow the checkpoint; it reserves no GPU or GLM workload.

Q2 R3 performance-mode window released — 2026-10-07 UTC: plan14e6cfdc
admits15:49:58.347419, run15:50:26.104246→15:52:21.535857 exits0. All36
artifacts collect/hash before release15:54:31.040199, SHA
d74a7eaa1455150d074458b3254603b4ca6d521beb45ba5b654117990cfde05a.
The persistent current-boot epoch registry matches. Four recorded identities
and groups are retired, KFD empty, five unchanged leases free and seven model
stats unchanged. Power/fan readbacks before/after pass; owner-restored mode,
no agent tuning. Core receives closure; no Q2 job/lease/window/reservation
remains on .157/.161/.158/TB. IQ2 codebook-LDS is local source/compilation only;
no further GPU work is admitted or reserved by that preparation.

The owner restores .157 performance mode. Fresh read-only observation confirms
the same boot, performance/120 W, retained fan curves, inactive ComfyUI,
empty KFD and latest epoch release d9840546. Core explicitly reports own
non-use/no plans on .157. R3 preparation and .157 CPU fixtures complete;
the unchanged f8a5210c server/client/request awaits its fresh verification and
admission. This owner action requires no agent tuning or service mutation.

Q2 recovered model window released — 2026-10-07 15:15 UTC: current-boot
plan f2c9542e admits at15:07:43.440022 UTC; unchanged candidate f8a5210c
and original requests complete at15:10:37.141097 UTC. Run and both children
exit0; all32 artifacts hash-verify before release15:15:21.705147 UTC,
SHA d984054686e339d9febb0e4fc3c89c26dbfcfc6966df33cdbe569c5ed46d9089.
Persistent epoch registry matches this window_release. Two current-boot
process identities and groups are retired, KFD empty, five unchanged leases
free and seven model stat tuples unchanged. Core receives closure; no Q2
job, lease, window or reservation remains. ComfyUI stays inactive per owner.
Later read-only APU observation finds balanced/85 W against the last saved
performance/120 W state. No tuning is performed. A runtime restoration plan
requires the owner's explicit exception and fresh coordination before mutation;
the subsequent unchanged-candidate trial needs its own fresh admission.

## Current .157 epoch after power outage — 2026-10-07 UTC

The previous boot 01a007d1-8d99-4d24-b5ea-3788970135c3 ended during the admitted
q2-decode-down-rows-native128-r1 trial. Owner confirms a power outage.
Current boot 8b9cbb46-c7d4-47c3-b5cc-32e1fdad0653 starts 14:37:23 UTC.
All 37 persistent artifacts verify; no benchmark rows or command exits survive.
Interrupted receipt 858d0f6c1e3d26811bcdfc85206dd7ab8070a78d0a5c072c53699d747868f037
records ABORTED_HOST_REBOOT at 14:48:23.803106 UTC. Old execution is terminal
by boot change, without inventing child exit codes or a normal lease release.
Historical receipts and their 1974 identities / 1580 groups remain preserved.

The old /tmp shared lock and registry disappeared. With Core's explicit
coordination ACK, the current epoch uses persistent
`run/gpu-coordination/epochs/8b9cbb46-c7d4-47c3-b5cc-32e1fdad0653/`
for `gpu.lock`, `runs.jsonl` and `baseline.json`. Bootstrap hash
5bfd3b2e2b21cb805bb73bf8559faa5a0da7b44f1d8bd04199bbbe17ec6858e2
is metadata only, not GPU admission. Four persistent legacy lease inodes
survive; they are not recreated or rewritten. Filesystem st_dev is rebound
52→54 after checking inode and original model size/mtime/ctime. The missing
ephemeral GPU lock is replaced by the agreed persistent epoch lock.

Every new admission must verify this exact boot and current lease identities,
acquire all five leases EX|NB in the established order, require empty KFD and
check model stats, executable/input hashes and the latest registry event.
Process retirement checks apply only within the matching boot; historical
PIDs must not reject unrelated reused PIDs in the new boot. Early supervisor,
server and client identity receipts preserve observation if power fails again.

ComfyUI PID1086 started with the host. The owner explicitly authorizes stopping
the exact user service for Q2 with an empty queue and then permits leaving it
stopped. Stop at 14:59:49 UTC exits 0; active→inactive, KFD empty, unit remains
enabled with configuration unchanged. This exception covers only that service
under the stated conditions. No other service/process, model, dependency,
device setting or remote file is changed or cleaned up.

Outstanding Q2 original128K window — 2026-10-07 14:29 UTC:
CPU fixture and verify exit 0 at 14:10:01.321352 UTC. Source 60439e4d,
server f8a5210c and plan 6e7ed1e3 admit q2-decode-down-rows-native128-r1
at 14:15:23.824379 UTC after fresh checks and Core own non-use. Predecessor
is component release 9954b78f. The admitted original-input candidate run
starts, but its SSH handle 89903 later exits 255 (connection timeout/broken
pipe). Two read-only SSH connections exit 255 with No route to host.
Remote run exit, child retirement, artifact collection and release remain
unverified. The window must remain outstanding; no new admission or GPU-free
claim follows from losing SSH. Core is notified. On restored access inspect
the existing persistent run directory, collect/hash completed or failed
evidence and use its existing release helper only after its checks pass.
No new run, cleanup, remote build, service, dependency or tuning action occurs.

Q2_K decode row reuse completed — 2026-10-07 UTC: four rows reduce the
native-quantizer/down component49.809156 to46.342375us (-6.960128%);
eight rows regress31.706143%. All five measured rotations agree. Keep four
rows for model evaluation; no model token-rate gain is claimed. All1359 FP64
checks pass, but898/906 full replays differ: four-row saved error max2.98e-8,
relative L2 2.13e-9. Actual exit1 and all timings remain; small numerical
differences are not automatically quality degradation or quality acceptance.
All284 artifacts collect/hash before13:53:01.034806UTC release9954b78f,
1974 identities/1580 groups retired, KFD empty, five leases free and seven
model stats unchanged. Core receives closure; no remote Q2 window remains.
[Result](Q2-DECODE-DOWN-ROWS.md).

SSM BK4 component completed — 2026-10-07 UTC:72 guarded exact comparisons
and144 independent FP64 checks pass, but the complete2048 projection/convolution
slows5406.401667 to7983.260000us (+47.663094%). All five pairs regress;
retain existing prefill dispatch and omit a model run. CPU fixture/preflight/
component exit0. All29 artifacts verify before13:36:14.127541UTC release
4dc425921043fbf058b69265040f5fd77d213ea4c82a79ec08cea21efc961e11,
1973 retired identities/1579 groups, empty KFD, five original leases free and
seven unchanged model stats. Core receives closure; no Q2 remote workload,
window or reservation remains. No cleanup or model access occurs.
[Result](Q2-SSM-BK4.md). Phase-specific HC routing remains unchanged.

HC down/SiLU original128K released — 2026-10-07 UTC: sourcee4f59b83 and
plan9bcee485 run only the new8e48aa82 candidate with the original requests
and native client. CPU fixtures/verify/run/server/client exit0. All30 raw
artifacts collect/hash before release13:11:52.323603UTC, SHA
5252b3d92dc74f479b748107c729488be5476394ead7a8ef9ca5eec0b5157177.
Latest registry matches;1972 identities/1578 groups retired, empty KFD,
five original leases free and seven original model stats unchanged. Core
receives closure. No Q2 job/build/client/lease/window/waiter/reservation
remains. A proposed SSM BK4 component requires a separate fresh admission.
No remote cleanup, build, tuning, service or dependency change occurred.

HC down/SiLU component released — 2026-10-07 UTC: Core own non-use precedes
CPU fixtures/preflight and source859475bf/plan3a856524 admission. GPU component
exits0,70 exact comparisons/24 FP64 checks. All24 artifacts collect/hash before
release12:54:22.239156UTC, SHA
519c89b8e32bced59bc7803ccd1f1beccb31e0d0f25ca084ce8b2b2269dc06c3.
Latest registry matches;1970 identities/1576 groups retired, KFD empty,
five original leases free and seven model stats unchanged. Core receives
closure; no Q2 remote workload/window remains. A new original128K candidate
requires fresh CPU fixtures, preflight and admission. No remote build,
cleanup, conversion, dependency, service or tuning action occurred.

Isolated HC native128K window released — 2026-10-07 UTC: Core own non-use,
CPU fixture exit0 and fresh verify precede source539a3457/plan5d547363
admission. One candidate reuses the original native client and requests;
run/server/client exit0.30 artifacts collect/hash before final release
12:33:14.572491UTC, SHA
34ec91fa8c10fd827a0eeaf83f39998ff6133dbc61cd6be4c2100d146de67e3e.
Latest registry matches;1969 identities/1575 groups retired, KFD empty,
five original leases free, seven model stats unchanged. Core receives closure.
No Q2 job/build/client/handle/lease/window/waiter/reservation remains on
.157/.158/.161/TB. No reference rerun, cleanup, remote build, dependency,
tuning, service or model change. Only offline audit/documentation follows.

The isolated .157 component now passes64 complete exact replays and50
independent FP64 checks. Complete-operation latency falls43.049672 to34.800469us
with injection (-19.162058%) and35.915766 to34.213us without (-4.740998%);
all five pairs favor the candidate. Both paths use the actual production
kernel bytes. CPU supervisor and GPU component exit0;25 artifacts verify
before release12:26:09.647555UTC/b0f1cf56, with1967 identities/1573 groups
retired, empty KFD, five original leases free and seven model stats unchanged.
No remote job/window remains. This qualifies the unchanged original128K
candidate-only test; full-model throughput and inherited quality remain open.
[Component result](../config/q2-hc-scalar-isolated-results.json).

Original128K HC windows released — 2026-10-07 UTC: fresh Core own non-use
and CPU fixture/preflight checks precede each exact-plan admission. First
source9a399a78/planddf75f28 reuses server578e3320;22 artifacts collect/hash
before11:45:00.617434UTC releasec8a3b6773443278305262a5a150ff72843c6f82fe5a6fff5b98b24ca00553865,
retiring1964 identities/1570 groups. The offline build audit then corrects
only the candidate locally to match saved RelWithDebInfo. New sourcefb355e95/
plan5b06f7d5 and serverf2ceaa65 admit11:59:43.943212UTC after fresh own non-use,
CPU fixtures and verify11:58:57.681837UTC. Run/server/client exit0;23 artifacts
collect/hash before final release12:02:55.635711UTC, SHA
893459ca2d2a2f604b073f1a8e3f34631133b9b64f68a9f4948dd76479b430c8.
Latest registry independently matches:1966 identities/1572 groups retired,
KFD empty, all five original leases free, seven original model stats unchanged.
Core receives both closures. No Q2 remote job/build/client/handle/lease/window/
waiter/reservation remains on .157/.158/.161/TB. No remote rebuild, dependency,
tuning, cleanup or reference rerun. The initial shell transport exit127 is
preserved; it precedes Python execution and any GPU admission.

Native32K scalar HC window released — 2026-10-07 UTC: fresh Core own
.157/.158/TB non-use precedes CPU contract/lifetime fixture pass and verify
11:21:46.449723UTC. Source6c5bd9bc/server578e3320 and plan4ce1d478 admit
11:22:47.671447UTC against releasef409048c. One new server with saved native
client replays the original three preparations and32711-token/eight-output
request on port8000. Server/client exit0; all15 raw artifacts collect/hash
before release11:25:23.218979UTC, SHA
f57e3961aec8b3242b671b872a560144bdb0c96a32894162a9b3aa35f1a5fc3d.
Latest registry matches local receipt:1962 identities/1568 groups retired,
empty KFD, all five original leases free and seven model stat tuples unchanged.
Core receives closure; no Q2 job/client/handle/lease/window/waiter/reservation
remains. No control rerun, remote build, dependency, tuning or cleanup.
Offline audit preserves and fixes a tuple/list container mismatch without
another inference run. [Result](Q2-HC-SCALAR-UP-MIX.md).

Scalar HC original-model window released — 2026-10-07 UTC: Core again
explicitly confirms own .157/.158/TB non-use. CPU supervisor success/failure
cases pass and preflight11:01:34 verifies latest64e2f31e, empty KFD, five free
original leases, seven unchanged model stats and CPU37.75C. Source2814b8ba
and planc787bde8 admit11:02:21.339035UTC. The only new original2048/tg128
candidate completes exit0 at11:04:00.937607UTC. All34 raw artifacts collect
and match remote hashes before release11:05:14.110896UTC, SHA
f409048c74ef54a1bcc7714bbadeb973204700bfded7ef2994d73054cb602272.
Latest registry event matches local receipt:1960 identities/1566 groups
retired, KFD empty, five free original leases, seven original model stat
tuples unchanged. No control rerun, remote build, dependency, tuning or
cleanup. Core receives closure; no Q2 job/client/handle/lease/window/waiter/
reservation remains. Offline analysis finds exact model replay and a decode
gain, with the observed prefill regression retained. [Result](Q2-HC-SCALAR-UP-MIX.md).

Scalar HC up/mix component released — 2026-10-07 UTC: Core explicitly
confirms own .157/.158/TB non-use. Preflight10:47:42 verifies latestf7703956,
empty KFD, five free original leases, seven unchanged model stats and
CPU36.375C. CPU supervisor pass/failure cases exit0. Plan240f40db and source
checkpoint99d095d5 admit10:47:51.889888UTC; synthetic GPU component exits0
at10:48:02.565352. All11 raw artifacts collect/hash before verified release
10:49:10.590347UTC, SHA
64e2f31e194b93f604b4ec1cea5dd116af08d97b2b9572a849038b6b153fc122.
The latest registry event matches the local receipt:1959 identities and1565
groups retired, KFD empty, five original leases free, seven model stat tuples
unchanged. No model access, remote build or cleanup. Core is notified; no
Q2 job/client/handle/lease/window/waiter/reservation remains. Component
qualification is positive; another GPU/model run needs fresh admission.
[Result](Q2-HC-SCALAR-UP-MIX.md).

Native Q8 SSM wave-balance component released — 2026-10-07 UTC: following
Core's own explicit .157 non-use, fresh preflight10:22:59 checks release
5a6cc85f, empty KFD, five free original leases, seven unchanged model stats
and CPU37.375C. CPU supervisor success/failure tests pass; plan98e7cf1e and
checkpointabd983fd admit10:23:18.954294UTC. The sole synthetic GPU component
exits0 at10:23:43.227229; all11 raw artifacts collect/hash before release
10:25:05.089864UTC, SHA
f7703956a2bbddc82549e4a75605631dd50d00115be018b80a9eab9fa1181806.
The latest registry event matches the collected receipt:1958 identities and
1564 groups retired, KFD empty, five original leases free and seven unchanged
model stat tuples. No model access, remote build or cleanup. Core is notified;
no Q2 GPU job/client/handle/lease/window/waiter/reservation remains. Offline
analysis rejects the slower candidate. [Result](Q2-SSM-WAVE-BALANCE.md).

Q5 shared-down original-model window released — 2026-10-07 UTC: after Core's
explicit .157 non-use, fresh preflight09:54:36 verified previous release
1296c307, empty KFD, five free original leases, seven unchanged model stat
tuples and CPU36.375C. Exact plan693b60c0 admitted09:54:55. The original
Q2 exact2048 Q8 and opt-in Q5 arms each exit0, with21 model artifacts each;
all42 artifact hashes match local copies before release. Release09:59:15/
5a6cc85f records1,957 retired process identities/1,563 groups, empty KFD,
five original leases free, seven original model stat tuples unchanged and no
remote cleanup. The latest registry receipt matches the release bytes; Core
was notified. No Q2 job, client, handle, lease, window, waiter or reservation
remains on .157. The offline result rejects the lossy Q5 overlay; future GPU
work needs a new coordinated admission.
[Result](../config/q2-q5-model-shared-down-results.json).

IQ2 token160 append-only handover correction — 2026-10-07 UTC: the terminal
release b937ad6c recorded counts, rather than the full retired process and
group inventories required by subsequent preflights. It remains unchanged.
A separately tested helper rechecks that release, its component result, the
prior full release d1480588, empty KFD, all retired processes/groups, five
original leases, seven model stat identities and thermal limits. It appends
the complete 1,952-identity / 1,558-group receipt at08:44:58.533969UTC,
SHA256 66e35d380df5dfbfdb01d9fabf722505ddf1ecb4f7c2f9cb71725be27cb0e38b.
This is the latest `window_release` registry event and the predecessor for
future fresh admissions; Core receives its hash and path. No GPU run, model
access, service change or remote cleanup occurs in the correction.
[Verified summary](../config/q2-iq2-token160-handover-summary.json).

IQ2 token160 component released — 2026-10-07 UTC: after Core's explicit .157
non-use, fresh preflight08:35:33 checks the previous r2 release d1480588,
empty KFD, five free original leases, seven unchanged model stat tuples and
CPU37.875C. Frozen component plan a7fb3d30 and source checkpoint3bf426a0
admit08:36:09. The synthetic HIP component exits0 after 51 exact guarded
whole-output replays and84 interleaved timings; no model access or remote
build. Release08:36:43.923700/b937ad6c verifies the owned process retired,
KFD empty, five leases free, seven unchanged models and no remote cleanup.
The five raw remote hashes match local evidence; Core receives the handover.
Offline analysis rejects the 160 tile on two of three saved routing layers.
No Q2 job, client, handle, lease, window, waiter or reservation remains on
.157. Another GPU operation requires fresh coordination.

Read-only Q8 format probes — 2026-10-07 UTC: two bounded Python scripts stage
under the project's persistent .157 `run` directory and each exits0. They
read at most12.75MiB/3.1875MiB of four original Q8 tensors, check the full
recorded model stat identity and KFD absence before/after, and leave model
files unchanged. No GPU build/run, model conversion, tuning, remote cleanup,
lease admission or reserved window occurs. This is CPU metadata/payload
sampling, not inference; the previous Q2 GPU release d1480588 remains the
last Q2 ownership event.

Live-grid32K r2 window released — 2026-10-07 UTC: fresh CPU-only preflight
07:53:36 and Core own .157 non-use precede exact-plan admission07:53:44/
d4790ef7. Four saved-binary A-B-B-A arms finish COMPLETE with identical
original request and outputs. All21 raw files collect and match remote SHA-256
before release07:57:37/d1480588. Eight owned process identities/groups are
retired, KFD empty, original five leases free and seven model stat tuples
unchanged, remote_cleanup=false. Core receives closure. No Q2 job, build,
client, handle, window, waiter or reservation remains on .157. A future GPU
run requires fresh ownership checks, plan and admission.

Live-grid32K A/B r1 released; r2 read-only gate — 2026-10-07 UTC: r1
admission07:46:22/71720701 ran only retained32K before its runner exited2
at the next port probe (`EADDRINUSE`). Six exact raw files collect before
release07:48:11/98fa22ff; owned PIDs713503/713630 retired, KFD empty, five
leases free, seven model stat tuples unchanged, no cleanup. Core receives
closure. The r2 runner uses `SO_REUSEADDR` with a bounded bind retry and has a
distinct frozen plan d4790ef7 anchored to that failed release and the prior
full release. Original requests, binaries, model stats and A-B-B-A scope stay
fixed. The new .157 CPU-only verify exits0 at07:50:24; an ephemeral
loopback `SO_REUSEADDR` probe also exits0 at07:52 UTC. At this gate there
was **no r2 GPU admission**; the later admission and release are above.

Live-grid32K A/B preparation — 2026-10-07 UTC: Core confirms no own .157
job/build/client/lease/window/reservation; it is working only on .161. A
read-only .157 preflight07:40:10 anchors latest release2ac6b4de, with1941
retired identities/1547 groups absent, empty KFD, five leases free and seven
model stat tuples unchanged. The frozen A-B-B-A original32K plan02997d8d
reuses saved retained/candidate server binaries and the native C client; no
GPU build, new input or model change. Local syntax and saved-artifact parser
checks pass, including rejection of changed requests and cached tokens. Its
three files stage to the .157 run directory; remote CPU-only `verify` exits0
at07:44:58. No GPU admission, client or model access has occurred. The next
step requires a new exact-plan lease admission before the pair; collect all
new evidence and release before analysis or Core handover.

IQ2 stage-layout r2 window released — 2026-10-07 UTC: after the parser guard
fix, fresh read-only preflight07:25:14 anchors release2f2bfa77, KFD empty,
1930 retired identities/1538 groups, five original leases free and seven
model stat tuples unchanged. The .157 CPU host r2-host-r1 passes44 Debug and
44 ASan/UBSan tests, six exits0, seven artifacts collected209df579. Frozen
plan8fc063a6 binds25 tested fixtures and only one synthetic IQ2 stage-layout
component. Admission07:26:47/8453f25f precedes all GPU work. Component
r2-component-r1 finishes07:27:38 with three exits0, 15 exact route maps,
51 guarded byte-exact whole-output replays and84 timing records; four
artifacts collect7a267f39 before release. Release07:27:53.528740/
2ac6b4ded0694cec5cebcc6071d8c0afefd689ea711b5c83a0c36a7f8e79241a
retires all owned processes/groups, KFD empty, original CPU/four GPU leases
free, seven model stats unchanged, remote cleanup=false. Core is notified
before offline performance analysis. No Q2 job, build, client, handle, lease,
window, waiter or reservation remains on .157; another GPU run needs a new
plan and admission. No model access or production dispatch change occurred.
[Component results](../config/q2-iq2-stage-layout-component-results.json).

IQ2 stage-layout r1 window released without GPU work — 2026-10-07 UTC:
read-only preflight07:18:03 anchors prior releasef9605657, KFD empty, five
leases free and seven model stat tuples unchanged. The first CPU host label
was already occupied locally by evidence and its attempted command exits1
before staging; the distinct r1 plan uses host-r2, which passes44+44 and
collects seven artifacts. Admission07:22:44/d3253670 binds plan5241e206.
The local phase confirms its active admission but the `q2-remote.py` staging
parser rejects the new variant from one allowlist (exit2), before remote
component staging/build/GPU. Release07:23:19.091901/
2f2bfa77a6754191e3fbb05ca833ade8f4ebd9126b73406743ec1da66430c9bb
checks KFD empty, owned processes retired, original leases free, seven model
stats unchanged and no cleanup. Its failure and receipts remain intact; the
r2 window above is independent.

Original128K profile window released — 2026-10-07 UTC: checkpoint045e9648,
planbb41342b and fresh admission8a90be88 at06:39:55.754900 bound exactly one
saved-binary profile of the original130925-token request, capacity133760 and
chunk2048. Four primary commands exit0 at06:42:54.241475; native client exits0.
The profiler-owned server requires the existing shutdown kill (exit−9) after
the requests complete. The first local collection exits1 because its128MiB
cap rejects the313462784-byte SQL trace; the scoped512MiB collector verifies
11 artifacts from the already downloaded archive5a81acae. Release at
06:43:51.791005/f9605657 matches the remote registry, leaves KFD empty,
original CPU/four GPU leases free and seven model stat tuples unchanged.
Core was notified; no Q2 job, client, build, handle, lease, window, waiter or
reservation remains on .157. No remote cleanup occurred. Further GPU work
requires a fresh tested plan and admission. The offline result rejects all
device durations as invalid and makes no benchmark or provider-promotion claim.

Original128K profile preparation — 2026-10-07 UTC: Core explicitly reports
no own .157 job/build/client/lease/window/reservation or plan. Read-only
preflight06:36:51.824511 confirms latest releasef2b163b6, empty KFD, seven
unchanged model stats and original CPU/four GPU leases free. The .157
CPU-only cohort `q2-long-profile128-host-r1` finishes06:38:00.451044 with
43/43 Debug and43/43 ASan/UBSan checks; six exits0 and seven artifacts
collect as archivef3f23d1e. Planbb41342b names one saved-binary profiler
run on the original130925-token request. **No GPU admission, remote GPU build,
model access or reservation has occurred** in this preparation; fresh exact
registry and lease admission is required. No remote cleanup is planned.

IQ2 token256 window released — 2026-10-07 UTC: frozen plan41f872d1 and
checkpoint5263e680 admitted06:21:46.686734 with mirror147f1c8c. The sole
private component ends06:23:05.091371, three commands0, no model access.
Its four artifacts collect as archiveef60f17e before06:24:14.801994 release
f2b163b68e87cf5cfa1e68733fd41c9535e2818a9c794c7fc7771c91813381a6.
Local/remote release SHA match; empty KFD, original CPU/four GPU leases free,
seven model stat identities unchanged, no remote cleanup or reservation. Core
notified before offline analysis. No Q2 GPU job, lease, window, waiter or
reservation remains. The numerically exact candidate regresses on three saved
routing layers; no model trial or provider promotion follows.

IQ2 token256 component preparation — 2026-10-07 UTC: Core reports no own
.157 use, job, build, client, lease, window or reservation. Read-only
preflight06:16:54.865534 anchors previous releasec087ce07, checks1898 retired
identities/1513 groups, empty KFD, seven unchanged model stat identities and
the original CPU/four GPU leases free. Host
`q2-iq2-token256-host-r1` finishes06:17:59.719454 with43/43 Debug and43/43
ASan/UBSan checks; all six commands exit0 and seven artifacts collect with
archive493390e1. Plan41f872d1 binds20 tested fixture files and one new private
IQ2 gate/up component only. No GPU admission, remote GPU build, model access,
cleanup or window reservation has occurred. A fresh exact-plan admission is
still required before the component runs; collect and release before analysis.

Grouped selector scoring closed — 2026-10-07 UTC: checkpoint e825dff3,
plan119bc361, admissionfc82491d at05:38:24.506912. Host-r1/r2 both pass
42 Debug/42 ASan/UBSan checks; all component build/test exits0 and four
artifacts collect5196e81d before05:39:19.793500 release c087ce07de0fc16d3b058223b3fde68383271da0be8333d85236c68fd5d94aca.
The release retires1898 identities/1513 groups, confirms KFD empty and
original CPU/four GPU leases free, seven model stat identities unchanged,
and exact canonical/main/remote receipts. Core notified before analysis.
No Q2 remote work, handle, waiter, reservation or cleanup remains. Component
result is a large regression; no model trial or provider promotion follows.

Exact partition selector closed — 2026-10-07 UTC: checkpointd12fa4c8/
planf7ac47ef, admission11edfaa8 at05:02:15.597681. Three component commands0
finish05:03:55.969861; four artifacts collect2a5a41c4 before05:06:57.034002
release7018e5b6cbc3eb2e4fc515400b092c6a5b774791187fe8132e70f027ddc0fc5f.
1880 IDs/1498 groups retired, KFD empty, original CPU/four GPU leases free,
seven model stats unchanged. Canonical/main/remote mirrors exact; Core notified
before analysis. No remote job/build/client/window/lease/handle/waiter/reservation
remains on .157/.161/.158/TB and no cleanup occurred.

All56 full masks match both the retained kernel and independent CPU sort;
16 cases include ties, sparse boundaries, clipped windows and subnormals.
All88 GPU event durations remain invalid; completed HIP-graph wall times apply.

| Synthetic C1 selector case | Retained median us | Partition median us | Time change |
|---|---:|---:|---:|
|32K |25.459|39.489|+55.108%|
|64K |33.269|38.499|+15.720%|
|128K |48.549|37.660|-22.429%|
|128K, all equal scores |138.387|63.959|-53.783%|

Preserve the36KiB candidate for deep contexts. It is not a whole-model decode
speedup or an unconditional default. Integration needs live-position dispatch
compatible with HIP graph reuse and explicit scratch lifetime/accounting.
Complete original native inputs still gate adoption; saved controls remain
unchanged. [All samples and checks](../config/q2-select-partition-results.json).


Attention V staging closed — 2026-10-07 UTC: checkpoint3fa26c59/plana72cf63b,
admission6c4631f4. Component0/0/0 finishes04:50:29.871938; four artifacts
collect42390a04 before04:50:51.277229 release7c5193f944c7e135e678b48bc62e2517d2c913c80e6215f4817a25f03ee7042b.
1869 IDs/1489 groups retired, KFD empty, original leases/models unchanged,
mirrors exact and Core notified before analysis. All30 output pairs exact;
12 sampled FP64 checks pass(max4.102e-6). Late V time changes+4.50%/+5.33%/
-1.74%/+0.66% at16/32/64/128K, with overlapping deep ranges. Keep current
model dispatch; no model trial. [Complete evidence](../config/q2-attention-v-stage-results.json).

Exact partition selector preparation — 2026-10-07 UTC: globalpreflight04:58:07
anchors7c5193f9; Core own non-use remains explicit. Host-r1 ends04:59:05 with
42 Debug/42 sanitizer checks, six exits0, seven collected artifacts0d503fa5.
The new component compares retained C1 selection against nine4096-block local
selections plus an exact merge over4608 candidate slots,36KiB scratch. Entire
masks are checked against a full host sort, including ties and sparse bounds.
Provider/model dispatch unchanged. Fresh admission required; no model/control
replay, .161/.158/TB use or cleanup is authorized by this preparation.


Attention V staging preparation — 2026-10-07 UTC: fresh Core own non-use and
global preflight04:47:11 anchor570f32f1. Host-r1 finishes04:48:19 with42 Debug
and42 ASan/UBSan checks, six exits0; seven artifacts collected(dd2bfbff).
Plana72cf63b binds339 fixtures for one new component comparing the two existing
WMMA V-loading schedules on2048-row shapes at16/32/64/128K, plus untimed tails.
Synthetic masks and sampled FP64 checks are component evidence only. Retained
provider and model dispatch stay unchanged. No saved model/control replay or
.161/.158/TB use. Fresh admission remains required before remote GPU build/run.


BF16 row-byte long-prefix closed — 2026-10-07 UTC: checkpoint77e4e41a/
plan071b49e1, admission5609b5ba at04:24:06.864097.64K finishes04:25:46.965569;
128K04:28:58.430222, four command exits0 and client/server0 per session.
10+10 artifacts collected(bb85f5fe/88b8fba6) before04:29:33.552682 release
570f32f14dd69e4e8cc2198995cc50d483ebbb18e224b212f1492189bdf10528.
1858 identities/1480 groups retired, KFD empty, original CPU/four GPU leases
unchanged/free, seven model stat tuples exact. Canonical/main/remote active/
ready mirrors match; Core notified before analysis. No remaining Q2 job,
client/build/handle/lease/window/waiter/reservation on .157/.161/.158/TB.
No model rebuild, control rerun or cleanup. Further GPU work needs new admission.

BF16 row-byte long-prefix preparation — 2026-10-07 UTC: fresh Core own
non-use and globalpreflight04:21:27.223240 anchor release91b98645. Host
q2-ple-row-bytes-long-host-r1 ends04:22:26.479409:42 Debug/42 ASan tests,
six zero exits and seven artifacts collected(d553c6d9). Plan071b49e1 binds335
fixtures and the exact candidate/server receipt for new64K/128K observations
only, with original preparations and cold-start CPU≤60°C. No model build,
old control rerun or .161/.158/TB reservation. Fresh admission still required.

BF16 exact-row model closed — 2026-10-07 UTC: checkpointddbba575/plan56c1948c,
admission7161cdc2 at04:14:06.178829. Six model commands0, client/server0,
finish04:17:28.124558; all12 artifacts collected(fddea32e) before release
04:17:50.486075 /91b986454fd6249ac605b9fb8bbe3108166e60ea9c002f6f502c7ee3b5b0ed8f.
1837 identities/1466 groups retired, KFD empty, original CPU/four GPU leases
unchanged/free and seven model stat tuples exact. All release mirrors match;
Core notified before analysis. New64K/128K follow-up requires a separate tested
plan/admission and reuses this candidate binary. No .161/.158/TB use or cleanup.

BF16 exact-row preparation — 2026-10-07 UTC: globalpreflight04:08:29 anchors
releasecb2b68d9,1821 identities/1454 groups retired, KFD empty, original CPU/
four GPU leases free and seven model stat tuples unchanged. Host-r1 finishes
04:09:20.350377 with42 Debug/42 sanitizer checks and six zero exits; seven
artifacts collected (archive403d308b). Plan56c1948c binds332 fixtures for one
new server with saved MMQ/client and original nine requests through32K.
No old control or full curve rerun, no cleanup, no .161/.158/TB reservation.
Checkpoint and fresh admission are still required before remote GPU build/run.

Long-prefix diagnostic closed — 2026-10-07 UTC: admissiona10f6c03 at03:46:54,
checkpointb97e4904/plan33078372. Four primary commands finish0 at03:48:47.737487;
the client completes and profiler flushes SQL, but the owned server requires
the existing30s shutdown kill (exit−9). All11 artifacts collect (archivee2d07308)
before release03:49:52.464972/cb2b68d917657404da7d011b0788cd8defdb10b5add1178e4466abc769f8d6f5.
1821 identities/1454 groups retired; KFD empty, original Core CPU/four GPU
leases unchanged/free, seven model stat tuples exact. Main/remote canonical,
active and ready mirrors match; Core notified before offline analysis. No job,
handle, window, reservation, waiter, restart or cleanup remains on .157/.161/
.158/TB. Further GPU work requires a new tested plan and fresh admission.

Long-prefix diagnostic preparation — 2026-10-07 UTC: fresh Core own non-use
and globalpreflight03:44:47 bind GPU release4a7c9768 plus CPUfixd80c7d2a.
Original leases/models unchanged, KFD empty and recorded processes retired.
Host q2-long-profile-host-r1 ends03:45:36.937094 with40 Debug/40 sanitizer
checks, six zero exits; seven artifacts collect (archive da51fd5b). The next
plan permits only saved-server kernel/HIP/copy attribution for original
preparations plus32711-token prefix. No rebuild, control throughput rerun,
full curve, cleanup or reservation on .161/.158/TB. GPU work requires the new
checkpoint and fresh window admission; Core's separate .161 work is independent.

Q8 compact component closure — 2026-10-07 UTC: checkpoint8f818b74 /planee23acb9,
admissiond4accb9b02:56:52.066589. New component ends02:57:16.983024 with exits
0/0/1; all four artifacts collect before02:57:50.129640 release4a7c9768d22ade5458adb6fe0fedf5eeb17bb91072f0260ccb723404c84439c5.
All1800 identities/1438 groups retire, empty KFD, original CPU/four GPU leases
free and seven model stat identities unchanged. Canonical/main/remote mirrors
match and Core receives closure before analysis. No model or saved control run.

The only subsequent work is CPU qualification of an oracle-boundary fix:
preflight03:02:47 anchors4a7c9768, host-r1 ends03:03:44.456994, Debug40/ASan40
pass/six zero exits. Seven artifacts collect before03:05:33.265859 closure;
seven additional identities/six groups retired, same empty KFD/free leases/
unchanged models. Host receipt d80c7d2a568c3dc936f4643bda3535a2b439946b9456b5cc425e539a9db07b0a
must accompany the prior GPU closure for the next window. No GPU qualification
or admission is inherited from this fix. No job/client/build/window/waiter/
reservation/handle/cleanup remains .157/.161/.158/TB.

Q8 compact preparation — 2026-10-07 UTC: Core confirms no own machine use
and that its campaign deferral affects Core only. Fresh globalpreflight02:54:39
anchors1d62a3a5, including the additional host-fix cohort a533e7e1. KFD empty,
original CPU/four GPU leases free, prior processes/groups retired and seven
model stat tuples unchanged. New .157 host-r1 finishes02:55:49 with39 Debug/
39 ASan checks and six zero exits; seven artifacts collected. Plan ee23acb9
binds318 fixtures for one new scalar Q8 component, no model/control/full-curve
rerun. Fixed-point parity remains paused. Checkpoint and fresh admission still
precede GPU work. Q2 owns no .161/.158/TB job or reservation; no remote cleanup.

Live-grid model closure — 2026-10-06 UTC: admission5f733e89 at22:10:33.221435,
checkpoint560b2e36/plan55bf5bcb. Six model commands0; launcher exits1 in its
postflight because the new MMQ receipt lacks `archive`. Original receipts are
preserved. Collection downloads all12 artifacts; separate read-only postflight
22:14:45 binds every artifact and unchanged original/copied archives, binaries
and model stats. No inference repeats to repair the receipt. Release
22:15:00.076488UTC /1d62a3a5f1535ae9fa317923b41c096507e25a0da0af49da27d933cca3a2e559
retires1782 identities/1423 groups, empty KFD and original CPU/four GPU leases
free; all seven model stat tuples unchanged. Mirrors match; Core notified
before analysis. No remaining job/client/build/window/waiter/reservation/handle.

Only a host regression gate follows the receipt fix: preflight22:18:08 confirms
1d62a3a5; host-r2 ends22:19:02 with39 Debug/39 ASan checks/six zero exits and
seven artifacts collected. Additional seven identities/six groups are absent
at22:20:25, with the same free original leases/models and empty KFD. This host
check does not admit another GPU window. No .158/.161/TB activity or cleanup.

Selector live-grid closure — 2026-10-06 UTC: checkpoint7609a4a3, plan5011e904,
HOST39+39 pass, admissionff730f0b at21:54:37.789176. Component0/0/0 completes
21:55:18.346225; four artifacts collect before21:56:42.312392 release
358b1fd01d73489857289961025ea15a18a33d94228970b18fb34070a6220e4a.
1766 identities/1411 groups retire; KFD empty, original leases and seven model
stat tuples unchanged. Main/remote mirrors match; Core notified before analysis.

Live-grid model preparation: Core refreshes own remote non-use; fresh global
preflight22:07:38.139564 anchors358b1fd0 and unchanged ownership/model identities.
New host-r1 ends22:08:32.141146 with39 Debug/39 ASan checks and six zero exits;
seven artifacts collect. Plan55bf5bcb binds313 runtime fixtures for one new
native full-prefill candidate through32K, no control rebuild/rerun or cleanup.
No GPU window is admitted by this preparation; checkpoint and fresh admission
remain required. Q2 has no job/window/handle on .158/.161/TB.

Selector query-pair closure — 2026-10-06 UTC: checkpoint3423f227, plan55aabb11,
HOST39+39 pass. Fresh Core own-non-use and global preflight precede admission
c7bc9ef7 at21:45:35.777614. Three component commands exit0; four artifacts
collect before release21:47:04.780034 /
f40710f4068d1c59100d3d88217924bb735fc77dccc14ada3eb2cfa8d8d3b44e.
All1755 identities/1402 groups retire; empty KFD, original CPU/four GPU leases
and seven model stat tuples unchanged. Main/remote canonical, active and ready
mirrors match; Core notified before analysis. No job/client/build/window/waiter/
reservation, model test, foreign termination or remote cleanup remains.

Q8 decode rows4 component closure — 2026-10-06 UTC: checkpoint958a079e,
plan327d416d, HOST Debug39/39+ASan39/39 and global preflight pass. Core own-non-use
is refreshed21:25. Admission f68733b6 at21:27:12.278947 permits only the new
component. Three commands exit0; four artifacts collect before verified release
21:28:17.275015 /f08fa953e51e0d9e8be414861152ca1f5654b45cbc09eed0d329dadda90c9f84.
All1744 identities and1393 groups retire, KFD is empty, CPU/four original GPU
leases and seven model stat tuples remain unchanged. Main/remote canonical,
active and ready mirrors match. Core is notified before numerical/performance
analysis. No Q2 job/client/build/window/waiter/reservation or restart remains.
No remote cleanup, saved control rebuild, model, Q4 or full curve was executed.

## Last HC-down collected and released — 2026-10-06 UTC

Admission21:04:25.680442UTC/3d94229e binds checkpoint0ff129bf and planb8733d35.
The sole component completes21:05:51.086228UTC with exits0,0,1; four artifacts
collect before21:06:24.281014UTC release
631f11176a2bac61a4228e9c40f3eb38a18a3e254208691c2a61e6f8fb2678de.
1726 identities/1378 groups retire, KFD empty, original leases/model stats
unchanged. Canonical/main/remote mirrors match; Core receives closure before
analysis. No Q2 job/client/build/lease/window/waiter/reservation/live handle or
cleanup remains remotely. The owner-requested fixed-point goal is paused.
Future128K optimization requires separate scoped qualification and admission.

## SSM closure and last HC component preparation — 2026-10-06 UTC

SSM collects four component/seven host artifacts before20:43:46.503068UTC
release8410ceb712d72e9bbc531cb49e49800062be3f476574cfd47a0fb61729388fe0.
1715 identities/1369 groups retire, KFD empty, original leases and model stat
tuples unchanged; canonical/main/remote mirrors match and Core receives closure
before analysis. No original-model SSM run follows its negative component.

Core fresh own non-use20:58:37UTC precedes global preflight20:59:46.255927UTC.
HC direct-weight host-r1 completes21:00:51.688499UTC,39 Debug/39 ASan checks,
six zero exits and seven collected artifacts. A new component-only checkpoint
and fresh admission gate the last fixed-point attempt. The owner then requests
pausing parity work and optimizing prefill/decode through128K. No remote cleanup,
saved model-control rerun, Q4 or .158/.161/TB use is authorized by this preparation.

## SSM resident host gate and frozen component — 2026-10-06 UTC

Core own non-use20:38:55UTC precedes global preflight20:40:04.456014UTC,
anchored to39a36b31. Original Core CPU/four GPU lease identities are free,
all retired processes/groups absent, KFD empty and seven model stat tuples
unchanged. q2-ssm-resident-host-r1 completes20:40:51.018910UTC with39/39 Debug
and39/39 ASan/UBSan, six zero exits and seven collected artifacts.

Plan6599fc47 binds287 fixture hashes and admits only the new synthetic SSM
projection/convolution component. No model arm or saved-control rerun belongs
to this window. A committed checkpoint and fresh global admission still gate
GPU work; complete collection and published closure precede analysis.

## HC-up original-model window collected and released — 2026-10-06 UTC

Admission20:23:29.598018UTC/2dac8465 binds checkpoint757501d9 and plan5b5d8ebe.
The sole new model completes20:28:23.543808UTC with four zero command exits.
All26 model+7 host artifacts collect before release20:29:30.363010UTC, SHA
39a36b31c64fb3d6dd54104ca3deee203ee2a513e3884946e63da43d05281398.
1704 recorded identities/1360 groups are retired; KFD is empty, original
Core CPU/four GPU leases are unchanged/free and seven model stat tuples exact.
Canonical/main/remote active+ready/release mirrors agree and Core receives
closure before model analysis. No Q2 job/client/build/lease/window/waiter/
reservation/planned window/live handle/restart/cleanup remains on .157/.158/
.161/TB. A future SSM trial requires its own host gate, plan and fresh admission.

## HC-up component collected and released — 2026-10-06 UTC

Admission20:13:37.783635UTC/557d07da binds checkpointb4d569e7 and plan90567dfa.
The component completes20:14:51.589540UTC with exits0,0,1. All68 component+7
host artifacts collect before release20:15:48.994636UTC, SHA
79baceeeada040899b48da044a7081f890d2447954624fff360fd7affcb5bc27.
1692 identities/1350 groups retire, KFD is empty, original Core CPU/four GPU
leases are free and seven model stat identities unchanged. Canonical/main/
remote active+ready/release mirrors agree; Core receives closure before analysis.

Core subsequently confirms fresh own non-use20:20:45UTC. Global preflight
20:21:09.738025UTC revalidates that closure, processes, leases, KFD and models
before the new model launcher's CPU host gate. No model window is inherited.

Model host q2-hc-up-short-chain-model-host-r1 completes20:21:56.874038UTC:
39/39 Debug and39/39 ASan/UBSan, six zero exits and seven collected artifacts.
Plan5b5d8ebe binds282 fixture hashes, the1029-file private provider and the
already collected component. Only q2-hc-up-short-chain-model-r1 is planned,
with original2048/TG128 parameters; fresh checkpoint/admission is required.

## HC-up short-chain host qualification — 2026-10-06 UTC

Core own non-use20:02UTC is followed by global preflight20:11:01.767820UTC,
anchored to whole640-chain releasecb652eb5. Original Core CPU/four GPU lease
identities are free, retired processes/groups absent, KFD empty and all seven
model stat tuples unchanged. Host q2-hc-up-short-chain-host-r1 completes
20:11:59UTC with39/39 Debug and39/39 ASan/UBSan; six command exits0 and all
seven artifacts collect before plan freeze90567dfa (276 fixture hashes).

The new plan admits only the synthetic ordinary/deferred HC-up short-chain
component. It has no model arm, reference rerun, Q4, curve or cleanup. GPU
admission still requires the new committed checkpoint and fresh global checks.
Finite comparison failures retain all timings; unsafe failures stop device
work. Collect and publish release before numerical/performance analysis.

## Whole640 chain collected and released — 2026-10-06 UTC

Admission19:25:15.088582UTC/f1fd3964 binds checkpoint8ffbbfc0 and plan07750330.
Component and model conclude19:26:05.170926 and19:31:36.996732UTC; all13 primary
commands exit0. All173 artifacts collect7+140+26 before release19:32:22.401464UTC,
SHA cb652eb5be2dccd340ba35a03c4aaa418de5c45994ea94616da85c8f4f29a136.
All1681 identities/1341 groups retire; KFD is empty, original Core CPU/four
GPU lease identities are free and seven model stat tuples unchanged. Main,
canonical and remote mirrors agree; Core receives closure before analysis.
No Q2 job/client/build/lease/window/waiter/reservation/planned window/live
handle/restart/cleanup remains .157/.158/.161/TB. Future GPU work needs a new
plan and fresh handover/admission; this release grants no inherited window.

## Whole640 integrated chain host qualification — 2026-10-06 UTC

Core confirms fresh own non-use19:21:36UTC. Global .157 preflight19:21:51UTC
binds previous release d4c60136, original CPU/four GPU lease identities,
retired processes/groups, empty KFD and unchanged seven model stat tuples.
New host-r1 ends19:22:55.209009UTC with39 Debug/39 ASan checks, six zero exits
and seven collected artifacts. The new plan permits only the mixed-chain
component and one original2048/TG128 candidate, reusing saved controls. Fresh
GPU admission remains required. Q2 has no .158/.161/TB job or reservation;
no cleanup, foreign action, dependency or service change is planned.

## Sixteen-wave whole640 collected and released — 2026-10-06 UTC

Fresh Core own non-use 18:51:53 UTC precedes admission 18:52:18.665845 UTC/
ab51c1a5, binding checkpoint 1138c6fb and plan e85d58ab. The only component
ends 18:52:53.499091 UTC with three zero exits. All 380 component/seven host
artifacts collect before release 18:54:18.937825 UTC/d4c60136. All 1665
identities/1328 groups retire, KFD is empty, original Core CPU/four GPU leases
are unchanged/free and seven model stat tuples remain exact. Mirrors agree;
Core receives closure before local analysis. No Q2 job/client/build/lease/
window/waiter/reservation/planned window/handle/restart/cleanup remains on
.157/.158/.161/TB. A future integrated model candidate needs a separate plan
and fresh admission; this release authorizes no further GPU work.

## Sixteen-wave whole640 preparation — 2026-10-06 UTC

Fresh global .157 handover 18:48:44 UTC binds fe9a9190, original Core CPU/four
GPU lease identities, empty KFD, retired processes/groups and unchanged model
stats. Core's r35 closure confirms its own non-use. New host-r1 ends
18:49:33.212355 UTC with 38+38 checks/six zero exits and seven artifacts
collected. Plan e85d58ab permits only the new sixteen-wave component;
fresh admission is still required. No Q2 .158/.161/TB use or remote cleanup.

## Whole640 component collected and released — 2026-10-06 UTC

Admission 18:32:31.450844 UTC/e50ef08f binds checkpoint 1f248ba6 and plan
3ac31b7b. The only component finishes 18:33:33.079489 UTC with three zero
exits; all 380 component/seven host artifacts collect before release
18:35:33.289603 UTC/fe9a9190. All 1654 identities/1319 groups retire, KFD is
empty, original Core CPU/four GPU leases are free and seven model stat tuples
unchanged. Canonical/main/remote mirrors agree; Core receives closure before
numerical/performance analysis. No Q2 job/client/build/lease/window/waiter/
reservation/restart/cleanup remains .157/.158/.161/TB. New sixteen-wave source
is local compiler preparation only, without another GPU plan or admission.

## Whole640 component preparation — 2026-10-06 UTC

Fresh .157 global handover at 18:28:34 UTC verifies final full-prefill release
9fffc2e2, retired identities/groups, empty KFD, original Core CPU/four GPU
leases and unchanged model stat tuples. Core confirms own .157 non-use while
its separately admitted r35 work uses .161; Q2 confirms own .161 non-use.
Prepare one new whole640 component, with host checks first. No model or curve
arm, saved model control rerun, remote cleanup or .158/.161/TB activity.
This preparation is not a GPU admission or reservation.
Host-r1 finishes 18:29:43 UTC with 38+38 checks/six zero exits and all seven
artifacts collected. Plan 3ac31b7b freezes 246 fixtures/four manifests; a new
GPU admission is still required.

## Full-prefill128K collected and released — 2026-10-06 UTC

The64K recovery completes17:22:48.588944UTC with4exits0/10artifacts. The first
128K startup fails at bind8000 before any model request;5artifacts collect before
17:25:45.149821UTC/354a0a54 release. Fresh17:27:02 handover verifies port8000
bindable and original ownership/model identities. The same tested runtime is
readmitted17:27:37.491708UTC/24b2ded5 for only128K under checkpoint3b268841.

Final128K ends17:29:46.391649UTC with4exits0, exact130925 tokens,64prefill calls,
zero cached tokens,10artifacts collected. Release17:30:32.435742UTC/SHA
9fffc2e21fd0cf419efa196dce55d320f03732bf5aad73ea3f3450b69b685085 retires1643IDs/
1310groups, KFD empty, original CoreCPU/fourGPU leases free, seven unchanged
model stat tuples. Canonical/main/remote mirrors agree and Core is informed
before local audit/plots. No Q2 job/client/build/CPU/GPU/lease/window/waiter/
reservation/restart remains .157/.158/.161/TB. No remote cleanup or further
GPU run is planned. Historical failures and all actual exits remain preserved.

## Full-prefill recovery preparation — 2026-10-06 UTC

The initial full-prefill arm stops17:13:53UTC at CPU98.125C during64K. Six full
prefixes through32K remain complete. Nine artifacts collect before release
17:15:45.334797UTC/46c4bae9:1617identities/1292groups retired, KFD empty, original
CPU/fourGPU leases free, seven model stat tuples unchanged; mirrors agree and
Core informed. Fresh handover17:19:35UTC revalidates closure. Prepare only the
unfinished64K/128K requests, in separate model sessions admitted below60C, with
no change to input tokens, kernels or98C stop. No .158/.161/TB use or cleanup.

## Full-prefill replay preparation — 2026-10-06 UTC

The earlier continuation run stops on owner correction: client/supervisor1,
server0, nine artifacts collected. Release16:59:59.556645UTC/b9c8f3f1 retires
1603identities/1282groups, empty KFD, original CoreCPU/fourGPU leases free and
seven model stat tuples unchanged; mirrors agree and Core is informed.
The owner then explicitly requests a complete-prefill test of latest optimized
Q2 without token changes. Core freshly confirms .157/.158 non-use17:08UTC;
Q2 handover17:09:25UTC verifies the latest release and original identities.
New full-input replay needs its own fresh admission; no .158/.161/TB use or cleanup.

## Original-capacity curve preparation — 2026-10-06 UTC

Core freshly confirms own .157/.158 non-use; its .161 AR/MTP work is separate.
Fresh .157 handover16:47:43UTC verifies release3e59f417, original lease identities,
retired processes/groups, empty KFD and unchanged model stat tuples. The requested
new128K Q2 curve uses original133760 capacity and saved binaries, without GPU
build or saved-control rerun. No .158/.161 use or remote cleanup. Fresh scoped
GPU admission remains required. Final host-r2 passes38+38 and ends16:52:27UTC;
all seven artifacts collect. Earlier host-r1 also passes and is retained for closure.

## Attention operator plan not scheduled — 2026-10-06 UTC

The changed benchmark conditions invalidate the historical comparison. The
attention operator plan remains a prepared record only, with no GPU admission
or component staging. Host-r1 is terminal and its seven artifacts are collected.
This workstream has no job, client, build, lease, reservation or waiter on
`.157`, `.158` or `.161`. Core was informed; the last GPU release remains
`3e59f417`. The subsequent preservation audit and documentation correction are
local file checks, with no remote execution or new performance measurement.

## Attention capacity host preparation — 2026-10-06 UTC

Core confirms .157/.158 non-use after its independent .161 r33 closure. Fresh Q2 handover15:55:53UTC verifies release3e59f417, original lease identities,1575 retired identities/1260 groups, empty KFD and seven unchanged model stat tuples. q2-attention-capacity-host-r1 concludes15:56:48UTC with38+38 checks, six zero exits and seven artifacts collected; no CPU child remains live. A subsequent single attention operator window needs fresh admission; no Q2 model/curve/Q4/.158/.161 use or cleanup is planned.

## Curve r3 collected and released — 2026-10-06 UTC

Admission14:23:54.860769 UTC/bfe0bdc9 binds8e1bc151/plan6ff6aa7f. Q2 ends14:44:11.729955 and UD15:02:58.711962; all12 model-command exits0 and30 model artifacts plus7 host artifacts collect. Release15:02:59.961437 UTC/SHA3e59f4175fec424ff6695121becf3c2f66228da89136ab5bd05ada39920cd664 verifies1575 identities/1260 groups retired, KFD empty, original Core CPU/four GPU leases free and seven model stat tuples unchanged. Mirrors publish successfully and Core receives closure before local performance analysis. No Q2 plan/job/client/build/CPU/GPU/lease/window/waiter/reservation/restart/cleanup remains .157/.158/.161. Core's proposed new Integer C17 work on .161 is separate; Q2 confirms own non-use. Sparse-WMMA capacity confounding is recorded in the curve report, not corrected during a frozen run.

## Curve r2 closed; headroom host-qualified — 2026-10-06 UTC

Admission14:06:34/2dad4459 binds1a94baad/d8041c76. Only Q2 initializes and fails the declared context limit; no model request runs, UD is not started. Its exact server PID/start/group is gracefully terminated after backendFAILED; the owning supervisor records the failure. Nine run artifacts collect before14:13:29.498735 UTC/SHA d866e817ee4ede438a13889d6728a47c9ca69a52a16dbe2c614b2da4adfcf2ae. All1550IDs/1242groups retired, KFD empty, original leases free/model stats unchanged; mirrors agree and Core receives closure. Fresh handover14:17:55 and host-r4's44+44/7collected artifacts bind the bounded host-capacity correction. Core confirms own non-use; no Q2 activity .158/.161 or cleanup. New GPU admission is pending.

## Curve r1 closed and retry host-qualified — 2026-10-06 UTC

Admission13:56:42/01c98d6a binds4f3f7b69 and42039592. Q2 stops at server CLI validation before inference; UD never starts. All7 host+9 run artifacts collect before release13:59:35.614171 UTC/SHA30872b71a8ef89cad6e7f531522af0faf52f677af2a7afbbdf76c8eb0a5fe5ef. All1535IDs/1230groups are retired, KFD empty, original CoreCPU/four GPU leases free and seven model stat tuples unchanged. Mirrors agree; Core receives closure before diagnosis. The closure model_inference field indicates declared arm scope, not actual inference. Fresh handover14:02:56 and host-r3's44+44/7collected artifacts qualify the timeout correction. Retry requires fresh admission; no cleanup or `.158/.161` activity.

## Parallel 256K curve host gate — 2026-10-06 UTC

Core confirms own `.157/.158` non-use; its `.161` work is separate. Fresh Q2 handover13:45:09 UTC revalidates release268296b2, original lease identities, retired groups, empty KFD and seven unchanged model stat tuples. New device-free host-r2 completes13:50:15 UTC with44+44 checks/six zero exits; all seven artifacts collect. The frozen curve plan permits two new native curves through256K, with no fixed-control rerun or numerical MMQ rebuild. Fresh admission is still required. No remote cleanup or `.158/.161` activity.

## Down null-contract released; parallel curve requested — 2026-10-06 UTC

All37 artifacts collect by13:23:06 UTC before release13:23:10.728744 UTC/SHA268296b23c5803b332dd20ff1dc15383a8ee299332ae1ec4571e2448d22b107a. All13 primary exits0;1516 identities/1215 groups retired, KFD empty, original CPU/four GPU leases free and seven model stat tuples unchanged. Canonical/main/remote mirrors agree; Core informed before analysis. No own remote job/window/lease/waiter/reservation/restart/cleanup remains .157/.158/.161. Core freshly confirms .157/.158 non-use and separately admits .161 build r31; Q2 confirms non-use .161. The user requests a new256K curve concurrently with continued fixed-point analysis. That request permits preparation, but a fresh scoped admission is still required before GPU build/run.

## Down null-contract preparation — 2026-10-06 UTC

Core freshly confirms its own .157/.158 non-use. Global .157 checks at 13:13:18 UTC bind previous release 497f5d32, retired processes/groups, empty KFD, original Core CPU/four GPU leases and unchanged model stat tuples. Host 37+37 ends 13:14:38 UTC and seven artifacts collect. The frozen plan permits only one new component and one unchanged original model. No GPU admission or reservation at preparation; no remote cleanup.

## Fixed down window released — 2026-10-06 UTC

Admission12:53:07 UTC /ae6bb5d7 binds checkpointd803a8e8 and plan55db2eb5. Component and model terminate with13 primary exits0;37 artifacts collect7+4+26. Release13:01:06.984319 UTC /497f5d32 retires1500 identities/1202 groups, KFD empty, original Core CPU/four GPU leases free and seven model stat tuples unchanged. Canonical/main/remote mirrors agree; Core is informed before analysis. No Q2 job/client/build/lease/window/waiter/reservation/restart/cleanup remains on .157/.158/.161. The null-argument down draft is local compiler work only, with no provider or runtime plan.

## Fixed Q2 down preparation — 2026-10-06 UTC

Fresh .157 checks at 12:49:00 UTC bind previous 962b229f with retired identities/groups, empty KFD, unchanged original leases and model stat tuples. Core confirms own .157/.158 non-use after its separate .161 closure. New host 37+37 ends 12:49:53 UTC; seven artifacts are collected. The frozen plan permits one component with 132 guarded pairs/five timed-buffer replays and one unchanged original2048/tg128 model. No GPU admission at preparation; no remote cleanup or control rerun.

## HC raw-Q8 model window released — 2026-10-06 UTC

Admission 12:32:55 UTC / 83f66903 binds checkpoint be867224 and plan 93d5c661. The only model ends 12:37:41 UTC; all ten host/model exits pass and 33 artifacts collect. Release 12:38:34.376132 UTC / 962b229f retires 1484 identities and 1189 groups, with empty KFD, original CPU/four GPU leases free and seven model stat tuples unchanged. Canonical/main/remote mirrors agree and Core is informed before analysis. No Q2 job/client/build/lease/window/waiter/reservation remains on .157/.158/.161. No remote cleanup. The new down specialization is local compiler preparation only.

## HC raw-Q8 integration preparation — 2026-10-06 UTC

Fresh .157 checks at 12:29:13 UTC bind release f2eb2ccb, original lease identities, retired processes/groups, empty KFD and unchanged model stat tuples. Core reports own .157/.158 non-use while working separately on .161; Q2 remains absent from .161/.158. Host 37+37 checks end 12:30:26 UTC and all seven artifacts collect. The frozen plan permits only one new original 2048/tg128 model, reusing existing component/control evidence. No GPU admission or reservation at preparation. No remote cleanup.

## IQ2 compact-table window released — 2026-10-06 UTC

Admission12:04:16/5eaa5c84 binds checkpointf9bf1eb2/plane0b16a41. One component
and one original-model trial terminate;13 primary exits0 and37 artifacts
collected7+4+26. Release12:10:53.013118UTC/f2eb2ccb retires1472 IDs/1179 groups,
empty KFD, original Core CPU/four GPU leases unchanged/free and seven model
stat tuples unchanged. Canonical/main/run/remote mirrors agree; Core receives
closure before analysis. No Q2 job/client/buildCPU/GPU/lease/window/reservation/
waiter/handle/cleanup remains .157/.158/.161. Table+DPP remains local compiler
probe only; no provider/selector/model plan/admission.

## IQ2 compact table reuse preparation — 2026-10-06 UTC

Fresh global .15712:01:18 binds previousdf016d3a, retired identities/groups,
empty KFD, original Core CPU/four GPU leases and model stat tuples unchanged.
Core confirms own .157/.158/.161 non-use; separate work remains host-only.
Host36Debug/36ASan ends12:02:59UTC; seven artifacts collected. Freeze174
fixtures/six manifests/1029 provider files for one new component and one
original2048/tg128 model. No GPU admission or saved control rebuild/rerun at
preparation. No Q4/full curve or remote cleanup.

## IQ2 DPP commit window released — 2026-10-06 UTC

Admission11:51:36/a6abdc5b binds checkpointd35fabde/plan310dd77b. One component
and one original-model trial terminate;13 primary exits0 and39 artifacts
collected7+6+26. Release11:57:35.425344UTC/df016d3a retires1456 IDs/1166 groups,
empty KFD, original Core CPU/four GPU leases unchanged/free and seven model
stat tuples unchanged. Canonical/main/run/remote mirrors agree; Core receives
closure before analysis. No Q2 job/client/buildCPU/GPU/lease/window/reservation/
waiter/handle/cleanup remains .157/.158/.161. Compact-table reuse remains only
local preparation; no new model plan/admission.

## IQ2 DPP commit preparation — 2026-10-06 UTC

Fresh global .15711:49:21 binds previous56ab4a49, retired identities/groups,
empty KFD, original Core CPU/four GPU leases and model stat tuples unchanged.
Core reports own fresh .157/.158/.161 non-use11:53UTC. Host36Debug/36ASan ends
11:50:40UTC; all seven artifacts collected. Freeze167 fixtures/six manifests,
1029 provider files for one new component plus one original2048/tg128 model.
No saved control rebuild/rerun, Q4 or full curve. No GPU admission at freeze.

## Fixed IQ2 bounds window released — 2026-10-06 UTC

Admission11:29:59.884588UTC/99dc5c07 binds checkpoint44ae768e, plan7c2491f2,
one component plus one original exact2048/tg128 model. Host36+36/component/model
13 primary exits0, terminal model11:35:47UTC; all37 artifacts collected7+4+26.
Release11:36:23.473824UTC/56ab4a49 retires1440 IDs/1153 groups, empty KFD, original
Core CPU/four GPU leases unchanged/free and seven original model stat tuples
unchanged. Canonical/main/run/remote mirrors agree and Core receives closure
before local analysis. No Q2 job/build/client/lease/window/reservation/waiter/
restart/cleanup remains .157/.158/.161. A new DPP source hypothesis is local-only
and has no GPU plan/admission or reservation. Saved controls remain unchanged.

## Fixed IQ2 bounds preparation — 2026-10-06 UTC

Fresh global .157 closure11:27:30UTC binds previous40974980, retired identities/
groups, empty KFD and original Core CPU/four GPU leases/model stat identities.
Core reports fresh own .157/.158 non-use11:28UTC; its separate .161 AR work
permits no interleaving/adoption. New no-model host-r1 concludes11:28:28UTC with
36+36 checks/six exits0 and seven artifacts collected. Freeze160 fixtures/six
manifests/1028 provider files for one new component plus one original model.
No new GPU window/lease/reservation/waiter is admitted at this preparation stage.
All saved comparisons and original timing remain unchanged; no remote cleanup.

## IQ2 sign arithmetic window released — 2026-10-06 UTC

Admission11:14:26.631807UTC/4ac46b4d binds checkpoint0566d2f0 and one component+
one original model at exact2048/tg128. Each takes original four GPU leases;
Core confirms separate .161 work and no .157 interleaving. All13 host/component/
model commands exit0; terminal model11:20:12UTC. All39 final artifacts collect.
A premature local snapshot and failed collection overwrite are preserved;
final collection succeeds, with no inference rerun or remote cleanup.

Release11:21:43.043192UTC/40974980 retires1424 identities/1140 groups, empty
KFD, original Core CPU/four GPU leases unchanged/free, seven original model
stat tuples unchanged. Canonical/main/run/remote mirrors exact and Core informed
before local analysis. No Q2 job/build/client/lease/window/reservation/waiter/
restart/cleanup remains .157/.158/.161. Next IQ2 fixed bounds is local-only;
no new window/plan/admission is implied by this release.

## IQ2 half-byte sign arithmetic preparation — 2026-10-06 UTC

Core reports11:09UTC no own CPU/GPU/client/build/lease/reservation/waiter on
.157/.158/.161. Fresh global check11:11:23UTC binds previous6b3c8f27 release,
1408 identities/1127 groups retired, empty KFD, all original Core CPU/four GPU
leases unchanged/free and seven original model stat tuples unchanged.
New no-model .157 host-r1 passes36+36 at11:12:21UTC and all seven artifacts
collect. Plan freezes153 tested fixtures/six manifests/1028 provider files.
One new IQ2 component then one fixed exact2048/tg128 model is prepared but not
admitted. All saved comparisons remain unchanged. No GPU job/window/lease or
reservation starts at this stage; no remote cleanup or foreign mutation.

## Ordinary RMS model window — 2026-10-06 UTC

Fresh Core own non-use and the original Core closure/CPU lease revalidate
10:34:54UTC. The corrected host passes36+36 at10:37:43UTC; two previous CPU
failures and all three capsules collect. Freeze146 fixture hashes/six manifests
and1028 provider files. Admission10:39:08.355659UTC/8e74c3d2 from27506424 binds
checkpoint6e52db83, original Core CPU+four GPU leases,1403 IDs/1123 groups absent,
empty KFD and seven unchanged model stats. Only one new original-Q2 ordinary
RMS exact2048/tg128 model-r1 is admitted; saved controls/component are reused.

The model concludes10:43:59.332986UTC with four exits0; all26 artifacts collect.
Release10:44:44.338440UTC/6b3c8f27 retires1408 IDs/1127 groups, empty KFD and
original leases/model stats unchanged. Canonical/main/run/remote mirrors agree;
Core is informed before local numerical/performance analysis. No owned remote
job, build, client, lease, window, waiter, reservation, restart or cleanup remains
on .157/.158/.161. This release admits no next Q2 run.

Earlier dated coordination entries below describe historical stages.

Latest Q2 .157 release2026-10-06T10:17:30.469914UTC, SHA27506424d933e66e9db292653d130a713dac5d8c03d8f9cb05d169e1e10c3d92. RMS host36+36/component[0,0,0] terminate and all seven host/four component artifacts collect before release.1388 identities/1111 groups retired,KFD empty,four original GPU leases/Core CPU lease unchanged/free,seven model stat tuples unchanged; canonical/main/remote mirrors exact. Core receives closure before local analysis. No own .157/.158/.161 job/build/client/lease/window/waiter/reservation/restart or remote cleanup remains. New ordinary-only source preparation is local and has no admission/model plan. Any model run needs fresh separate scoped admission from27506424. [Release](../config/q2-hc-norm-owner-window-release.json), [results](Q2-HC-RMS-OWNER-RESULTS.md).

RMS-owner CPU host36+36 finishes10:13:05.879520UTC and collects all seven artifacts. Fresh root .157 non-use and original Core lease/identities/groups,KFD and dcb9d12a registry revalidate10:06:19UTC. Frozen component-only plan binds140 current host-tested files/eight manifests and the unchanged1027-file provider. No new GPU admission, job, lease, window, waiter or reservation exists yet. [Plan](../config/q2-hc-norm-owner-plan.json).

Latest Q2 `.157` release **2026-10-06T06:15:12.481241UTC**, SHA
`dcb9d12ad196f37fe25b3c8a392735823f028bca953059f2148f0068b708e63e`.
HC host35+35/component-only work terminates and collects124 component artifacts
before release. GPU command exits[0,0,1] retain a safe numerical rejection and
all timings. All1377 historical/current identities and1102 groups retire,
KFD is empty, original four GPU leases/Core CPU lease are unchanged/free and
seven model stat tuples unchanged. Canonical/main/remote mirrors agree; Core
receives closure before analysis. No owned job/build/lease/window/waiter/
reservation/restart or remote cleanup remains. The component plan has no model
arm; further GPU work needs a fresh scoped admission from dcb9d12a.
[Results and exact scope](Q2-HC-INJECTION-REUSE-RESULTS.md),
[release](../config/q2-hc-inject-reuse-window-release.json).

Reconnection06:06:12UTC: original Core CPU lease/identities/groups and empty
KFD/previous release registry revalidate. Core fresh own non-use06:07/06:08UTC.
New HC CPU r1 failure and r2/r3 checks terminate and collect independently;
current r3 passes35+35 at06:11:42UTC. Frozen component-only plan binds both
historical CPU receipts for retirement in addition to current host/Core and
supplemental registry identity. Four GPU leases/model stats/thermal and fresh
window admission still gate any GPU build/run. No current GPU reservation,
window, waiter, cleanup or foreign process termination.

Latest HC handover r4 terminates2026-10-06T05:32:30.892575UTC with SSH255/No
route to host before connection. No remote job/build/model/window/lease/
reservation/waiter or staging starts. Previous release e64145d6 is unchanged
historical evidence, not current global availability. Three consecutive goal
turns establish the same required-machine network blocker; new admission waits
for reconnection and fresh ownership checks. [Audit](Q2-NETWORK-BLOCKED.md).

HC handover checks r1/r2/r3 all terminate locally with SSH255/No route to host
before connection. No staging, host/build/model, lease, reservation, window or
waiter starts. Core freshly confirms its own non-use of `.157`; this does not
establish current KFD/global availability. Last release e64145d6 below remains
historical. New component-only freeze/controller/phase tools are preparation;
actual host35+35, original lease/global/registry revalidation and admission are
required on reconnection. No model arm or borrow adoption is authorized by
that component plan. [Prepared sequence](Q2-HC-QUALIFICATION-PREPARATION.md).

Latest Q2 `.157` release **2026-10-06T04:27:46.757600UTC**, SHA
e64145d666ce7ebcd470a7587a54979d6b11c8c909b073cc639c3d8071a652db.
Down host34+34/component/model terminate and collect37 artifacts before
release;13 primary command exits0. Fresh admission follows original Core
closure04:12:44UTC,four unchanged leases,retired processes/KFD/model stats.
Release retires1351 primary/historical identities/1081 groups,KFD empty,
four original leases free and seven model stat tuples unchanged. Supplemental
registry CTest1/1 CPU identity226288/start182590583/group226288 separately
revalidates retired04:27:36UTC. Canonical/main/remote mirrors agree. Core
receives closure before local model analysis. No Q2 process,build,lease,
waiter,reservation,restart,cleanup or DS4 mutation remains. HC input-reuse
compiler probes are local only; future GPU work needs fresh coordinated admission.
[Release](../config/q2-down-register-palette-v2-window-release.json),
[final audit](../config/q2-down-register-palette-final-audit.json).

Reconnection04:09UTC: fresh original Core CPU lease/closure and retirement,
empty KFD and57b67078 GPU-release registry revalidate. New down r2 host34+34
completes04:10:50UTC, six exits0/seven collected artifacts. Its newly frozen
helper also rechecks the old r1 CPU receipt/retirement. No GPU admission or
reservation exists yet; next original-lease/model-stat checks gate that action.
Root's fresh `.157` non-use remains in force. All r1 transport failures remain.

Current Q2 state: no GPU/CPU job, build, lease, waiter or reservation on `.157`.
The down register-palette host33+33 cohort finishes/collects03:42:10UTC, with
six exit0 commands and7 verified artifacts. The later admission SSH exits255
on connection timeout; attempted dependent publication exits1 and component
SSH exits255/no-route. Neither SSH establishes a remote connection, and no
GPU window/build/component/model starts. All failed local transports are
terminal and preserved. Subsequent read-only probes remain no-route255.
Core freshly confirms non-use `.157`, including04:04UTC closure of its separate
`.161` jobs. Last verified `.157` release remains03:31:16UTC/57b67078; network
unreachability is not a fresh global-closure proof. No foreign process is stopped.

New phase-helper/34+34 host scope and r2 cohort recipes are preparation only.
On reconnection, revalidate Core closure, registry, original lease identities,
model stat identities and KFD before admitting any GPU work. Reboots must not
silently rebind old inodes/receipts. A dependent phase requires a frozen active
receipt and successful remote check; existing failed cohorts remain immutable.
HC mix/injection reuse is compiler-only and has no production selector or GPU
admission. Retained provider/model binaries and public C17 contracts remain.
[Status and classified failures](Q2-TARGET-PRIORITIES.md).

Latest Q2 window: IQ2 register-stage releases .157 at2026-10-06T03:31:16.929649UTC,
receipt SHA57b67078e073f09c2aeb73b2ed2f6c288781131029c8267b840d6bcc77b2f04b.
Fresh Core non-use and client closure were revalidated before admission. New
host33+33/component/model all terminate and are collected before release;
13 actual command exits0,37 artifacts verify.1328 identities/1062 groups
are absent, KFD empty, all four original leases free and seven model stat
identities unchanged. Canonical/main/remote release-active-ready mirrors agree.
Core received closure before local analysis. No Q2 job, build, lease, waiter,
reservation or restart remains; no cleanup or DS4 changes occurred. The next
Q2-down drafts are local compiler-only probes and have no GPU admission.
[Release](../config/q2-iq2-register-stage-window-release.json),
[final audit](../config/q2-iq2-register-stage-final-audit.json).

Tail16 host33+33 completes .157 at2026-10-06T02:41:48UTC and is collected.
IQ2 tail16 releases .157 at2026-10-06T02:57:24.367920UTC,
SHA256b7da267d9739b263a8ed46a5592246d143e3ea1ab127c99bcbfaae1c1e23a46f.
Fresh Core closure02:47:37UTC precedes admission02:47:56UTC fromc3beda38.
Host33+33, component and original2048/tg128 model are terminal and collected
before release:13 zero runtime exits/37 verified artifacts. Closure verifies
1312 retired identities/1049 groups, empty KFD, four unchanged free original
leases and seven unchanged model stat tuples. Canonical/main/remote mirrors
agree; Core receives closure. No Q2 job/build/client/waiter/reservation,
restart, remote cleanup or future GPU admission remains. New work needs a
fresh coordinated window. [Results](Q2-IQ2-TAIL16.md).

Current-routing-v2 releases .157 at2026-10-06T02:29:27.961448UTC,
SHA2565f4d8c1374b0b462c353afa708e27cbc0176083536920047b376b2df52574f3c.
Fresh Core closure02:28:03UTC precedes admission02:28:22UTC from4b991c0c.
Host32+32 and diagnostic finish and collect before release. All1296 identities
and1036 groups are retired, including the debugger inferior's separate group;
KFD is empty, four original leases are unchanged/free and seven model stat
tuples unchanged. Canonical/main/remote release-active-ready mirrors agree;
Core receives closure. No job/build/waiter/client/reservation or cleanup remains.
Future GPU work requires fresh admission. The initial failed attempt and its
releasec90966bb remain intact. [Audit](../config/q2-current-routing-final-audit.json).

Routing r1 is retained as an orchestration failure: GDB launched an owned
child in a separate process group, rejected by the original group-only check.
Release02:23:11UTC/c90966bb confirms empty KFD and free unchanged leases.
The diagnostic-only correction recognizes groups within its private session,
pins identities with pidfd for shutdown and still rejects foreign sessions.
New .157 host32+32 includes real GDB under the supervisor and all passes.
No inference or speed improvement is established by these host checks.

Current-routing host32+32 completes at2026-10-06T02:18:58UTC and is collected.
Fresh Core closure02:18:11UTC confirms non-use, empty KFD and prior release
cf9f3b99 unchanged. No GPU admission yet. The planned96 host reads use the
saved1585 executable without rebuild; no control performance rerun.
[Plan](../config/q2-current-routing-plan.json).

IQ2 four-wave releases .157 at2026-10-06T02:04:37.758289UTC,
SHA256cf9f3b99ded9b5012145a111dad5722347cead379fc7f675c89b62276b05835c.
Fresh Core closure01:55:10UTC precedes host31+31 and admission01:58:26UTC
from579c377. Core explicitly reconfirms persistent non-use. Host/component/
model finish and collect before release:13 exits0/37 artifacts. Closure verifies
1274 retired identities/1018 groups, empty KFD, four unchanged free leases and
seven unchanged model stat tuples. Canonical/main/remote release-active-ready
mirrors agree; Core receives closure. No job/build/client/waiter/reservation,
restart or cleanup remains. Further GPU work requires fresh admission.
[Release](../config/q2-iq2-four-wave-window-release.json),
[audit](../config/q2-iq2-four-wave-final-audit.json).

SSM channel-bounds releases .157 at2026-10-06T01:36:46.129727UTC,
SHA2568ffd9efb36cf38885a4e9a49a1daa4dafadfd15e8892e591e66c92675ed54f11.
Fresh closure01:29:38UTC precedes admission01:29:56UTC from7682a9c. New host,
component and model are terminal and collected:13 exits0/37 verified artifacts.
Release verifies1258 retired identities/1005 groups, KFD empty, four unchanged
free leases and seven unchanged model stat tuples. Canonical/main/remote
mirrors agree; Core receives closure. No Q2 job/build/client/lease/waiter/
reservation, restart or cleanup remains. Further GPU work needs new admission.
[Release](../config/q2-ssm-channel-bounds-window-release.json),
[audit](../config/q2-ssm-channel-bounds-final-audit.json).

SSM channel-bounds host31+31 completes on .157 at01:27:38UTC, is collected and
bound to its new runner/source plan. Core confirms persistent non-use .157;
fresh closure, registry, KFD and four-lease admission remain mandatory before
any GPU build/run. Latest release remains7a3722f3. No host process is scheduled
to restart, and no cleanup or model/control mutation is performed.
[Plan](../config/q2-ssm-channel-bounds-plan.json).

Counter calibration r2 releases .157 at2026-10-06T01:04:20.298495UTC,
SHA2567a3722f3ee8aa1b318131a33087f6d504974880e8dca5c9a5e9ed54d8b77f7a5.
Fresh handover revalidation01:02:47UTC precedes admission01:03:12UTC from
checkpoint22ebaf7. Host31+31 and standalone calibration complete and collect:
12 primary commands exit0/26 artifacts; no model is loaded. Release verifies
1242 retired identities/992 groups, empty KFD, four unchanged free leases and
seven unchanged model stat tuples. Canonical/main/remote mirrors agree; Core
receives closure. No Q2 job/build/client/lease/waiter/reservation, restart or
cleanup remains. Future profiling needs new admission. The initial compiler
failure was separately collected/released at00:59:26UTC, SHAd39fb71c.
[Release](../config/q2-counter-calibration-v2-window-release.json),
[calibration](Q2-COUNTER-CALIBRATION.md).

After compact-LDS releasea47f405b, the retained-counter audit performs only
read-only .157 file collection and ELF metadata inspection. No GPU runtime,
profiler session, remote build, lease, waiter or reservation is started.
Core confirms persistent non-use .157 at local checkpointa24875fe; this does
not itself admit a future GPU run. A proposed calibration requires fresh
coordination and lease admission. No cleanup or model access occurs.
[Audit](Q2-RETAINED-COUNTERS.md),
[bound evidence](../config/q2-retained-counter-capabilities.json).

Compact-LDS SSM releases .157 at2026-10-06T00:30:45.862213UTC, SHA256
a47f405b1f4624e30efab76eba4d5ad1968498fccfe623dd7804ac60e8dc8abd.
New component/model are terminal and collected: seven exits0/30 artifacts;
earlier host30+30 is explicitly reused after102-fixture/archive verification.
All1219 recorded identities/973 groups are retired, KFD empty, four original
leases unchanged and free, seven model stat tuples unchanged. Canonical/main/
remote mirrors agree and Core receives closure. No Q2 job/build/client/lease/
waiter/reservation, restart or cleanup remains. Future GPU work requires fresh
admission. [Release](../config/q2-ssm-compact-lds-window-release.json),
[final audit](../config/q2-ssm-compact-lds-final-audit.json).

Q2 compressed expert cache releases .157 at2026-10-06T00:15:46.954550UTC,
SHAa94c8b81e150641423391f00620a68caa635575cf454245389fd39a866ec0df5.
Primary host/component/model are terminal and collected:13 exits0/37
artifacts; preliminary host adds six exits0/seven artifacts. All1210 recorded
identities/966 groups are retired, KFD empty, four unchanged leases free and
seven model stat tuples unchanged. Canonical/main/remote mirrors agree;
Core receives closure. No Q2 job/build/client/lease/waiter/reservation,
restart or cleanup remains. Any further GPU work requires fresh admission.
[Release](../config/q2-compressed-cache-window-release.json),
[final audit](../config/q2-compressed-cache-final-audit.json).

Q2 FP16 mirror window releases .157 at2026-10-05T23:48:42.989734UTC,
SHA14c2b9bb927888df9167a81e9afc91fa46176ed7b02524587cefd24e322e4ce4.
Host/component/model terminal and collected:13 exits0/37 artifacts.
All1187 recorded identities/947 groups retired, KFD empty, four unchanged
leases free, seven model stat tuples unchanged, mirrors exact; Core notified.
No job/build/waiter/reservation or cleanup remains. The corrected antirez/ds4
compressed-cache task is local preparation and requires fresh GPU admission.
[Final audit](../config/q2-expert-cache-final-audit.json).

Shared-down BN64 releases .157 at 2026-10-05T23:13:40.480692UTC, SHA256
`973388223cae971705e3027fd281af760ee38bce247c2468848b89a88055a6e9`.
Host/component are terminal and collected: nine exit0 commands/11 artifacts.
All 1171 recorded identities/934 groups are retired, KFD empty, four unchanged
original leases free, seven model stat tuples unchanged. Canonical/main/remote
release-active-ready mirrors agree and Core receives closure. No Q2 job,
build, waiter, reservation, restart or cleanup remains. Compact-LDS preparation
grants no GPU admission; a fresh coordinated observation is required.
[Release](../config/q2-shared-down-n64-component-window-release.json),
[final audit](../config/q2-shared-down-n64-component-final-audit.json).
Shared-down component releases .157 at 2026-10-05T22:59:58.189609UTC, SHA256
`c4efdddb7bad7a90977ef0d4fe09a70dc18f8916a81562156126a3a945179122`.
Admission 22:58:57.751850UTC from 677bba9 follows fresh prior release fc00b067,
persistent Core non-use and new host 27+27 completion. Host/component are
terminal and collected: nine exits 0 / 11 verified artifacts. Release verifies
1160 retired identities/925 groups, empty KFD, four unchanged original leases
free and seven unchanged model stat tuples. Main/remote/canonical release-active-
ready mirrors agree and Core receives closure. No Q2 job/build/client/lease/
waiter/reservation, restart or cleanup remains. The next 64-token source is
local preparation only and grants no future admission.
[Release](../config/q2-shared-down-component-window-release.json),
[final audit](../config/q2-shared-down-component-final-audit.json).

Fixed-bounds SSM releases .157 at2026-10-05T22:47:04.899994UTC, SHA256
`fc00b067802482077ab97819fc02547a1fdbd055ea5066dbfe58c5c4391c08cd`.
Admission22:39:22.358626UTC from72b4473 follows previousrelease81d7fcbb and
persistent Core non-use. The new component and model are terminal and collected:
seven new exits0/30 new artifacts; host27+27 is explicitly reused. Release
verifies1149 retired identities/916 groups, empty KFD, four original lease
inodes unchanged and free, and seven unchanged model stat tuples. Canonical,
main and remote release-active-ready mirrors agree; Core receives closure.
No Q2 job/build/client/lease/waiter/reservation, restart or cleanup remains.
Any following GPU campaign requires fresh admission.
[Release](../config/q2-ssm-fixed-bounds-window-release.json),
[final audit](../config/q2-ssm-fixed-bounds-final-audit.json).

Fixed-M/K SSM releases .157 at2026-10-05T22:31:03.357917UTC, SHA256
`81d7fcbbe2aea754bbd4bc8acdc044a03275406f15099e2d057695a1333d805a`.
Admission22:25:10UTC from94331f2 follows fresh release22289680 and persistent
Core non-use. Host27+27 is reused with90 byte-identical fixtures, verified raw
artifacts and remote result hash. New component/model terminate and collect:
seven new exits0/30 new artifacts, separate from earlier host evidence.
Release verifies1140 retired identities/909 groups, empty KFD, four unchanged
original lease inodes free and seven model stat tuples unchanged. Canonical/
main/remote release-active-ready mirrors agree; Core receives the closure.
No Q2 job/build/client/lease/waiter/reservation, restart or cleanup remains.
Any following candidate requires new admission.
[Release](../config/q2-ssm-fixed-shape-window-release.json),
[final audit](../config/q2-ssm-fixed-shape-final-audit.json).

SSM pingpong releases .157 at2026-10-05T22:17:43.200520UTC,SHA256
`22289680bc658145644a707475f43b42c819fe4f9a6c5181a65699cc0eff4078`.
Admission22:11:58UTC fromc75e03e follows verified Core CPU closure/non-use and
previousrelease413de339. Host27+27, component and original2048/tg128 model are
terminal and collected before release:13exits0/37artifacts.1131 identities/
902 groups are retired,KFD empty,four original lease inodes free and seven
model stat tuples unchanged. Canonical/main/remote release-active-ready mirrors
agree; Core receives the release. No Q2 job/build/client/lease/waiter/reservation,
automatic restart or cleanup remains. Any next candidate requires fresh admission.
[Release](../config/q2-ssm-pingpong-window-release.json),
[final audit](../config/q2-ssm-pingpong-final-audit.json).

SSM pingpong revalidation at 2026-10-05T22:10:24.301780 UTC confirms the
original Core client processes/groups retired, CPU lease52/4486194 free,
empty KFD and latest GPU release413de339 unchanged. Core's explicit non-use
persists. Host q2-ssm-pingpong-host-r1 starts; no GPU admission is claimed by
that observation. The applied runtime and frozen90/10 plan require their own
fresh four-lease admission before component/model work. Evidence is preserved
in evidence/q2-ssm-pingpong-runtime-preparation/core-handover-r2-*.

SSM row-group window releases at2026-10-05T21:55:33.594774UTC,
SHA256 `413de339b4bacb22e34cb5c0221535dca0831ada6a1b7e4c2b074d9b4d1e3d99`.
Core's actual CPU closure21:45:02UTC and explicit non-use handover precede
Q2 revalidation21:47:02UTC and admission21:48:54UTC. Closure receipt
`terminal-full-client-stop-closure-r16.json` SHA1141a001a8ca79f85c266f8710170bca1ead77009fa3bbc6b3b6ac94ae7fc2b9
belongs to Core; Q2 changes none of its artifacts, processes or containers.
The unchanged GPU registry releaseb9e05fd2 is verified before admission.
Host27+27, one new SSM component and one original2048/tg128 model finish and
collect:13 exits0/37 verified artifacts. Release verifies1115 retired process
identities/889 groups, empty KFD, four free original leases and seven unchanged
model stat tuples. Canonical/main/remote release/active/ready mirrors agree;
Core receives the closure. No Q2 job/build/client/lease/waiter/reservation,
automatic restart or cleanup remains. Future variants require fresh admission.
[Release](../config/q2-ssm-row-group-window-release.json),
[final audit](../config/q2-ssm-row-group-final-audit.json).

Read-only2026-10-05T21:33:40.108179UTC confirms original Core-19
supervisor20794/start179631020 and runner20860/start179631128 alive in their
original groups. KFD remains empty. The SSM follow-up analyzer and synthetic
parser/saved-log tests are local only; no Q2 remote host/build/client/lease/
waiter/reservation/cleanup occurs. The first row-group campaign88/5/helper
remains frozen, and the later runtime patch remains unapplied. Actual CPU,
children, containers and lease closure plus fresh handover remain required.
Observation: `evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r12-*`.

Read-only2026-10-05T21:25:55.411855UTC verifies the same Core-19
supervisor20794/start179631020 and runner20860/start179631128 alive in their
original groups. KFD is empty; that is not admission. Follow-up SSM launcher
wiring is an unapplied local patch, with eight local source capsules and all
SSH calls intercepted. No Q2 remote host/build/client/lease/waiter/reservation
or cleanup occurs. Original frozen row-group88/5 and its helper remain exact;
actual CPU/child/container/lease closure and fresh handover remain required.
Observation: `evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r11-*`.

Read-only2026-10-05T21:17:22.799256UTC confirms Core-19
supervisor20794/start179631020 and runner20860/start179631128 still alive
in their original groups; KFD remains empty. SSM alternating-buffer preparation
is local only, with no Q2 host/build/client/lease/waiter/reservation/cleanup on
.157. The frozen row-group88-fixture/five-manifest campaign and helper remain
unchanged. Actual CPU/child/container/lease closure and fresh handover are
required before runtime. Observation:
`evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r9-*`.

Read-only2026-10-05T21:02:51.568570UTC again verifies Core-19
supervisor20794/start179631020 and runner20860/start179631128 alive in their
original groups; KFD is empty. Compact-LDS SSM source, fixture and compilation
are local only. Frozen row-group88/5 and window helper remain unchanged.
No Q2 host/build/client/lease/waiter/reservation/cleanup is started on .157;
actual CPU/child/container/lease closure and fresh handover remain required.
Observation: `evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r7-*`.

Read-only2026-10-05T20:48:42.523944UTC verifies the same Core-19
supervisor20794/start179631020 and runner20860/start179631128 alive with
original groups; KFD is empty. The shared-down component preparation is local
only. No Q2 host/build/client/lease/waiter/reservation/cleanup occurs on .157.
Core additionally confirms its live Harbor child and continued ownership;
actual CPU/child/container/lease closure and fresh handover remain required.
Observation: `evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r5-*`.

Read-only observation2026-10-05T20:32:11.934070UTC confirms Core-19
supervisor20794/start179631020 and runner20860/start179631128 still alive in
their original groups; KFD remains empty. Q2 fixed-shape/bounds compilation
and producer audit are local only, with no .157 host/build/client/lease/waiter/
reservation. Actual CPU closure and fresh handover remain required. Evidence:
`evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r3-*`.

SSM composition preparation follows releaseb9e05fd2 and checkpointd4ba5ac.
Core starts full19 CPU .157 at20:08:35.909805UTC, with GPU work on .161.
Read-only observation at20:11:40.671811UTC verifies supervisor20794/start179631020
and runner20860/start179631128 alive with their original process groups; KFD
is empty. Q2 maintains non-use until actual CPU closure and fresh handover.
Only local source, plan, staging and analysis work plus that process observation
is performed; no host/build/client/lease/waiter/reservation or cleanup is
started. The88-fixture plan does not grant runtime admission. Observation:
`evidence/q2-ssm-row-group-compose-preparation/core-full-observation-r1-*`.

Register-scatter window releases2026-10-05T19:46:56.076123UTC,SHA256
b9e05fd2abb1736794dccca78250187522e9a5a3fe467bfdc3c3f3a0f49f422e.
Fresh admissionb22e0907 from6937344 followsb52d7308 and explicit root CPU-smoke
closure/non-use. Host27+27/component/model terminal and collected before
release:13 command exits0,37 verified artifacts,705 exact down pairs/93consumers,
21 exact parent numerical files.1099 identities/876groups retired,KFD empty,
four original leases free,seven unchanged model stat tuples. Canonical/main/
remote release-active-ready mirrors agree; core notified and is next owner.
No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains.
The separately prepared SSM source/fixture is local only; no runtime window
is reserved. Further Q2 work requires fresh handover and admission.
[Release](../config/q2-down-register-scatter-window-release.json).

Producer-Q8 window releases2026-10-05T18:39:19.580005UTC,SHA256
b52d7308325786da5373cd32095fddc99048403ed07511364c4a4171c19c0de6.
Fresh admission3bb1d161 from030cf9d follows88dcb8d8 and root explicit non-use.
Host/component/model terminal and collected:13 command exits (numeric1 and
otherwise0),1125 artifacts including1088 arrays.1083 identities/863 groups
retired,KFD empty,four original leases free,seven model stat tuples unchanged.
Canonical/main/remote release-active-ready mirrors agree; core notified.
No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains.
Keep saved1574; new ownership requires fresh admission. The local dead-LDS
prototype is not a runtime candidate or reservation.
[Release](../config/q2-producer-q8-window-release.json).

Producer-Q8 preparation follows c6ef68b and release88dcb8d8. Durable initial
and bounded providers,64-case component, frozen plan and original fixed model
are local only. Root confirms no .157 job/build/client/lease/waiter/reservation;
its frozen1M run remains on .161. Fresh host qualification and actual registry/
PID/group/KFD/original-lease/model-stat admission remain required. No .157
work or GPU ownership is implied by source/assembly checks; no cleanup.

Compact expert chain releases 2026-10-05T17:50:10.710664 UTC, SHA256
88dcb8d8d4ef79e78ec412f4e346a63ae125b179d6c5e7cc2a538a0faddf9e5a.
Fresh admission 55d1b15f from 852ce69 follows release 13ba43fc and root non-use;
root acknowledges .157 exclusion until collected release. Host/component/model
are terminal and collected: all 13 command exits zero, 469 artifacts including
432 arrays. Closure verifies 1067 retired identities / 850 groups, KFD empty,
four original leases free and seven unchanged model stat tuples. Canonical,
main and remote release-active-ready mirrors match; core is notified. No Q2
job/build/client/lease/waiter/reservation/restart/cleanup remains. Next owner
core; any new Q2 work requires fresh admission. Keep saved 1574 as the base.
[Release](../config/q2-compact-expert-chain-window-release.json).

Expert-order window releases2026-10-05T17:11:36.064569UTC, SHA256
13ba43fc1b39ae5906d62f36515a3f6061059912f76c9bfa9dd41b99a4360571.
Fresh admission55c0bfbb from23bce68 followed root non-use and release6abd77bc.
Host/component/model terminal and collected:251artifacts,214full arrays,13
exits (component strict signed-zero1,twelve0).1051identities/837groups retired,
KFD empty,four original leases free,seven model stat tuples unchanged. Main/
canonical/remote release-active-ready mirrors match; core notified. No Q2
job/build/client/lease/waiter/reservation/restart/cleanup remains. New ownership
needs fresh admission. Keep1574 parent; no full curve or quality promotion.
[Release](../config/q2-scaled-expert-order-window-release.json).


Expert-order preparation follows534decd and release6abd77bc. Root freshly
confirms no .157 GPU/CPU job,build,client,lease,waiter or reservation; its1M
work is on .161. No ownership is inherited. New host/component/model work
requires the frozen plan and fresh registry/PID/group/KFD/original-lease/model
stat admission; no cleanup, tuning, Q4 or qualified reference rerun.

Scaled-wave-pack releases at2026-10-05T16:35:19.738986+00:00,SHA256
6abd77bc99a836750801e741cdbc313e047be39d7080b2ab7e5f3493abfefa35.
Fresh admission88e68b79 at16:27:45.501373UTC follows release10329ad7 and root's
explicit non-use/handover. Root CPU smoke never starts during this window.
Host/component/model are terminal and collected:141 artifacts,13 exits
(component numeric1 and twelve0),104 full arrays.1035 identities/824groups
retired,KFD empty,four original leases free,seven modelstat tuples unchanged.
Canonical/main/remote release-active-ready mirrors match; core notified.
No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains.
Any next GPU work needs fresh admission.
[Release](../config/q2-scaled-wave-pack-window-release.json).

Scaled-wave-pack prepares fromc64ca6c after release10329ad7. Host27+27 is
terminal/collected with no GPU/model access. Root's prospective CPU-only .157
Terminal Bench client has not started; root explicitly yields the next brief
Q2 numerical window and will wait for full release before starting that client.
Fresh actual registry/PID/group/KFD/four-original-lease/seven-model-stat
admission is still required. No ownership or GPU reservation is inherited.

Shared-Q8 pair releases at2026-10-05T15:49:37.623036+00:00, SHA256
10329ad71b7f407d36bb290992a8a8f0a4f06b648bc18d79155398b7c1f3d907.
Admission15:40:39.275297UTC fromaed98f2 follows release986ffa09 and fresh
root non-use. Host/component/model are terminal and collected:13 commands0,
37 standard artifacts plus86 complete operator arrays collected separately
without remote mutation.1019 identities/811groups retired,KFD empty,four
original leases free,seven model stat tuples unchanged. Canonical/main/remote
release-active-ready mirrors agree; core notified. No Q2 job/build/client/lease/
waiter/reservation/restart/cleanup remains. Core is next owner; new work needs
fresh admission. [Release](../config/q2-shared-q8-pair-window-release.json),
[final audit](../config/q2-shared-q8-pair-final-audit.json).

Shared-Q8 pair preparation follows1724363 and release986ffa09. Fresh root
non-use confirms no .157 job/build/client/KFD/lease/waiter/reservation/restart/
cleanup/interleaving; root GPU work remains assigned to .161. Host27+27 is
terminal and collected, without model/GPU access. New43-pair component and
one original2048/tg128 model need fresh full registry/PID/group/KFD/original-
lease/model-stat admission. No ownership is inherited. Q4, qualified control
reruns, curves, tuning, cleanup and deployment are excluded.

Aligned Q8 pair window releases at2026-10-05T15:04:53.959507+00:00, SHA256
986ffa094380f4448d8dcdcf9e889e1200200a859b9d20f52789061dd8a8e63f. Host,
component and model are terminal/collected:13 commands exit0,37 artifacts verify.
1003 identities/798 groups retired,KFD empty,four original leases free,seven
model stat tuples unchanged. Canonical/main/remote release-active-ready mirrors
match; core acknowledges separately reported closure and fresh non-use.
No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains. Core is
next owner; any future run needs fresh admission. This recap only analyzes
collected evidence. [Release](../config/q2-q8-aligned-pair-window-release.json),
[final audit](../config/q2-q8-aligned-pair-final-audit.json).

Aligned Q8 pair preparation follows353ac32 and releasec8a42fec. Fresh core non-use after that release is received; no ownership/admission is inherited. Scope: new host27+27,one new102-pair component then one original2048/tg128 model despite safe numerical/timing rejection. Fresh registry/PID/group/KFD/original-lease/model-stat admission remains required. No Q4/control rerun/full curve/cleanup.

Current-best diagnostic releases at2026-10-05T14:33:58.538462+00:00, SHA256 c8a42fec09697e22beb28f8f209c6ea328c2f19e99133e9db10d705015afc49e. Admission14:32:11.165838UTC from5cd9680 follows releasea8e0d9f6/core non-use. Host and one saved1571 trace complete/collect with11exits0/31artifacts; zero GPU build/control reruns.987identities/785groups retired,KFD empty,four original leases free,seven model stat tuples unchanged. Canonical/main/remote release-active-ready mirrors match;core notified. No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains. New source-only Q8 pair audit has no admission/reservation. [Release](../config/q2-current-best-profile-window-release.json), [final audit](../config/q2-current-best-profile-final-audit.json).

Current-best profile preparation follows931ce30 and releasea8e0d9f6. Core non-use handover after that release is available; the separate new host27+27 cohort completes without GPU/model access. One saved1571 profile is planned, with no GPU build/control rerun/Q4/full curve/cleanup. Fresh admission must recheck registry/PID/group/KFD/original leases/model stats before device execution.

Q2 half-fixed-width terminal release at2026-10-05T14:11:27.395434+00:00 has SHA256
a8e0d9f6a30c8f0d10d6c4ed5896dc84c521ee28e9f682db223c982293cc59a4.
Model collection finishes2026-10-05T14:11:14.088325+00:00 before release.
974 identities/774groups retired,KFD empty,four original leases free,seven
model stat tuples unchanged; canonical/main/remote release-active-ready mirrors
match and core notified.13 runtime commands preserve the component numeric
exit1 and all other exits0;874 artifacts verify. No Q2 GPU job/build/client/
lease/waiter/reservation/restart/cleanup remains. Future work requires fresh
admission. Preparation request was followed by explicit fresh core non-use
and admission9eb12987 at13:59:41.350671UTC from a831c87.

Q2 half-fixed-width preparation follows566faa9 and terminal releasebc66783c. Fresh core non-use handover requested; local preparation and host-only checks create no GPU reservation. Plan freezes72fixtures/4manifests for one new consumer component and original fixed model. Full registry/PID/group/KFD/original-lease/model-stat admission remains required. No Q4/full curve/cleanup.

Q2 half-consumer-eight terminal release at2026-10-05T13:49:16.626977+00:00 has SHA256
bc66783cb6ae88bd862b917b78804f036c95f009e13bbd4bd77c89441a6522d4.
Collection completes2026-10-05T13:48:58.763480+00:00 before release.
All13 runtime exits0/37 artifacts verify;958 identities/761 groups retired,
KFD empty, four original leases free and seven model stat tuples unchanged.
Canonical/main/remote release-active-ready mirrors match; core notified.
No Q2 GPU job/build/client/lease/waiter/reservation/restart/cleanup remains.
New work needs fresh admission; nominal1571.716479 PP does not close quality
or full-curve parity. The local fixed-width source review creates no reservation.

Q2 half-consumer-eight preparation follows clean15bbcc9 and terminal releasebfc1475d. Fresh root non-use handover is received; no admission is inherited. The frozen70-fixture/4-manifest plan requires host27+27 and fresh registry/PID/group/KFD/four-original-lease/seven-model-stat checks before the new consumer component and fixed model. No Q4, full curve, comparator rerun or .157 cleanup.

Q2 eight-half terminal release at2026-10-05T13:22:07.300470+00:00 has SHA256
bfc1475dbf18309dbdbb6dd27746e1681aaaf309e8664a72032834950dd31cc9.
Collection completes13:22:03.476793UTC; all13 commands exit0/37 artifacts verify.
942 identities/748 groups retired, KFD empty, four original leases free and
seven model stat tuples unchanged. Canonical/main/remote release-active-ready
mirrors match and core is notified. Q2 has no GPU job/build/client/lease/waiter/
reservation/restart/cleanup. Further work needs fresh admission. Nominal
PP1570.106384 and exact parent files do not close inherited quality or curve parity.

Q2 eight-half preparation starts from80f3f05 and releasef2415f57. Root confirms
fresh .157 non-use. `config/q2-down-half-vector-plan.json` freezes the new
host/component/fixed2048 scope. The new window requires full registry, retired
PID/group, KFD, four original lease and seven model-stat checks; no reservation
is inherited. No old comparator, Q4, full curve, cleanup or tuning is scheduled.

Q2 paired-half terminal release at2026-10-05T12:59:27.317557+00:00 has SHA256
f2415f576f49438911a070b53fd43fb2b937e83a7837854a916fb4e1fe2092e9.
All13 commands exit0/37 artifacts were collected and verified before closure;
926 recorded identities/735 groups retired, KFD empty, four original leases
free and seven model stat tuples unchanged. Canonical/main/remote release,
active and ready mirrors match; root was notified. Q2 has no GPU job, build,
client, lease, waiter, reservation, restart or cleanup. Next ownership requires
fresh admission. Model PP1566.950178 retains exact half-parent files, but does
not close inherited quality or full-curve qualification.

Q2 paired-half preparation derives from checkpoint1184e1f and terminal release
f2e1504f82efe4f118ab687272735ac761b2f9c27be590b88c308bedd12483bf at
2026-10-05T12:25:17.460508+00:00. Root has explicitly confirmed fresh non-use.
No reservation is inherited: the new host/component/fixed2048 window requires
registry, retired PID/group, KFD, four original lease and seven model-stat
checks. The plan is `config/q2-down-half-pair-plan.json`; source and evidence
are persistent. No Q4, full curve, old comparator rerun or cleanup is scheduled.
# Q2 workstream coordination

Latest half-output storage window releases at2026-10-05T12:25:17.460508UTC, SHA256 `f2e1504f82efe4f118ab687272735ac761b2f9c27be590b88c308bedd12483bf`. Fresh admission12:15:36.698020UTC from checkpoint66cc162 follows root non-use handover/releasefa9d67ad. New component315 down/99 consumer checks and original2048/tg128 model complete; all13 exits0/37 artifacts verify including host27+27. Collection finished12:25:14.219398 before release. Closure retires910 identities/722groups, KFD empty, four original leases free/unchanged and seven model stat tuples unchanged. Canonical/main/remote active/ready mirrors agree; core receives release. No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains. Future work needs fresh ownership/admission. [Release](../config/q2-down-half-storage-window-release.json), [final audit](../config/q2-down-half-storage-final-audit.json).

Historical half-output storage preparation follows result checkpoint8735044 and releasefa9d67ad. Fresh core non-use handover is received; no root .157 work or reservation is present in that handover. Separate host27+27 is terminal/collected. The new candidate, v2 plan, source and capsule are frozen locally; GPU work still requires new checkpoint admission with current registry/PID/KFD/original-lease/model-stat checks. No inherited reservation. [Plan](../config/q2-down-half-storage-plan-v2.json).

Previous scaled-Q2 down live-stage window releases at2026-10-05T11:47:01.122226UTC, SHA256 `fa9d67ad511e9083944312521bda4f9e0278aec987f2dc4e488729675ed9d029`. Fresh admission11:38:59.242478UTC from checkpoint78d66fd follows root non-use handover/releasee65aad22. One new guarded component477pairs/84timings and one original2048/tg128 model are terminal and collected, with13 exits0/37 verified artifacts including host27+27. Closure verifies894 retired identities/709groups, empty KFD, four free original leases and seven unchanged model stat tuples. Canonical/main/remote active/ready mirrors agree; core receives release. No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains. Future work needs fresh admission. [Release](../config/q2-down-live-stage-window-release.json), [final audit](../config/q2-down-live-stage-final-audit.json).

Historical down-live-stage preparation follows checkpoint6a8f63c and releasee65aad22. Root fresh non-use handover is received; a new host27+27 cohort is separate from GPU qualification. Planned scope is one new guarded component and one original2048/tg128 model, with saved controls. No GPU admission/reservation is inherited; fresh registry/PID/KFD/original-lease/model-stat checks remain required.

Previous IQ2 live-store composition window releases at2026-10-05T11:27:01.876120UTC, SHA256 `e65aad220a89f4f4f9ca40c824c0c2a047ff6441853811de7bea068f5c3dd777`. Fresh admission11:21:43.529360UTC from checkpoint526a8db followed root non-use handover and release1626b7e4. One new original2048/tg128 model and separate27+27 host cohort complete/collect:10 exits0/33 verified artifacts. No component or qualified control rerun. Closure verifies878 retired identities/696 groups, empty KFD, four free original lease inodes and seven unchanged model stat tuples. Canonical/main/remote active/ready mirrors agree and core receives release. No Q2 job/build/client/lease/waiter/reservation/restart/cleanup remains. Future work requires fresh admission; local scaled-down source audit creates no reservation. [Release](../config/q2-iq2-live-compose-window-release.json), [final audit](../config/q2-iq2-live-compose-final-audit.json).

Historical preparation: IQ2 live-store composition was prepared locally from checkpoint eb9ed56. Fresh root non-use handover after release1626b7e4 is received; no reservation is inherited. The new plan permits one original2048/tg128 model and reuses all historical component/control evidence. Fresh admission is still required before GPU build/run. The host-only27+27 cohort is separate from model inference.

Previous Q2 down output-reuse window releases at2026-10-05T11:03:17.478662 UTC,
SHA256 `1626b7e453101e90b13e9e6df8a52a0acf9a1360571950a6b100d93f89d255a4`.
Fresh admission10:56:37.020983 UTC from checkpoint259503b followed root
non-use handover and release73a6cae4. New component and original2048/tg128
model are terminal and collected, with13 exits0/37 verified artifacts including
the separate27+27 host cohort. Closure verifies866 retired identities/686
groups, empty KFD, four free original lease inodes and seven unchanged model
stat tuples. Canonical/main/remote active/ready mirrors agree and core receives
the release. No Q2 job/build/client/lease/waiter/reservation/restart/cleanup
remains. Future GPU work requires fresh ownership/admission; no reservation
is inherited. No old comparator, Q4 or full curve runs.
[Release](../config/q2-down-output-reuse-window-release.json),
[final audit](../config/q2-down-output-reuse-final-audit.json).

Previous IQ2 wide-pair window releases at 2026-10-05T10:41:18.352210 UTC,
SHA256 `73a6cae420e59868a5ac29cb842cc45316992665d275b301ea1021d78b702e0f`.
Fresh admission at 10:30:32.925931 UTC followed root non-use handover and
checkpoint 41e5a1d, anchored to release 5011dbe0. The new component and original
2048/tg128 model finish and are collected before release: 13 commands exit
zero and 37 artifacts verify including the separate host 27+27 cohort.
Closure verifies 850 retired identities / 673 groups, empty KFD, four original
lease inodes free and seven model stat tuples unchanged. Canonical, main,
remote, active and ready receipts match. Core receives verified release.
No Q2 job, build, client, lease, waiter, reservation, restart or cleanup remains.
The owner-requested recap is local work; later GPU work requires fresh admission.
No qualified controls, Q4 or full curve are rerun.
[Release](../config/q2-iq2-wide-pair-window-release.json),
[final audit](../config/q2-iq2-wide-pair-final-audit.json).

Previous Q2 lane-ownership window releases at2026-10-05T10:12:32.599494UTC,
SHA2565011dbe0bde42ce6c865e0b568ac45905b9e4aa55bceae9be69cf4c4ab843c31.
Host27+27,81 exact component pairs and one original fixed model complete;
all13 commands exit0/37 artifacts verify. PP1509.852296 is a retained nominal
best, with21 exact parent model files. Closure verifies834 retired identities/
660 groups absent, KFD empty, four unchanged original leases free and seven
model stat tuples unchanged. Canonical/main/remote/active/ready mirrors agree;
core is notified. No Q2 GPU job/build/client/lease/waiter/reservation/restart/
cleanup remains. Core owns the next window; future GPU work requires fresh
handover and admission anchored to this receipt. No Q4, qualified cohort or
full curve rerun. [Release](../config/q2-iq2-lane-commit-window-release.json).

Admission from checkpoint56b816af2f49d0010fb0f5aba7b4630d8c91d0a9 at
10:05:40.735335UTC followed fresh root non-use handover and host27+27. Its SHA
e2595c78a60a52effda0917dc4ad580b58105c59a866546429faa774446e4077 anchors
the prior short48 release5ba496c8; no inherited reservation or intervening use.
[Plan](../config/q2-iq2-lane-commit-plan.json).

Previous Q2 short48 window releases at2026-10-05T09:39:41.445380UTC, SHA256 `5ba496c80441d0fc615227384c0529001ab615ccc89b32ea8b82a9175b0dd3f0`. New host27+27,39 complete GPU pairs and original fixed2048/tg128 model complete with13 exits0/37 verified artifacts; all21 saved-parent model files are exact, PP1493.009363 is a retained negative result. Closure verifies818 retired identities/647 groups, empty KFD, four original lease inodes free and seven unchanged model stat tuples. Canonical/main/remote/active/ready mirrors agree; core is notified. No Q2 GPU job/build/eval/client/lease/waiter/reservation/restart/cleanup remains. Future work requires fresh admission anchored to this receipt. [Release](../config/q2-iq2-short-tiles-window-release.json).

Compact IQ2 commit window releases at2026-10-05T08:50:49.013536UTC after two
new components and two original exact2048/tg128 models. All20 runtime commands
exit0/67 artifacts verify. Each variant has81 exact component pairs,21 exact
parent model files and nine exact internal replays. PP1493.182914/1500.783083
regress0.795225%/0.290281%; measured best1505 remains unchanged. All sources
and negative results are retained. Closure retires802 identities/634 groups,
KFD empty, four unchanged original leases free and seven unchanged model stat
tuples. Canonical/main/remote/active/ready mirrors match; core is notified.
No Q2 job/build/lease/waiter/reservation/restart/interleaving/cleanup remains.
Core owns next window; future GPU work requires fresh handover/admission from
[release](../config/q2-iq2-slice-commit-window-release.json), SHA256
ddac7b0d0a6c210dd2c03ab06ab1337c627bde773583f725764de22a8e121fe4.
Q4 and the full curve remain deferred; no qualified control/cohort rerun.

Compact IQ2 commit preparation uses two new8/16-value variants from measured
best1505 and retains the original exact2048/tg128 controls. Fresh root handover
after release2fa8f9c0 confirms no root .157 job/build/eval/client/KFD/lease/
waiter/reservation/restart/interleaving.103 launch guards and26+26 host tests
pass. The first helper exits1 on an incorrect previous-receipt path before
leases or GPU admission; original failure is retained. A distinct v2 helper
anchors the actual Q8-mirror release, preserving all50 fixture/four manifest
hashes and reusing host results. New checkpoint/admission remain necessary
before GPU build/run; no ownership is inherited from handover.
[Corrected plan](../config/q2-iq2-slice-commit-plan-v2.json).

IQ2 sign-mask window releases at2026-10-05T06:58:48.219732UTC after one new
component and original exact2048/tg128 model. All13 commands exit0/39 artifacts
verify;81 output pairs and21 parent model files are exact. PP1504.885103 has
overlapping samples with saved best1505.152258, which remains the base;
retain the marginal candidate. Closure retires761 identities/601 groups,
KFD empty, four unchanged original leases free and seven unchanged model stat
tuples. Canonical/main/remote/active/ready mirrors match and core is notified.
No Q2 job/build/GPU/lease/reservation/waiter/restart/cleanup remains. Core owns
next window; future GPU work needs fresh handover/admission anchored to
[release](../config/q2-iq2-sign-mask-window-release.json), SHA
effb3e6f046de261e8b89cce5d94cbc9aa8c12882d539965c43a57bc5b1f3b05.
Q4 stays deferred; no old control/cohort or full-curve rerun.

Fused IQ2 window releases at2026-10-05T06:39:20.614047UTC after one new
component and original exact2048/tg128 model. All13 commands exit0/39 artifacts
verify;81 output pairs and21 parent model files are exact. PP1331.128807
regresses11.561850% against saved best1505.152258, which remains the base.
Closure retires745 identities/588 groups, KFD empty, four unchanged original
leases free and seven unchanged model stat tuples. Canonical/main/remote/
active/ready mirrors match and core is notified. No Q2 job/build/GPU/lease/
reservation/waiter/restart/cleanup remains. Core owns next window; new GPU
work needs fresh handover/admission anchored to [release](../config/q2-iq2-fused-grid-window-release.json),
SHA d0437a918ee5de4155f56b4206ba37482d226694a755a8dc6e4f71e00c8ebdd4.
Q4 remains deferred; qualified controls/cohorts and full curves are not rerun.

The owner defers Q4 and resumes Q2. Q4 window releases at2026-10-05T06:09:10.187334+00:00, SHA f1eaaaece9aab1f305d58d888a522e7ac505b9b4dd855434709d29b6f9d35424:729 identities/575 groups retired, KFD empty, four original leases free and seven unchanged model stat tuples. Main/remote/active/ready mirrors match. One attempted model command exits1 at metadata binding before GPU Upload/Forward; no PP/TG samples. No Q4/UD followup, GPU/build/job/lease/waiter/reservation/restart/cleanup remains. Future Q2 work requires new checkpoint admission from this release and fresh core handover; core confirms non-use.

One owner-requested original Q4 comparison is prepared with two immutable
retained LIE binaries and the unchanged exact2048/tg128 tester, no builds or
recurring Q4 check. Fresh core handover after release4d34e1e confirms no
.157 root job/build/eval/client/lease/waiter/reservation/restart/interleaving.
The new helper anchors that exact release; checkpoint and fresh admission
remain mandatory. Existing25+25 host evidence is reused;19 new runner guards
pass with no GPU/model access. No Q2/UD control, component cohort, full curve,
remote cleanup, dependency installation, tuning or deployment is planned.
[One-shot plan](../config/q4-oneshot-plan.json).

Latest IQ2 raw/selective-Q2 window releases at2026-10-05T05:39:08.060027+00:00
after one new original exact2048/tg128 model, with no component or qualified
control rerun. All10 host/model commands exit zero and all33 artifacts verify.
All21 parent model files/nine replays are exact. New PP1503.961988/TG25.19241290
does not establish an extra gain over saved IQ2 parent1505.152258; that parent
remains the base and the whole composition stays preserved. Closure retires727
identities/574 groups, KFD empty, four original leases free and six unchanged
model stat tuples. Canonical/main/remote/active/ready mirrors match. Core is
notified; no Q2 GPU/build/job/lease/waiter/reservation/restart/cleanup remains.
Future GPU work needs new handover/admission from
[release](../config/q2-iq2-raw-selective-window-release.json), SHA256
`4d34e1e62f487e2069e5503fe343bcab5c80030166a5b50f6fc644275f95fb2a`.

Fresh core handover before that run after release11ba034f confirmed no root .157 job/build/
eval/client/lease/waiter/reservation/restart/interleaving. The new IQ2 raw/
selective-Q2 composition freezes40 fixtures/seven manifests and one original
exact2048/tg128 model. All numerical sources remain unchanged; preserved
component evidence and qualified Q2/UD/best-parent model results are reused.
The distinct helper anchors the latest Q8 K16 release. A preparation checkpoint
and fresh helper admission remain required before GPU build/run; no GPU
reservation, control/cohort rerun, full curve or cleanup is inferred.
[Plan](../config/q2-iq2-raw-selective-plan.json).

The new host gate passes25/25 Debug and25/25 ASan/UBSan, six command exits zero
and seven verified artifacts, with no model/GPU access.
[Host receipt](../config/q2-iq2-raw-selective-host-results.json).

Previous Q8 K16-phase window releases at 2026-10-05T05:05:32.390541+00:00 after
one new component and one original exact2048/tg128 model. All 13 host/component/
model commands exit zero and all 37 artifacts verify. All 66 component output
pairs, 21 parent model files and nine internal model replays are exact. New
PP1501.482502/TG25.17806319 does not improve the saved IQ2 parent PP1505.152258;
that parent remains the composition base and the entire candidate is retained.
Qualified controls, old component cohorts and context curves are not rerun.
Closure retires 715 identities/564 groups, with empty KFD, four original leases
free and six unchanged model stat tuples. Main/remote canonical/active/ready
mirrors match. Core is notified of release; no Q2 GPU/build/job/lease/waiter/
reservation/restart or cleanup remains. Future GPU work requires new handover
and admission from [this release](../config/q2-q8-k16-phases-window-release.json),
SHA256 `11ba034fa212a7b4668c8d831b4c87feac383dc7c8ff94d0e2f1561825236a1b`.

Q8 K16-phase preparation had a fresh core handover after release50aeb558,
with no root .157 job/build/eval/lease/waiter/reservation or interleaving. One new
component and original model are frozen with40 fixtures/four manifests. Host
Debug and ASan/UBSan each pass25/25; six commands zero and seven artifacts,
with no model/GPU access. The distinct helper anchors the down release and
required a new checkpoint admission before GPU build/run. No qualified
control or old component cohort is rerun; no curve/reservation/cleanup is
inferred from this preparation.
[Plan](../config/q2-q8-k16-phases-plan.json),
[host](../config/q2-q8-k16-phases-host-results.json).


Previous Q2 down raw-prefetch window releases at2026-10-05T04:39:45.626957+00:00 after only one new
component and one original exact2048/tg128 model. The host/component/model
command exits are six zeros,0/0/0 and four zeros; all37 artifacts verify.
All117 component outputs and21 parent model files are exact. New PP1503.711045
is nominally0.095752% below saved IQ2 parent1505.152258, which remains the base;
the entire rejected candidate and timings are retained. Qualified controls,
old component cohorts and context sweeps are not rerun. Closure retires699
identities/551 groups, with empty KFD,four original leases free and six
unchanged model stat tuples. Main/remote canonical/active/ready mirrors match;
core receives the release. No Q2 GPU/build/job/lease/waiter/reservation/restart
or cleanup remains. Future GPU work requires new handover/admission from
[release](../config/q2-down-raw-prefetch-window-release.json), SHA256
`50aeb55869a3dc2a106f1592fb2998d592322939c663a2ae5726b8796f9cfbed`.


New scaled-Q2 down raw-prefetch preparation has a fresh core handover after
release79cb5091, with no root .157 job/build/eval/lease/waiter/reservation or
interleaving. The new frozen plan binds38 fixtures,four manifests and one new
component/model. Its .157 host gate passes25/25 Debug and25/25 ASan/UBSan,
six commands zero and seven artifacts; no model/GPU access. A distinct helper
anchors that previous release and must admit the new checkpoint before GPU
build/run. No GPU reservation or qualified control/cohort rerun is inferred.
[Plan](../config/q2-down-raw-prefetch-plan.json),
[host](../config/q2-down-raw-prefetch-host-results.json).


Latest Q2 R2 window releases04:04:02.651364UTC after one new IQ2 raw-prefetch
component and one original exact2048/tg128 model. All13 commands/37 artifacts
verify;81 component pairs and21 parent model files are byte-exact. PP1505.152258
is nominally+0.423859% versus parent1498.799455; TG25.15493858 overlaps parent.
Retain new source as composition base, without default/independent quality
promotion or full curve. No qualified control/old component rerun. Closure
retires683 identities/538 groups, KFD empty, four original leases free and
six unchanged model stat tuples; main/remote canonical/active/ready exact.
Core receives release; no Q2 GPU job/lease/waiter/reservation/restart/cleanup
remains. Future GPU work needs a new handover/admission from this receipt.
[Release](../config/q2-iq2-raw-prefetch-r2-window-release.json), SHA256
`79cb509176fc2d51b9c1b285e1c4a6367fc81d2994a1f8e5122f07918ca6b8e3`.

Previous Q2 window closes unused at2026-10-05T03:52:26.371887UTC, SHA18b0a66a...
Initial IQ2 component launch fails locally before SSH/GPU from a duplicated
manifest filename; only the host cohort exists. Closure verifies667 identities/
525 groups absent, empty KFD, four free original leases and unchanged six model
stat tuples, with exact main/remote mirrors. Failure and original plan retained.
A distinct corrected plan uses a named manifest binding/new guard, passes87
scope checks and25+25 host tests, with a fresh R2 helper anchored to that release.
No GPU job/build/model/client/lease/waiter/reservation/restart exists from R1.
[Unused release](../config/q2-iq2-raw-prefetch-window-release.json),
[corrected plan](../config/q2-iq2-raw-prefetch-plan-fixed.json).

Initial R1 IQ2 raw-prefetch preparation had a fresh core handover confirming no root
job/build/eval/client/lease/waiter/reservation/restart or interleaving on .157.
Its new host gate passes25/25 Debug and25/25 ASan/UBSan without model/GPU access.
The frozen plan covers one new component and one original exact2048/tg128 model,
with36 fixtures/four manifests and no qualified controls or old component rerun.
At that stage, fresh admission revalidated the prior SSM release, including registry,
retired identities/groups, original lease inodes, KFD and unchanged model stats.
No GPU run/build or reservation is inferred from preparation or core handover.
[Plan](../config/q2-iq2-raw-prefetch-plan.json),
[host receipt](../config/q2-iq2-raw-prefetch-host-results.json).

Previous Q2 window is released at2026-10-05T03:24:18.993858Z after only the new
SSM row128 component and original exact2048/tg128 model. Host/component/model
command exits are six zeros,0/0/0 and0/0/0/0; all37 artifacts and34 frozen
fixtures verify. All24 component pairs and21 parent model files are byte-exact,
with required raw/convolution cells finite/written. New PP1434.616272 regresses
4.282306% versus saved compact parent1498.799455; that retained base remains.
The initial helper self-anchor fails before GPU/lease/registry access; its
distinct corrected helper/plan preserves all fixtures/manifests and reuses
the qualified host capsule without rerun. Original failure retained. No
qualified control, old component or full curve rerun, cleanup or promotion.
Closure verifies660 identities/519 groups absent, KFD empty, four original
leases free and six unchanged model stat tuples. Main/remote canonical/active/
ready mirrors agree; core receives the release. No Q2 GPU job, reservation,
waiter or restart remains; later GPU work requires fresh admission.
[Release](../config/q2-ssm-row128-window-release.json), SHA256
`58d6fd7e72b9ff0ba36c05968e062863e2c1e38a3fd74bfd14de2c870195ac4b`.

Previous Q2 window is released at2026-10-05T02:49:29.395288Z after only the new
Q8 half-pair component and original exact2048/tg128 model. Host/component/model
command exits are six zeros,0/0/1 and0/0/0/0; all43 artifacts and33 frozen
fixtures verify. All12 component buffer pairs and21 parent model files are
exact. The component's original coverage verdict stays failed; saved-array
analysis proves its flagged SSM cells are intentionally unused. New PP
1114.763382 regresses25.622913% versus saved compact parent1498.799455;
the measured rejection does not replace that retained base. Qualified controls
and old components are not rerun, and no full curve or cleanup occurs.
Closure verifies644 identities/506 groups absent, empty KFD, four original
leases free and six unchanged model stat tuples. Main/remote canonical/active/
ready mirrors agree; core receives the release. No Q2 GPU job, reservation,
waiter or restart remains. Later GPU work requires a fresh admission.
[Release](../config/q2-q8-halfpair-window-release.json), SHA256
`d11f482be0b9dc71a6c9c43a5178aaf4d751af47212326c359f04ea425cc6943`.

Previous Q2 window is released at 2026-10-05T01:57:25.099623Z after only the new
compact IQ2 half-byte component and original exact2048/tg128 model. Host,
component and model command exits are six zeros, 0/0/0 and 0/0/0/0; all 37
artifacts and 32 frozen fixtures verify. All 81 whole component outputs,
3,670,016 packed format-word pairs and 21 parent model files are exact. New
PP 1498.799455 is nominally +0.131514% versus saved parent; the marginal
candidate is retained without default promotion. Qualified controls and old
components are not rerun, and no full curve or cleanup occurs. Closure verifies
628 identities / 493 groups absent, empty KFD, four original leases free and six
unchanged model stat tuples. Main/remote release and active/ready mirrors agree;
core is notified. No Q2 GPU job, reservation, waiter, restart or cleanup remains.
Later GPU work requires a fresh coordinated admission.
[Release](../config/q2-iq2-halfbyte-window-release.json), SHA256
`b776d02591cdd626e5104af334764198a1ca81e760e177b596ac4444f7a714dd`.

Previous Q2 window is released at 2026-10-05T01:11:17.660053Z after the new IQ2
halfstage component and only its new original exact2048/tg128 model. The host,
component and model command exits are six zeros, 0/0/0 and 0/0/0/0; all 37
artifacts and 31 frozen fixtures verify. All 81 component outputs and 21 model
input/output/full-logit files are exact to parent. New PP 1465.267121 regresses
2.108708% versus saved parent 1496.830907; the candidate is retained without
promotion. Qualified controls and old components are not rerun, and no full
curve or cleanup occurs. Closure verifies 612 recorded identities / 480 groups
absent, empty KFD, four original leases free and six unchanged model stat
tuples. Main/remote release and active/ready mirrors are identical; core is
notified. No Q2 GPU job, reservation, waiter, restart or cleanup remains. Later
GPU work requires a fresh coordinated admission.
[Release](../config/q2-iq2-halfstage-window-release.json), SHA256
`eb0d67857983fc0c0591bcdeccafb8c75dcf99029582754378513e1a2d49f8b3`.

Previous Q2 window is released at 2026-10-05T00:21:01.418692Z after only the new
selective Q2 down model. All four commands exit0 and26 artifacts verify.
Original exact2048/tg128 PP1497.606050 is marginally above saved parent, with
overlapping ranges; all21 model input/output/logit files are exact to parent.
No qualified comparator or old component rerun, full curve or cleanup occurs.
Closure verifies596 identities/467 groups absent, empty KFD, four original
leases free and six unchanged model stat tuples. Main/remote release and
active/ready mirrors are identical; core acknowledges. No Q2 GPU job,
reservation, waiter, restart or cleanup remains. Later GPU work needs fresh
admission. [Release](../config/q2-scaled-selective-window-release.json), SHA256
`34d41ad1eb66648c9822249b8a76eefc94fb70fa2463057f80fb38a581782399`.

Previous Q2 window is released at 2026-10-04T23:51:12.818938Z after the new grouped
Q8 component and only its new original exact2048/tg128 model. Command exits are
0/0/0 and 0/0/0/0; four component and 26 model artifacts verify. No qualified
comparator or old component cohort rerun, full curve or cleanup occurs. New PP
1495.403157 adds no observed gain over saved parent 1496.830907; all 21 model
input/output/logit files are exact to the parent. Closure verifies 584 recorded
identities / 457 groups absent, empty KFD, four original leases free and six
unchanged model stat tuples. Main/remote release and active/ready mirrors are
identical, and core acknowledges. No Q2 GPU job, reservation, waiter, restart
or cleanup remains. Later GPU work needs fresh admission.
[Release](../config/q2-q8-grouped-window-release.json), SHA256
`5f9870a0d33b98de64236275a9b69b5ddf6802cb52d91f2efb6ed88da2183e00`.

Previous Q2 window is released at 2026-10-04T23:08:53.407509Z after one diagnostic
trace of the saved MoE candidate, same original2048 input and no compilation.
All five commands exit0 and24 artifacts verify. No new benchmark headline,
qualified comparator/component rerun or curve. Closure verifies568 recorded
identities/444 groups absent, KFD empty, four original leases free and six
unchanged model stat tuples. Core acknowledges; no Q2 job,reservation,waiter,
restart or cleanup remains. Later GPU work needs fresh admission.
[Release](../config/q2-fixed-moe-profile-window-release.json), SHA256
`ffefaeb6b3426d484a7faaa62b1cbba921101808eb019db30c7c47d890bea71e`.

Previous Q2 window is released at 2026-10-04T22:44:59.016645Z after only the new
MoE-only deferred-norm model. Four commands exit0 and26 artifacts verify;
PP1496.830907 uses the unchanged original exact2048 input/timers. No qualified
comparator or old synthetic component is rerun. Closure verifies555 recorded
identities/433 groups absent, empty KFD, four original leases free and six
unchanged model stat tuples. Core receives the release; no Q2 GPU job,
reservation, waiter, restart or cleanup remains.
[Release](../config/q2-hc-moe-deferred-run-window-release.json), SHA256
`362223d3c1e1af5a7bb86973b7a24949c5d0e66ca59b449f50e6b35ab2821308`.

Previous Q2 window is released at 2026-10-04T22:14:00.789800Z after only two new
BN64 component candidates. Both retain 0/0/1, 88 artifacts and 112 timings;
no model is selected and no qualified inference reference is rerun. Closure
verifies 543 recorded identities/423 groups absent, KFD empty, four original
leases free and six unchanged model stat tuples. Core receives the release;
no Q2 GPU job/reservation/waiter/restart/cleanup remains.
[Release](../config/q2-hc-bn64-run-window-release.json), SHA256
`b92613d5bd00bb1daa40f83b1496ed93d86f0dd2d8e45d6f123eefd8b106a08d`.

Previous Q2 window is released at 2026-10-04T21:42:54.671907Z after only two new
BK128 component candidates. Both retain 0/0/1, 88 artifacts and 112 timings;
no model is selected, no qualified inference reference is rerun. Closure
verifies 528 recorded identities/411 groups absent, KFD empty, four original
leases free and six unchanged model stat tuples. Core receives the release;
no Q2 GPU job/reservation/waiter/restart/cleanup remains.
[Release](../config/q2-hc-bk128-run-window-release.json), SHA256
`e59cb283620d253f08dd654b8413c76a9ddefeb2ddaa452faf5dd7ddca01c5fc`.

Previous Q2 window is released at2026-10-04T21:17:36.767684Z after two HC BK256
components and only the selected new bounded fixed2048 model. Actual component
exits0/0/1 each remain; model exits0/0/0/0,26 artifacts verify, PP1477.969324.
Qualified model references are not relaunched. Closure verifies513 retired
identities/399 groups, empty KFD, four original leases free and six unchanged
model stat tuples. Core acknowledges; no Q2 GPU job/reservation/waiter/cleanup
remains. [Release](../config/q2-hc-bk256-run-window-release.json), SHA256
`1ce3548048452661f65ebe3282a1ab1ccc571dfe1962553b499621d26be29810`.

The BK128 source/CPU preparation reserved no GPU. Its16-file .157 host
capsule passes23/23 Debug/ASan each; it permits two new components, then at
most one selected new model on the original2048 input. Core is notified.
Admission at 21:38:45.992974 UTC from the BK256 release verified 520 identities
absent, empty KFD, original lease/model identities and thermal policy, checkpoint
3c39f1d. The window is closed above. Any new GPU run needs fresh admission.
[Frozen scope](../config/q2-hc-bk128-plan.json).

Previous Q2 window: **released at2026-10-04T19:29:44.457368Z** after two new
retained original-Q2 compositions, checkpoint `69f6d82`. Eight model/build
commands exit0;52 artifacts verify. Historical controls are not relaunched.
PP1451.924906 /1452.143206 remains below fixed UD. Q8+row replay stays exact
to Q2; norm reproduces the previous norm logits and unchanged output tokens.
Closure checks457 process identities/353groups retired, KFD empty, four
original lease inodes free and six unchanged model stat tuples. Main/remote
release/active/ready and the registry mark closure; core receives the receipt
and confirms no .157 job/build/reservation/waiter. No Q2 .157 job, reservation,
waiter, restart or cleanup remains. [Release](../config/q2-reaudit-composition-window-release.json),
SHA256 `db34273d6a5653ec9f6da329e1ee6541a0b836204c3fa84636cecff0163623a7`.

Admission at19:14:09.380979UTC follows23/23 Debug and23/23 ASan/UBSan host
CTest on .157,447 retired identities/345groups, empty KFD, four original
lease inodes free and six unchanged model stats. Scope is exactly two new
candidate-only exact2048 model arms, no controls or curve. Both terminate
and are collected before the verified release above.
[Admission](../config/q2-reaudit-composition-window-admission.json), SHA256
`f3693fc0ad79e6876ec0d71f6bbb4664ace045aff944ffe624fc8ae382c9c6d8`.

Previous Q2 window: **released at2026-10-04T18:52:57.171009Z** after the
owner-requested candidate-only shared-Q8 fixed model test. Four command exits
are0,26 artifacts verify, and all21 Q2 input/output/logit files replay exactly.
PP1446.083285/TG25.10338822 do not meet fixed UD PP parity. Historical controls
are retained without rerunning. Closure verifies440 identities/339groups
retired, empty KFD, four original lease inodes free and six unchanged model
stat tuples. Remote/main release/active/ready and registry record closure;
core acknowledges. No Q2 job, reservation, waiter, restart or remote cleanup
remains. [Release](../config/q2-shared-q8-fixed-model-window-release.json),
SHA256 `4d03311f23c5a3bb1071939424bcb067fb9ccb8e373a7e88b10190f4d23a870d`.

The owner explicitly authorized direct coordination messages between the Q2
and core/server LIE threads. This authorization persists: do not ask for user
confirmation for each message. GPU ownership still follows current coordinated
windows and the existing four nonblocking leases.

Latest Q2 component R3 is released at2026-10-04T18:10:39.735343Z. Exits0/0/1
and97 artifacts retain both passing timing and failed independent format
qualification. Closure verifies428identities/329groups retired, empty KFD,
four original lease identities free and six model stat tuples unchanged.
Main/remote release/active/ready and the shared registry mark closure; core
acknowledges. No Q2 .157 job/build/reservation/waiter/restart or cleanup remains.
[Release](../config/q2-shared-q8-producer-r3-window-release.json), SHA256
`7fc079af128dc0d5c8fcf1ce3a835046440429a2e652011cbe716931628725c4`.
The subsequent external-source audit is read-only and takes no GPU window.

Previous Q2 component R2 is released at2026-10-04T17:55:30.661335Z. Exits0/0/1
and92 artifacts are preserved. All five whole GPU shapes match; CPU format
oracle fails on12 rounding-boundary codes at2048. No timing samples or model
qualification. Closure checks417identities/320groups retired, empty KFD,
four original leases free and six unchanged model stats. Core acknowledges,
has no `.157` job/reservation/waiter/build and confirms no supplementary
confirmation is needed for a fresh Q2 component admission. Q2 currently has
no job/reservation/waiter/restart. R3 plan binds an independent serial GPU
format oracle and numerical verdict aggregation; new admission is required.
[Release](../config/q2-shared-q8-producer-r2-window-release.json), SHA256
`b2ba0d8515552ca8266523a8b60428dd70a03d114d396a8281d8eddfa98a6dc9`.

Previous Q2 component is released at2026-10-04T17:44:28.780292Z. R1 exits0/0/1
and32 verified artifacts are retained, including eight exact whole GPU pairs
and the CPU scalar Q8 format failure. Closure checks406identities/311groups,
empty KFD, four original leases free and six unchanged model stats. Main/remote
active/ready and registry mark release; core acknowledges. Q2 has no job,
reservation, waiter, restart or cleanup. R2 host Debug/ASan22/22 each pass;
the corrected oracle is prepared for a fresh admission, with identical GPU
source and original gates. Core confirms its GPU gates are not yet ready and
will not interleave. Its `.161` work remains independent.
[Release](../config/q2-shared-q8-producer-window-release.json), SHA256
`742b5fd0152c1902eca3e74e6c2d0b0cf37eb172b4f026d925f06b1732842c00`.

R1 was admitted at2026-10-04T17:41:00.336443Z, checkpoint
`73ae744`, after host Debug/ASan22/22 each on `.157`. Fresh admission checks402
retired identities/308groups, empty KFD, four original lease inodes free and
six unchanged model stat tuples, CPU37.25/GPU35C. The raw-HC shared-Q8 fixture
alternates unchanged reference/candidate/repeated control at2048; no model or
context curve. Core confirms no `.157` job/reservation/waiter and no interleaving;
its `.161` job is independent. Main/remote active/ready and registry mark
admission. The later release above closes this window.
[Frozen protocol](../config/q2-shared-q8-producer-plan.json),
[admission](../config/q2-shared-q8-producer-window-admission.json), SHA256
`117eceb9896ffafe3481363f90f6e1c962971424c04467e785bd1269efde7275`.

Latest Q2 window: **released at2026-10-04T16:39:20.111498+00:00** after the
owner-requested four-arm exact2048 original-weight model comparison. All22
host/model command exits are zero and111 artifacts verify. Candidate PP remains
inside unchanged-control variation; all output tokens match, but logits change.
The candidate stays isolated at the owner's request; no promotion or curve.

Release verifies395identities/302groups retired, empty KFD, four original lease
inodes free and six unchanged model stat tuples, CPU40.375/GPU38C. Main/remote
release/active/ready receipts and the shared registry mark closure; core
acknowledges. No Q2 GPU job, reservation, waiter, restart or remote cleanup remains.
[Release](../config/q2-norm-fixed-model-window-release.json), SHA256
`211d02b886ef3b92d664baef4c1f1a7e817f83690b733b43556ce31c537e182e`.

Admission at2026-10-04T16:18:25.143370+00:00 uses checkpoint`875ce41` and
verifies375 retired identities, empty KFD, four original lease inodes free,
six unchanged model stat tuples, CPU37/GPU36C. Core confirms no `.157`
reservation/interleaving. Host Debug and ASan/UBSan pass22/22 each. Mixed-Q2
before/candidate/mixed-Q2 after/pristine-UD each rebuild MMQ and use the frozen
historical tester/input/timers. The owner explicitly admits the exploratory
run after the component rejection; acceptance gates remain unchanged.
[Admission](../config/q2-norm-fixed-model-window-admission.json), SHA256
`20f97fa57f12da98fdcfd4bfd7a0046066d0d0b8b2d2c9bf06c9ece9da9dd814`.

Previous Q2 window: **released at 2026-10-04T15:58:30.649805+00:00** after
three existing HC-library fixtures at2048 rows, reference/candidate/reference.
All120 artifacts verify; each arm retains exits0/0/1. Candidate fails the
frozen timing and exact-output gates; that gate admits no model/curve. The later
owner-requested model run above retains the rejection. Admission at
15:51:13UTC uses checkpoint`b1edb1d`, after core confirms no .157 reservation
and new Debug/ASan host scopes pass22/22 each.

Release verifies368identities/280groups retired, empty KFD, four original
lease inodes free and six unchanged model stat tuples. Main/remote release,
active, ready and shared registry record closure; core is notified. No Q2
GPU job, reservation, waiter, restart or remote cleanup remains.
[Release](../config/q2-norm-fixed-window-release.json), SHA256
`9eb49b9a17da57ec2d5681debfb925c2bc9efad80ed84519c56bb3a3e1733a5b`.

Previous Q2 window: **released at 2026-10-04T15:11:53.598809+00:00** after
four native d0-only arms, each with three measured samples. All 32 model
command exits are zero and all 68 artifacts verify. Admission at 14:55:08 UTC
uses checkpoint `14749b4`, after core confirms no .157 reservation. The
candidate has exploratory per-prompt PP differences with identical Q2
histories. It has not measured improvement over the fixed 1443.673 reference;
no full sweep or quality/parity promotion follows.

Closure verifies 349 identities/265 groups retired, KFD empty, four original
lease inodes free and six unchanged model stat tuples. Main/remote release/
active/ready and registry record closure; core acknowledges the receipt.
No Q2 GPU job, reservation, waiter, restart or remote cleanup remains.
[Release](../config/q2-norm-point-window-release.json), SHA256
`46467517d11ba4819f98ba7d8560a0ef99676924bcfc0b8d1b7e74beedbdf300`.

Previous Q2 window: **released at 2026-10-04T14:40:39.297041+00:00** after
one paired-norm component at 2040/2048 rows, without a model or full curve.
Admission at 14:38:21 UTC uses checkpoint `9165ea5`; core confirms no .157
reservation and remains on .161. Corrected host Debug/ASan each pass 22/22;
the first host cohort retains CTest exit 8. Component exits are 0/0/1 for
shared independent down failures, with all complete output pairs exact.

Closure checks 298 retired identities/227 groups, KFD empty, four unchanged
original lease inodes free and six unchanged model stat tuples. Remote/main
release/active/ready and registry record closure; core receives the receipt.
No GPU job/reservation/waiter/restart or remote cleanup remains. Post-release
collection recovers the same archive after a mode-specific size-bound fix;
one focused CPU-only collector check on .157 passes at 14:43:58 UTC.
[Release](../config/q2-norm-ragged-window-release.json), SHA256
`97a6a71b33891f4680d1cd63c37295ac2ebe7d57ecafdc014461f3b1c6773642`.

Previous Q2 window: **released at 2026-10-04T14:15:56.585533+00:00** after
three IQ2 live-stage components, nine zero command exits and 318 verified
artifacts. All 51 independent checks pass per arm; all 102 output arrays match.
The frozen performance gate does not select another model run. Existing host
22/22 Debug/ASan qualification is reused after sixteen exact file comparisons.
Admission at 14:10:02 UTC and checkpoint `7c01428` remain retained.

Closure verifies 283 identities/215 groups retired, KFD empty, four original
lease inodes free and six original model stat tuples unchanged. Main/remote
release/active/ready and the registry record closure; core is notified. No Q2
job, GPU reservation, observer/waiter, restart or .157 cleanup remains.
[Release](../config/q2-live-stage-window-release.json), SHA256
`5fbc4745618252e52b0590b7d562ae49538d3021762dd597c8fea6985191499d`.

Previous Q2 window: **released at 2026-10-04T14:00:26.756854+00:00** after
four complete native canonical 0–128K curves: ordered control, scaled-row input
reuse, repeated ordered control and pristine UD. All 32 model commands exit
zero and 68 artifacts verify; both complete Q2 histories match. Host Debug and
ASan pass 22/22 each. The candidate is not promoted; whole-curve parity remains
open. Admission at 13:21:19 UTC and checkpoint `1439037` remain retained.

Fresh closure verifies 271 identities and 206 groups retired, KFD empty, four
original lease inodes free and six original model stat tuples unchanged.
Remote/main release/active/ready and the registry record closure; core is
notified. No Q2 job, GPU reservation, observer/waiter, restart or .157 cleanup
remains. [Release](../config/q2-native-row-window-release.json), SHA256
`44b0d9b6acf998ceaa451fd9e8635df9328a3e5bb497bf74a93642213f063607`.
[Admission](../config/q2-native-row-window-admission.json) remains immutable.

Latest Q2 window: **released at 2026-10-04T13:07:56.099871+00:00** after
three scaled-row GPU components, without an original model. Fresh admission
at 13:02:29 UTC followed core's explicit no-reservation confirmation and all
original lease/process/KFD/model-stat/thermal checks. Host Debug and ASan/UBSan
pass 22/22 each. All three components complete timing and retain exit 1 for
the same fifteen independent numerical rejections; 234 component artifacts
and seven host artifacts verify. No additional numerical change is observed.

Closure verifies 220 identities and 168 groups retired, KFD empty, all four
original lease inodes free and all six original model stat tuples unchanged.
Remote/main active/release/ready receipts and the registry retain closure;
core is notified. No Q2 job, reservation, observer/waiter, restart or .157
cleanup remains. [Release](../config/q2-scaled-row-window-release.json), SHA256
`2b759f6bbfa049d2c5fca8913773884d4fedc3341d31ccc8255495fe63ad0f34`.
The candidate remains isolated; no new canonical model gain is established.

Latest Q2 window: **released at 2026-10-04T12:38:45.012717+00:00** after
four native C canonical curves. All 32 model commands exit zero and 68 model
artifacts verify; the four host cohorts bring totals to 56 zero exits and 96
artifacts. Closure verifies 201 process identities and 153 groups retired,
KFD empty, four original lease inodes EX|NB/free and six original model stat
tuples unchanged. [Release](../config/q2-native-scale-window-release.json)
SHA256 `e54cadce7133189886dc0d07808f644a16ee1a2c70b84058e16b4cf6a0f62c35`.
Remote/main release/active/ready receipts and the registry retain closure;
core receives the release message and may freshly admit. No Q2 job, reservation,
waiter, restart or remote cleanup remains. Scale reuse is not promoted.

Admission for the completed Q2 window: **admitted at 2026-10-04T12:01:24.937867+00:00** for
four complete native C canonical model curves. Source checkpoint `b5413ca`.
Fresh checks confirm the previous release is still latest, all retired groups
absent, empty KFD, four original lease inodes free and six unchanged model
stat tuples. [Admission](../config/q2-native-scale-window-admission.json)
SHA256 `7060d598d567170f23039c41d1f095ca1dc8905dd692fd71a06c423f6b40883b`.
Remote/main active/ready records and the shared registry retain ownership;
core is notified. Q2 held the bounded sequential window until the verified release above.
No remote cleanup, tuning or additional candidate interleaving is admitted.
The new scaled-row-reuse source is local static preparation only.

Previous Q2 window: **released at 2026-10-04T11:20:32.723493+00:00** after four
IQ2 prefill reuse component arms. Host Debug/ASan pass 22/22 each, all 18
commands exit zero and 431 artifacts verify. Fresh closure retires 129 process
identities and 97 groups, checks KFD empty, all four unchanged leases free and
all six original model stat tuples unchanged. Remote/main release/active/ready
and the registry record closure; core receives the release message.
[Receipt](../config/q2-iq2-prefill-reuse-window-release.json) SHA256
`25e8774fc34b98dea48eabfdd26e9f021562bbae63a066b6e517f06ae537a44b`.
No Q2 job, GPU reservation, observer, waiter or restart remains. No .157 cleanup
occurs. Scale reuse is selected for model validation through core's pending
native C canonical bench; this selection admits no model run or new GPU window.

The subsequent **CPU-only** `q2-native-curve-host-r1` runs on .157 at
11:33:18–11:33:48 UTC. Debug and ASan/UBSan each pass 22/22, six commands exit
zero and seven artifacts verify. It neither acquires GPU leases nor loads a
model. Core is informed. The native scale curve remains local preparation,
pending a clean qualified client snapshot and fresh coordinated admission.

The CPU-only `q2-native-curve-host-r2` extension finishes at
11:43:39 UTC with 22/22 Debug and 22/22 ASan/UBSan, six zero exits and seven
verified artifacts. Core reconfirms no GPU reservation and identifies its
local CPU conformance as separately owner-authorized. Q2 prepares a further
native-client conformance cohort on .157 after the clean core checkpoint.
Neither these host checks nor the prepared admission script reserve a GPU
window. The prior verified release remains the last Q2 ownership transition.

CPU-only host-r3 and native-client conformance finish at 11:55 UTC with
22/22 and 3/3 respectively in both Debug and ASan/UBSan. All twelve commands
exit zero and fourteen artifacts verify. Client source is frozen from clean
core commit `b598e4c` (1287 files), independently of the existing server.
These cohorts acquired no GPU lease and loaded no model. Core is informed;
a fresh four-arm native canonical model admission is the next gate.

Admission at **2026-10-04T11:14:21.008139+00:00** follows core's explicit statement
that it has no reserved window and fresh original-lease, process, KFD, thermal
and model-stat checks. The previous counting release is still latest in the
registry. The scope is exactly four sequential components: reference, scale,
grid and repeated reference, all without an original model. Checkpoint `a405f48`.
[Admission](../config/q2-iq2-prefill-reuse-window-admission.json) SHA256
`914db6a8299036c5854147b9ac5a64482cd93c4318ff495ce4b279aedc0244d9`.

Previous Q2 window: **released at 2026-10-04T10:59:08.481566+00:00** after all
four historical counting arms. Their 16 command exits are zero and 104 artifacts
verify. Both host cohorts and the initial configure failure (exit 1, no model)
remain in the closure audit. Fresh checks retire 106 identities and 79 groups,
verify empty KFD, four unchanged original leases free and six original model
stat tuples unchanged. Remote/main release/active/ready and the registry record
closure. [Release](../config/q2-counting-regression-window-release.json) SHA256
`0b931377b0fcbbb43302047f5172a44fa5cfc34b75792e66ec2bb4cb4089312f`.
Core is notified. No Q2 GPU reservation, job, observer, waiter or restart remains.
No cleanup occurs on .157. Further DeepSeek prefill probes are local source and
static device-assembly preparation only; they have no GPU admission.

Previous Q2 window: **admitted at 2026-10-04T10:30:08.545635+00:00** for
four frozen historical counting replays. Admission verifies retired process
groups, empty KFD, four unchanged free leases and six original model stat tuples.
The initial CMake attempt is preserved with exit 1 and no model access; after
fixture-root correction, host-r2 again passes 22/22 Debug and 22/22 ASan/UBSan.
The amended plan replaces only the failed legacy label with legacy-r2. Source
checkpoint `e033d08` retains the correction. Core is notified, all arms remain
sequential and no remote cleanup occurs. [Admission](../config/q2-counting-regression-window-admission.json),
[amended plan](../config/q2-counting-regression-plan.json).

Previous Q2 window: **released at 2026-10-04T10:16:14.814706+00:00** after all
four mixed-map canonical curves. All 20 model commands exit zero and 120 model
artifacts verify; the two complete Q2 history comparisons are exact. Fresh
closure checks 70 recorded identities and 50 groups retired, empty KFD, four
unchanged original leases EX|NB/free and six unchanged model stat tuples.
Remote/main active/release/ready receipts and the shared registry record closure;
[receipt](../config/q2-iq2-mixed-model-window-release.json) SHA256
`5b171da1f0cd4a4d64faf78fe7d07ab07b9a36a6da17dc4c36afc00df35f60f5`.
Core receives the release message. No Q2 workload, reservation, waiter or restart
remains, and no cleanup occurs on .157. A historical counting regression check
is local preparation only and requires a fresh admitted window.

Previous Q2 window: **admitted at 2026-10-04T09:40:03.638575+00:00** for
four complete canonical 0–128K curves: ordered Q2, mixed128/64 Q2, ordered
Q2 repeated, then UD, all with full MMQ rebuilds and the same frozen C17 core.
Core explicitly confirms it retains no .157 window, then acknowledges this
admission. Fresh original-lease, retirement, KFD, six-model-stat and thermal
checks pass; the previous Q2 release is still the latest registry event.
Source checkpoint is `452b0dd`. Remote/main receipts and the shared registry
record admission; [receipt](../config/q2-iq2-mixed-model-window-admission.json)
SHA256 `4b75724b77418fca00373ff529fdb17f723e2d8f14a866175099a3f11579124a`.
Q2 retains this bounded window until verified release. No .157 cleanup occurs.
Outgoing coordination messages now succeed.

Previous Q2 window: **released at2026-10-04T08:32:30.689733+00:00**. The previous
Q2 release remains latest at fresh08:28:59 admission, with no intervening core
admission. Under continuing owner authorization, both bounded mixed-tile
component arms complete with six zero command exits and28 verified artifacts.
All ten output pairs are exact; no original model is loaded. Fresh closure
checks31 process identities and24 groups retired, empty KFD, four unchanged
original lease identities EX|NB/free and six unchanged model stat tuples.
Remote/main `run/q2-iq2-mixed-window-release.json`, shared registry and
[tracked receipt](../config/q2-iq2-mixed-window-release.json) retain SHA256
`a60daa4f4328529c0184f3aa2704fe5cf1801a570964f59c91eb8bef2885c8a0`.
Core may freshly admit; no Q2 GPU job, reservation, observer/waiter or restart
remains. Outgoing MCP fails; no message delivery is claimed. Source/evidence
remain persistent, and no cleanup occurs on .157.

Latest Q2 window: **released at2026-10-04T06:36:53.263312+00:00**. Core first
explicitly returns the GPU with canonical HTTP release SHA
`dbbae9d785b1895da0b43420b7d676717e583f6d485cf725d4d35be339354840`.
Fresh Q2 admission at06:30:58 UTC rechecks130 retired identities,128 empty
groups, KFD empty, four original free leases and six unchanged model stat
tuples. Three IQ2 epilogue component arms then finish with nine zero command
exits and318 verified artifacts. Neither candidate establishes a uniform
component improvement; no model comparison is admitted.

Closure verifies12 new PID/start identities and9 groups retired, KFD empty,
all four original lease identities EX|NB/free and all six model stats unchanged.
Remote/main `run/q2-iq2-epilogue-window-release.json`, the shared registry and
the [tracked receipt](../config/q2-iq2-epilogue-window-release.json) record SHA
`2c5f328a762c9ffe3172c566767c4e3126e74ac09cae9a4a488e567320104160`.
Core may freshly admit its next window. Q2 has no job, observer/waiter, GPU
reservation or restart. Outgoing MCP transport still fails; persistent receipts
are the fallback and no outgoing delivery is claimed.

At **2026-10-04T05:27:18.259183+00:00**, Q2 freshly revalidates closure in
response to core's incoming request. The original routing release remains
canonical at04:21:50 with SHA
`e8b81c54690b78c5ff075d5234c0258900d7c78095a6c2adc68f83e1555bb94e`.
The additional observation includes the subsequent CPU-only cohort: all22
recorded identities and17 groups are retired, including model supervisor
3401659/start165253067. The four original lease device/inode identities are
unchanged and EX|NB/free, KFD is empty and all five original model stat tuples
are unchanged. Verification descriptors are closed before the SSH command ends;
this acquires no new GPU window or standing reservation.

Fresh remote receipt:
`run/q2-core-handover-revalidated-20261004T0505.json`, SHA
`c87a48d14c345243acca032f16d389b9e8eaf968e61a4cb5e73e7364516c0682`.
The actual observation time is the `at` field above. Byte-identical copies are
in main `run/q2-core-handover-revalidated-20261004.json` and the
[tracked receipt](../config/q2-core-handover-revalidated-20261004.json).
Core confirms it has no live job/waiter/lease/reservation and requests its next
HTTP window. It may freshly admit after its own checks; Q2 has no scheduled
job, waiter or restart. Incoming coordination works; outgoing MCP still fails
at transport. Main readiness records carry both receipt paths and hashes;
message delivery is not claimed.

Latest state: **released at 2026-10-04T04:21:50.647379+00:00**. Host 20 Debug/ASan
and the full Q2 routing profile complete; 11 command exits are zero and 37
artifacts verify. Fresh closure confirms 15 owned identities and 11 groups absent,
empty KFD, four original lease identities EX|NB/free and five model stats
unchanged. Remote/main `run/q2-route-profile-window-release.json` and registry
record release; SHA256 `e8b81c54690b78c5ff075d5234c0258900d7c78095a6c2adc68f83e1555bb94e`.
No Q2 job, waiter, reservation or restart remains. Core has requested the next
window and may freshly admit it. The next Q2 epilogue candidate is local-only
preparation; no component build/run is admitted. Outgoing MCP transport fails;
ready/active receipts record release and delivery is not claimed.

The subsequent **CPU-only** `q2-epilogue-host-r1` qualification runs on `.157`
at04:50:43–04:51:13 UTC without acquiring any GPU lease or loading a model.
Both21/21 Debug and21/21 ASan/UBSan pass; all six commands exit zero and seven
artifacts verify. The policy's GPU admission requirement remains in force;
this host-only path builds with `Q2_HIP=OFF` and does not take the reserved
core window. Fresh closure at04:52:32 UTC verifies seven PIDs/six groups absent,
KFD empty and the GPU registry still at the previous release. No Q2 job or
waiter remains. The main readiness receipt marks the host gate complete and
the three GPU arms pending verified core handover.

Read-only revalidation at04:40:52 UTC still finds that release latest in the
remote registry and KFD empty. No live remote handle is being waited on and
this idle observation does not transfer the next window from core. Q2 prepares
the complete epilogue comparison locally, including an early-exit variant;
no remote source, build, runtime, waiter or restart is started. Direct read
and message tools again fail at transport. Main readiness receipts remain
the fallback and require verified core handover before Q2 GPU admission.

Previous admission: **2026-10-04T04:10:27.186037+00:00**, one bounded Q2 routing
diagnostic window. The previous release is still the registry's latest event;
fresh checks verify 39 processes/26 groups retired, KFD empty, four original
leases unchanged/free, five model stats unchanged and CPU at or below 60 C.
The scope is host 20 Debug/ASan followed by one full canonical 0–128K routing
profile with unchanged ordered-IQ2 kernels and original PLE. Host 20/20 passes
both configurations, with six command exits zero and seven verified artifacts.
The model runner 3401659/start 165253067 is verified live at 04:16:10 UTC; no
overlapping job or restart is scheduled. Q2 holds this window through verified
closure. Core's incoming 04:09:46 observation requests the next window, which
is reserved for core after release. Outgoing MCP fails; main ready/active and
remote admission/registry receipts remain the coordination fallback.

Previous state: **released at 2026-10-04T03:51:19.663070+00:00**. All five PLE
canonical cohorts complete, with 26 command exits zero and 127 artifacts verified.
Fresh closure checks 39 owned identities and 26 groups retired, empty KFD, four
original lease identities EX|NB/free and five model stat identities unchanged.
Remote/main `run/q2-ple-curve-window-release.json` and the shared registry record
release; SHA256 `83536aa9691a7607234f29a8a39b775123aa408617881f8cccc6f00fdefd7c9b`.
No Q2 workload, waiter, reservation or restart remains. Core may freshly admit
its next window. Outgoing MCP transport fails and delivery is not claimed;
ready/active receipts also record release. PLE does not establish a stable
additional model gain, and full Q2/UD parity remains unmet.

Previous admission: **2026-10-04T03:11:36.046620+00:00**, Q2 takes a new bounded
canonical PLE window. Read-only observation at 03:10:50 finds the preceding
release still latest; no core admission intervenes. Fresh checks verify its
15 recorded processes and 12 groups retired, empty KFD and four original lease
identities EX|NB/free. Remote/main `run/q2-ple-curve-window-admission.json` /
`run/q2-ple-curve-window-active.json` and the registry record admission. The scope
is host21 Debug/ASan, then ordered Q2 control, PLE plus ordered Q2 candidate,
unchanged ordered control again and pristine UD, all canonical 0–128K with full
MMQ rebuilds. Q2 retains the window until verified release. No tuning, dependency
installation, original-model mutation or interleaving is admitted. Outgoing MCP
fails; persistent ready/active receipts are the agreed fallback.
Host Debug/ASan subsequently pass21/21 each. The first control is running under
PID3379757/start164901713, freshly observed live at03:14:36 UTC. No restart or
second overlapping arm is scheduled.

Previous state: the PLE/WMMA component window is **released** at
2026-10-04T02:58:06.736101+00:00. Host Debug/ASan pass 21/21 each, both GPU
components finish, all 12 command exits are zero and 59 artifacts verify. Fresh
closure checks 15 recorded processes and 12 groups absent, empty KFD and all
four original lease identities EX|NB/free. Remote/main
`run/q2-ple-wmma-window-release.json` and the shared registry record release;
SHA256 `bdf97e04c9f5c9589f939ab97f7e3bcad036e54d12f29511fb6c4d8247f0baa6`.
No Q2 job, waiter, reservation or restart remains. Core may freshly admit its
next window. Outgoing MCP fails and delivery is not claimed. The WMMA candidate
is numerically exact but slower; no model arm follows. PLE canonical wiring is
local preparation only and needs a separate admitted window.

Previous admission: at **2026-10-04T02:53:10.033727+00:00**, Q2 freshly verifies
core's sampled-window release and Point's completed projector copy. All 40
recorded processes are absent, KFD is empty, the four original lease identities
are EX|NB/free, five original model stat identities are unchanged and CPU is
39.375 C. The shared registry and remote/main receipts admit the bounded paired
PLE host cohort plus two IQ2 WMMA component arms. No original model run is
admitted. Each arm reacquires the original leases; Q2 retains this window until
verified closure. Point/core's subsequent incoming acknowledgment confirms the
handover. Outgoing MCP fails; no delivery is claimed and persistent receipts
provide coordination. No tuning, dependency installation or foreign mutation
is included.

Previous state: the **canonical IQ2 model window is released** at
2026-10-04T01:33:37.055967+00:00. All five cohorts finish, all 26 command exits
are zero and 127 artifacts verify. Fresh closure checks 39 owned identities
and 26 command groups retired, empty KFD, the four original lease inodes
EX|NB/free and five model stat identities unchanged. Remote/main
`run/q2-iq2-curve-window-release.json` and the registry record release; SHA256
`e5a7c1efcefa9fac74067b9f787457dc993146b8a32edf3a81ce80145c750016`.
No Q2 workload, reservation, waiter or restart remains. Core may admit its
next window with fresh checks. Outgoing MCP fails and delivery is not claimed.

Read-only revalidation at 01:54:45 and 02:17:37 UTC finds that release still
latest in the registry and KFD empty. Core subsequently locates and explicitly
acknowledges the receipt/SHA; it will admit its 18-arm sampled window after
fresh retirement/lease checks. Q2 stays local-only for paired PLE host wiring
and the distinct IQ2 WMMA sign-load component. Main
`run/q2-core-handover-confirmed.json` and `run/q2-iq2-wmma-signs-ready.json`
retain the handover and pending plan. No Q2 staging, runtime, interleaving,
observer or restart is scheduled; an idle observation is not a live-process wait.

Previous admission: the canonical IQ2 model window was admitted at
2026-10-04T00:51:48.380268+00:00, after core explicitly releases its integrated
window at 00:47:22.850674 UTC. Release SHA256 is
`81abc9e5d930980df8a9a574d3786b725dc05bf28a86cd056b0225f120bacbf8`.
Fresh checks verify all 28 core identities and 13 groups absent, empty KFD,
the four original lease inodes EX|NB/free and CPU 38.75 C. Remote admission,
main ready/active receipts and shared registry record the bounded host plus
full-MMQ Q2 baseline / ordered IQ2 / UD canonical 0–128K campaign. Host checks
pass 19/19 Debug and ASan/UBSan before the baseline build. The baseline completes
at 01:02:10 UTC, all five exits zero and all 30 artifacts verified. The ordered
candidate starts at 01:03 UTC; Q2 retains the window through the UD arm and
verified closure. No interleaving,
dependency, tuning, foreign termination, model mutation or restart is included.
The separately prepared PLE source has no admitted model arm.

At 01:11:35 UTC the IQ2 candidate completes all eight depths, five command
exits zero and 30 artifacts verified. All 20 request/output histories replay.
The unexpectedly large PP rise, despite unchanged tiled prefill, justifies a
single unchanged Q2 control immediately after candidate and before UD. Fresh
follow-up admission at 01:15:08.800389 UTC verifies 23 owned identities absent,
empty KFD and all four unchanged lease inodes EX|NB/free. Remote/main receipts
and the shared registry record this bounded addition. Outgoing MCP transport
fails; delivery is not claimed. Core subsequently confirms Q2 retains `.157`
and prepares its future native-sampling work offline only.
The control finishes at 01:23:20 UTC with exact history and five exits zero;
UD follows as the final admitted arm. Q2 will provide verified window closure.

Previous state: IQ2 component window **released** at
2026-10-04T00:07:51.297211+00:00. Six cohorts complete with 28 command exits
zero and 474 artifacts verified. Fresh closure checks 34 own processes/groups
retired, empty KFD and all four original lease identities EX|NB/free. Remote
and main `run/q2-iq2-signs-window-release.json` and the shared registry record
closure; SHA256 `2229f3cd178b2992f4532c3bc25b66881e9c97e7ced6972641ea91197fb25ea7`.
No Q2 reservation, waiter, restart or model run remains. Outgoing MCP transport
fails; no delivery is claimed. The initial comparison's exact-replay exit 1
is preserved separately from its successful GPU command exits. The ordered
variant passes all 110 full-buffer comparisons with 41.364% less component
time; a new canonical model window still requires fresh admission.
Core subsequently observes the verified release at 00:12:05 UTC and requests
its root032d integrated qualification window. Q2 explicitly cedes that next
window; its model-curve plan is local only, with no staging or reservation.
The main ready receipt records this handover while outgoing MCP is unavailable.
Core admits `gpu-integrated-032d-r1` at 00:20:40 UTC for its integrated
qualification. Read-only observation subsequently finds the controller
terminal at its failed fourth arm, with no enclosing window release. This
does not return the window to Q2 or qualify as a live-process wait. Q2's
canonical IQ2 mode/analyzer/plotter are local preparation only; new host and
model execution waits for verified core handover. No source staging occurs.
Core confirms the terminal controller and explicitly retains ownership for
an isolated corrected consumer continuation, followed by its remaining
RAM/SSD/reactive arms. Q2 acknowledges that retained window; the local ready
record is not a reservation and no gap is used for host or model tests.

Previous admission: IQ2 component window admitted at
2026-10-03T23:46:15.006257+00:00. Core released its clocked window to the
bounded Point copy; copy-r2 reports VERIFIED, both endpoints exit 0 and leases
released. Fresh Q2 admission verifies all 30 core/copy process identities
absent, KFD empty, original four lease identities EX|NB and thermal readings.
The registry contains no intervening admission. Main
`run/q2-iq2-signs-window-active.json` and remote
`run/q2-iq2-signs-window-admission.json` record the bounded host/component
window through the agreed fallback. Outgoing MCP transport fails; delivery
is not claimed. No original model run was admitted. A recorded component-only
follow-up adds the ordered-scale candidate and a reverse-order reference
after the initial scale-rounding difference; both host cohorts are retained.

Previous state (2026-10-03T23:03:30.243030+00:00): the canonical profile window
is released. All five cohorts and 26 commands finish successfully; 127 artifacts
are collected. The release verifies 39 recorded processes/groups retired,
empty KFD and the four original lease identities acquired EX|NB then released.
`run/q2-curve-profile-window-release.json` exists remotely and in the main local
repository; the shared registry records the release. Direct outgoing thread
delivery still fails at MCP transport. Core explicitly read the receipt and
acknowledged taking its ten-arm follow-up window with fresh admission. Q2 now
performs local source/report work only, including the official DeepSeek audit;
there is no Q2 reservation, waiter or automatic restart.

The initial Q2 campaign retired at 2026-10-02 01:31:56 UTC and handed its
window to core/server. Core-gpu-r2 completed at 02:13:52.976 UTC with children
retired, KFD empty, four lease identities unchanged/free and port 8000 empty.
The core thread explicitly returned the window to Q2 until verified release.
Its next prefix-cache implementation is local only while Q2 owns this window.

Q2 profiler CPU validation and both traces completed successfully. The down
optimization passed operators but failed the declared model-frontier limit;
its source is retained as a rejected experiment and the active runtime restored.
Final GPU sampling retired at 03:12:12.768 UTC. Fresh closure at 03:14:56.579 UTC
verified 34 command PID/start identities and owned groups retired, KFD empty,
four expected lease identities acquired EX|NB and released. All eight arms'
results were collected and hash verified, including three operator failures.
The core thread received the explicit handover. No Q2 remote job, waiter or
automatic retry remains; further Q2 GPU work needs a new coordinated window.
The core thread may proceed with its next cache qualification campaign.

The fixed runner acquires existing locks in pipeline/download/qualification/shared
order, EX|NB, checking the recorded device/inode identities. It records current
KFD and readable device/model handles, memory and power observations, source/
binary/model identities, start/end and actual exits. It stops only its own
child process group on failure. Desktop clients and inaccessible processes
limit observation; lease ownership is not universal device exclusivity proof.

No DS4 source, service, build, cache, model or qualified evidence may be changed.
No dependency installation, model conversion, foreign termination or tuning is
authorized. Runtime tests stay on `.157`; source/report checks can be local.

The next integer scheduling candidate is prepared locally while core owns
state-gpu-r1. Device-only assembly analysis executes no GPU code. All new
remote checks (including CPU fixtures) wait for the explicit handover; no
background retry or implicit ownership of an idle gap is scheduled.

Core explicitly returned the window after state-gpu-r1 finished at
2026-10-02 04:06:08.841 UTC. Its reported fresh closure at 04:06:08.842 verified
32 supervisor/child identities retired, KFD empty, expected four leases free,
controller absent and no port8000 listener. Q2 acknowledged ownership for the
integer scheduling qualification; every build/GPU arm still performs its own
fresh admission. Core remains offline for reporting until Q2's verified release.

The integer scheduling campaign finished its final operator arm at
2026-10-02 04:20:13.819 UTC. Both candidates fail exact replay and were reverted;
no full-model run followed. Fresh closure at 04:22:17.419 UTC verifies four
runners absent, 15 command PID/start identities and owned groups retired, KFD
empty and the four expected lease identities acquired EX|NB and released.
All 150 artifacts are collected/hash verified. Core received explicit handover;
no Q2 remote job, waiter or automatic retry remains. Evidence is retained in
`evidence/q2-register-window-release.json` with closure command exit 0.

The owner then authorized exploratory performance measurement before fixing
numerical differences. Core explicitly confirms no active load/lease and grants
the next window to Q2, retaining its SSD preparation offline. Q2 acknowledges
four sequential C1 arms (fresh qualified Q2, bounded K, token barrier, pristine
UD), with fresh four-lease admission per build/GPU arm and verified final release.
The qualified runtime stays unchanged; experimental source trees are isolated.

All four exploration arms finish successfully, last model command retired at
2026-10-02 06:13:54.007 UTC. All 208 artifacts were collected/hash verified.
Fresh closure at 06:14:39.647 UTC verifies four runners absent, 16 command PID/start
identities and owned groups retired, KFD empty and expected lease identities
acquired EX|NB then released. Core received explicit handover. No Q2 remote job
or retry remains. The core thread was also informed of observed model-process
temperature maxima 92/95/97/98°C across the sequential arms. Qualified runtime
source remains unchanged; neither numerical failure is rewritten as a pass.

Core explicitly returned the next window to Q2 for HC F16 exploration, then
reconfirmed it after a local `.155` thermal abort: no core `.157` load overlaps.
All Q2 commands now require fresh CPU/GPU thermal readings and stop their own
process group at 85 C or a lower exposed sensor max/crit threshold. The initial
whole-library HC diagnostic build was stopped at CPU 86.625 C (GPU 48 C),
command exit -15, transport exit 1; no operator or model ran. Its immutable
receipt is `evidence/q2-hc-reference-r1`. The next diagnostic target compiles
only the original kernel translation unit with inherited numerical flags; it
does not disable the thermal guard or modify hardware policy.

HC exploration closes at 2026-10-02 07:13:11.718 UTC: 12 runners absent,
42 command PID/start identities and groups retired, KFD empty, expected four
lease identities acquired EX|NB and released. GPU48 C/CPU49.5 C. All 153 artifacts
are collected and hash verified, including thermal and build failures. The
explicit handover is stored at persistent remote run/q2-hc-window-release.json
and appended as window_release in the shared coordination registry. Direct
thread messages currently fail at the local MCP HTTP transport, so delivery
is not claimed. Core may take the released window with its own fresh admission.
No Q2 remote job, waiter or automatic retry remains.

Core acknowledged the HC release by reading this thread and reserves the next
`.157` window for SSD qualification (no GPU load had started at that message).
Q2's next HC prefill WMMA work is local source/test preparation only. Q2 will
not build or run remotely until a new explicit handover and fresh admission.
The previous release receipt is also readable locally at the main repository's
`run/q2-hc-window-release.json`; no conflicting Q2 owner or process exists.
If direct thread tools remain unavailable, this file is the agreed coordination
fallback; source preparation is not a GPU-window request or an automatic retry.

The owner now explicitly states that the GPU is used only by this fork. This
supersedes the earlier reservation for a future core SSD campaign: Q2 will
resume sequential `.157` checks from this fork after fresh four-lease admission
and verification that no already-started foreign load exists. Existing foreign
processes are never terminated. Core must not overlap this window. The 85 C
thermal stop and all original source/model ownership boundaries remain active.
This document is the agreed fallback while direct thread transport is unavailable.

The delayed core message announces SSD-gpu-r1 after the owner instruction. A
direct correction was attempted but failed with MCP transport error; delivery
is not claimed. Fresh read-only observation shows SSD arms actually ran, the
last 8K arm failed at 07:39:00.610 UTC and KFD is now empty. Q2 has launched no
remote build or runtime test. Core: do not start further SSD arms; report closure
and leave the next window to this fork per the owner instruction. Q2 continues
local preparation while establishing that the SSD controller has retired.

Core now explicitly releases SSD-gpu-r1 after its thermal stop. Its reported
closure at 2026-10-02 07:39:00.622 UTC verifies all six supervisor/child identities
and controller absent, KFD empty, four expected leases unchanged/free. Core
confirms no further remote load or retry. Q2 accepts this handover and resumes
its own sequential prefill checks with fresh admission and the same 85 C guard.

Q2 took the returned window: host fixtures pass8/8 Debug and8/8 ASan/UBSan;
q2-hc-prefill-reference-r1 acquires all four leases, builds and runs operators,
then exits1 on a numerical reference check (no thermal stop). No SSD restart
is authorized during this active Q2 window; core should remain local.

The owner explicitly revises the test temperature limit to98 C inclusive,
citing prior antirez/DS4 testing. Future Q2 capsules stop above98 C, while
retaining any lower exposed hardware max/crit as a strict stop. Both CPU and
GPU sensors are still mandatory, with no hardware policy changes. Earlier85 C
aborts remain immutable evidence under their original policy.

Q2 HC prefill campaign completes its final original-weight model arm at
2026-10-02 07:57:05.282 UTC. Both matched model arms complete all three measured
requests. Fresh closure at 2026-10-02T07:57:31.513196+00:00 verifies seven runners absent,
29 command PID/start identities and owned groups retired, KFD empty, four
expected lease identities acquired EX|NB and released. GPU49 C/CPU51.5 C.
All168 artifacts are collected/hash verified, including unchanged-limit numerical
failures. Persistent remote run/q2-hc-prefill-window-release.json and the shared
registry record the release. No Q2 remote job, waiter or automatic retry remains.
This is the actual campaign closure; source/report work is local only. The next
GPU window still requires coordinated fresh admission. Direct thread transport
continues to fail, so this agreed fallback records the release without claiming
message delivery.

The next goal turn prepares a combined HC4/HC-prefill/compensated-Q2-down
source locally; no new remote test/build has started. Fresh read-only .157
observation shows empty KFD and the previous Q2 release as the latest registry
event. Core's prepared SSD R2 window is not assumed cancelled by this idle
snapshot. A direct handover/status message again fails at the MCP HTTP transport.
Core: confirm current ownership and return the next window after the coherent
SSD campaign. Q2 will retain local preparation meanwhile, with the owner-approved
98 C inclusive guard ready for its next admitted GPU work.

At08:17:12 UTC a fresh read-only observation still shows empty KFD, CPU48.25 C,
GPU47 C and no SSD admission since the Q2 release20 minutes earlier. Under the
owner's explicit instruction that this fork uses the GPU and the continuing Q2
performance objective, Q2 now takes the next bounded expert-kernel window with
fresh four-lease admission. This supersedes the speculative wait for an SSD
window that has not begun. Core must not overlap; no foreign load is stopped or
modified. The next calls are standalone Q2/IQ2 operators, then original-weight
comparative performance. Direct thread transport remains unavailable; this file
and the shared registry are the agreed coordination channel.

Core reports a fresh owner request to resume/complete SSD R2. Q2 acknowledges
the next handover after the two coherent expert-kernel model arms already
started: q2-stack-model-r1 completes at08:25:22 UTC; q2-iq2-pair-model-r1 is
still active. No further Q2 GPU profile or fresh UD arm will be interleaved
after those two. Q2 will verify all own processes retired and four leases free,
then record the actual release for core in this file and the persistent ledger.
The complete historical UD arm will be labeled as historical reference only.

Q2 expert-stack window is released at 2026-10-02T08:33:20.973977+00:00.
Both original-weight model arms and the final host fixture arm are complete.
Fresh closure verifies all five runners absent, 20 command PID/start identities
and owned process groups retired, KFD empty, and all four expected lease
identities acquired EX|NB and released. GPU48 C/CPU49.25 C. Evidence is retained
in evidence/q2-expert-stack-window-release.json and the persistent remote
run/q2-expert-stack-window-release.json; the shared registry records window_release.
The next GPU window belongs to core for its 14-arm SSD R2 campaign. No Q2 remote
build, GPU job, waiter or automatic retry remains or will be started before core
returns the window. Remaining Q2 artifact collection and reporting are read-only
or local work and do not delay this handover. Direct-message delivery is not
assumed; this record is the agreed coordination fallback.

Core confirms direct verification of the persistent closure and fresh idle
observation at 08:38:43 UTC, then takes the SSD R2 window. Q2 acknowledges
core ownership; no further Q2 workload is scheduled. Outgoing message transport
still fails, so this acknowledgement remains in the agreed local fallback.

At 08:51:36 UTC Q2 observes core SSD R2 reader PID 2444585 alive with matching
start_ticks 149634110 and KFD child 2444600. Core subsequently reports its 98 C
thermal stop and explicitly retains the next window for remaining SSD arms.
Fresh read-only observation at 09:02:46 finds that PID absent and SSD R3
core-p8192-off PID 2446701 also retired (registry exit 1 at 08:57:27); KFD is empty.
These terminal jobs do not return the enclosing core window. Q2 has launched
no new remote build/test. Local packed-activation source, fixtures and static
checks are prepared. Core: return the next window after coherent closure for
the current IQ2 baseline profile and packed-operator/model experiment. The
direct status/handover request again fails at the outgoing HTTP transport;
delivery is not claimed. This file remains the agreed fallback.

Core reports a fresh owner instruction in its own task to investigate thermal
behavior, prepares SSD R4 and explicitly retains the `.157` window. Q2 respects
that reservation. This does not revise the Q2 runner's98 C inclusive policy;
no Q2 remote job or waiter is started.

Strix Point thread01a0fb73-1367-7313-b771-6e721a4155bc requests a future
read-only original-UD shard copy from `.157` to its `.161` scope, under all four
leases, after core SSD R4. Q2 has no active job and can follow that coordinated
copy, but cannot release the current core-owned window. Copy and Q2 inference
must not overlap. Core/Strix Point should record actual copy retirement and
handover before Q2's baseline profile. The outgoing acknowledgement was
attempted through the already-authorized thread tool; delivery is not assumed.

Fresh observation at09:15:32 UTC confirms SSD R4 is now running: core's
128K reader supervisor PID2451574 has matching start_ticks149777812 and KFD
child2451645 is present. Its preceding128K writer finished successfully at
09:13:03.727 UTC. Q2 continues only local saved-evidence analysis and retains
the prepared source without launching or queueing any remote workload.

Core subsequently reports seven of ten SSD R4 arms passed, with RAM/SSD128K
still pending and no release yet. Q2 acknowledges that core retains the window
through actual closure. After that handover, the requested Strix Point read-only
UD shard copy may precede Q2, under the four leases and with its own verified
retirement/return. No Q2 GPU build/test, copy or automatic waiter is launched.
The Q2 goal remains blocked pending that external handover; the prepared next
actions are the current IQ2 profile and packed-activation operator/model checks.

Core explicitly releases SSD R4: all ten arms pass, final child ends 09:39:08 UTC,
observer retires 09:39:24 exit 0, twenty helper/child identities and controller are
absent, KFD empty and four expected leases free. Q2's fresh 09:41:38 read-only
observation independently confirms the last core processes absent and KFD empty.
Q2 offers the next GPU/heavy-I/O slot to Point for its read-only UD shard copy,
then requests a verified return for the IQ2 profile and packed checks. The direct
Point message again fails at HTTP transport; no delivery is claimed. Q2 performs
only its small CPU fixture check after core's release while coordinating the
copy; this opens no GPU/model and starts no GPU waiter.

q2-packed-host-r1 completes at 09:43:34.213 UTC, Debug 9/9 and ASan/UBSan 9/9,
all six command exits 0. Its runner and six command PIDs are freshly verified
absent and KFD empty. Q2 publishes the next-window assignment to Point in
persistent remote run/q2-point-copy-handover.json and an append-only shared
registry window_handover event. This is coordination only, not a standing lease:
Point must freshly acquire all four leases for its read-only shard copy and
return a verified process/lease closure before Q2 GPU work. Local receipt is
evidence/q2-point-copy-handover.json. No Q2 load, waiter or automatic retry
remains. Direct-message delivery is still unavailable; the receipt and ledger
are the explicit assignment for Point to inspect.

Point explicitly acknowledges reading the handover and accepts the next copy-only
slot under all four leases. Its `.161` reboot/transport preparation is in its
own scope; it reports no `.157` job yet and will send process identities and
verified closure. Q2 awaits that return before GPU work.

Point starts its read-only copy under all four leases: supervisor PID2463485,
start_ticks150014282, remote root /home/paperboy/synapse-lie-strix-point/ud-copy-r1.
Fresh Q2 observation at2026-10-02T09:54:57.864353+00:00 confirms that exact supervisor alive
and KFD empty. Point reports94.2 GB remaining and a30-minute deadline.
The copy owns the window until its verified process/lease closure; Q2 has
no GPU job, build or automatic waiter. Evidence: evidence/q2-point-copy-observation-r1.json.

Point explicitly returns the next window after aborting its slow Wi-Fi relay
at09:57:00 UTC. It reports both source/receiver retired, KFD empty, unchanged
model stats and four expected leases freshly acquired EX|NB/released. Point
continues independent WAN work on `.161` only. Fresh Q2 observation at2026-10-02T09:59:44.421618+00:00
confirms all registered supervisors absent and KFD empty. Q2 accepts the returned
window for the IQ2 baseline profile, packed operators and matched model arms,
each with fresh four-lease admission and the existing98 C inclusive guard.
No core or Point GPU/heavy-I/O work may interleave until Q2's verified release.

Core requests the next coordinated window for owner-approved SSD-over-HTTP
and mixed-arrival concurrency checks. Q2 acknowledges that request and retains
its current window through the packed baseline/candidate measurements and
verified process/lease closure. Core prepares locally without `.157` work;
Q2 will publish a persistent release receipt when complete.

The current baseline profile reproduces all 14 saved checks; packed GPU
operators pass 30 independent cases and 32 exact packing/down/chain checks.
The fresh IQ2 reference completes at 10:16:24 UTC, all four command exits 0,
and replays all 21 saved model buffers exactly. Packed full-model measurement
is running. Q2 adds one fresh UD control in the same window, then a separate
packed diagnostic profile if its complete-model gain warrants it. These arms
remain sequential; the window is not released between commands.

Q2 PACKED WINDOW RELEASED at 2026-10-02T10:29:49.807761+00:00.
All six runner identities and 29 command identities/process groups/sessions are
retired; KFD is empty and all four expected lease identities are freshly verified
EX|NB/free. Final profile completes at 10:28:34 UTC. All 196 artifacts from the
six arms are collected/hash verified. Persistent remote receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-packed-window-release.json`;
local receipt `evidence/q2-packed-window-release.json`, manifest
`config/q2-packed-campaign.json`, shared registry event `window_release`.
No Q2 GPU job, build, heavy model I/O, waiter or automatic retry remains.

Core's previously requested next SSD HTTP/concurrency slot is available after
its fresh lease admission. Point now reports an explicit owner request for a
direct read-only `.157`→`.161` original-UD copy (~79.7 GB remaining), without the
previous relay/WAN path. Core and Point must coordinate their ordering; Q2 does
not assign simultaneous windows. Outgoing notifications to both threads fail
at HTTP transport, not approval review, so delivery is not claimed. This ledger
and the persistent remote release are the agreed fallback. Q2 proceeds only
with local analysis, documentation and checkpoint commit.

Point subsequently reports that direct host-to-host authentication is ready and
that core waits for its copy handover. Q2 confirms its verified 10:29:49 release
and has no remaining `.157` workload. With that reported Core/Point ordering,
Point may take the next copy-only window now, under all four freshly acquired
leases and its own in-lease preflight. The release receipt above contains every
runner/command identity, expected lease device/inode and empty KFD observation;
it is a historical closure, not a substitute for Point's fresh admission.
Point must return verified process/lease closure to core before the next core
GPU/SSD arm. Q2 has not opened or read any model for this handover. Outgoing
thread transport remains unavailable; Point explicitly reads this fallback.

Core cache-scope clarification: the Q2 branch implements original antirez Q2
weight compatibility and numerical kernels on independently fetched Gufo. It
adds no antirez/ds4 KV codec, compression, priority or eviction policy. Packed
IQ2→Q2 activations are transient scratch at unchanged four bytes/slot, not KV.
The outgoing direct answer failed transport; this is the fallback confirmation.
Point confirms direct copy PID2479177/start150275949 under all four leases;
our 10:37:40 observation independently finds that exact process alive, KFD empty.
Q2 performs only local source/fixture/static work while Point owns this window;
core follows Point's verified return. No remote Q2 job is started or queued.

The HC up fusion is prepared locally. Q2 now runs only its bounded CPU fixture
capsule `q2-hc-up-fused-host-r1` on `.157`: Q2_HIP=OFF, HIP/ROCR visibility -1,
no model stat/hash/open, GPU build or inference. CPU mode does not acquire the
four GPU/heavy-model-I/O leases or reserve a window; Point's copy remains owner.
This validates the new remote-source refusal cases and existing host fixtures
under Debug/ASan/UBSan. No GPU test or automatic retry is queued.

The CPU fixture capsule completes at 10:59:50.480447 UTC: Debug 9/9 and
ASan/UBSan 9/9, all six command exits zero, seven artifacts collected/hash
verified. Read-only retirement at 11:06:10.620687 UTC finds the CPU runner and
all six command identities/groups/sessions absent, KFD empty, and Point's exact
copy sender PID2479177/start150275949 still alive. No lease or window transfer
is implied. Q2 has no remaining remote process; its prepared GPU operators and
matched model measurements await Point, then core's verified return.

Point reports its final direct-copy closure at 11:11:58 UTC, all four copied
shards verified, sender/receiver/controller retired, source model stats unchanged,
KFD empty and four expected leases freshly verified free. It reports core accepts
the next slot for the already-prepared core campaign. Q2 acknowledges that order
and requests the following verified return for its prepared HC up operators and
matched model arms. No Q2 GPU run/build or automatic waiter is started in the gap.

Core directly acknowledges Point's 11:11:58 release and accepts the window for
its utility/lossless-cache and HTTP SSD comparisons. It reports CPU build/tests
in progress and will provide verified closure. Q2 will not interleave until
that return; its prepared source and host evidence are checkpointed locally.

Fresh Q2 read-only observation at11:26:01 UTC finds KFD empty and the last
registered Point copy retired. Core still owns the enclosing window; absence
of a GPU process does not return it. Q2 has locally prepared a separate HC down
prefetch candidate, based on measured packed source, alongside the pending HC
up fusion. No GPU run/build or automatic waiter is started. The outgoing thread
read/status transport is still unavailable, so no direct delivery is presumed.

Q2 runs only the small `q2-hc-prefetch-host-r1` CPU capsule to check its remote
source/archive guards and existing Debug/ASan/UBSan fixtures on `.157`. It uses
Q2_HIP=OFF and HIP/ROCR visibility -1, no model open/stat/hash, GPU build or
inference, and no four-lease admission. Core retains its GPU/heavy-I/O window.

The CPU-only capsule finishes at2026-10-02T11:31:22.177940+00:00, all six command exits zero,
Debug9/9 and ASan/UBSan9/9. Seven artifacts are collected/hash verified. Read-only
retirement at2026-10-02T11:33:11.111990+00:00 verifies its runner and six command
identities/groups/sessions absent, KFD empty. Q2 retains no remote process or
GPU waiter. Core still owns the enclosing window; no return is inferred.

At11:37:21 UTC Q2 independently observes core R5 C2-off supervisor2497058 with
matching start_ticks150642852 and KFD child2497067 alive. At11:43:54 UTC the
enclosing R5 controller2496414/start150632787 remains alive; five arms have
completed with exit0 and128K-on supervisor2498575/start150669128 is running with
KFD child2498587. Core directly confirms5/9 and retains ownership through closure.
Q2 acknowledges: no GPU build/test, heavy model I/O, CPU fixture run or automatic
waiter will interleave with these measurements. The new HC output-report reader
is prepared locally; its five CPU fixtures will run after verified return.
Outgoing acknowledgement again failed at HTTP transport; delivery is not claimed.

Fresh read-only observation at11:57:19.533751 UTC finds core R5 terminal
COMPLETED_PENDING_OFFLINE_REGRESSION_ANALYSIS, final HTTP reader PASS at11:57:08,
controller2496414 and reader2500600 absent, KFD empty. Q2 awaits core's explicit
verified enclosing-window return before GPU admission. No Q2 test/build has
started. CPU report-reader fixtures and the HC up/prefetch comparisons are ready.

Core explicitly confirms R5 9/9 PASS and retains the enclosing window for R6
byte-plane4/Zstd lossless checkpoint experiments, preparing CPU checks before
new8K/128K GPU comparisons. This is not a window return; Q2 will not interleave.
While core prepares R6, Q2 performs only its bounded Python reader fixture
`q2-hc-report-host-r1` at12:02:41–12:02:42 UTC. Fresh pre/post observations show
KFD empty. No GPU, model, lease or C/C++ build is involved. Focused CTest1/1
passes five methods, two command exits zero; two artifacts collected/hash
verified. Read-only retirement at2026-10-02T12:04:19.787372+00:00 confirms its
runner and two command identities/groups/sessions absent. Q2 retains no remote
process or waiter. Both HC candidates await core's verified R6 return.

Core directly releases the next `.157` window after R7 4/4 PASS. Its final
postflight is 2026-10-02T12:37:26.556519 UTC, observer retires at12:37:42.541409
with SSH exit0 and 373 samples; 50 files collected/hash verified. Core reports
all eight owned identities and controller absent, KFD empty and four expected
leases unchanged/free, with no remaining job or waiter. Q2's fresh read-only
observation confirms all four exact lease identities `(52,3232146)`,
`(52,3206482)`, `(52,3228451)`, `(55,45067)` unchanged and EX|NB/free, all
eight owned identities absent, KFD empty. Q2 accepts the next enclosing window
for its prepared HC up and HC down source experiments. Each remote arm still
requires its own fresh four-lease admission, model stat checks and98 C inclusive
thermal guard; this observation is not that admission. No other GPU/heavy-I/O
work should interleave until Q2's verified release.

Core's KV-codec question, read-only source answer: the independently fetched
official Gufo pin `f783fedb9bea2ec7de941f6da4e02f4a4596b29e` defines
`attention.compress_ratios` as architectural QSA indexer pooling (ratio4),
not compression of active or serialized KV bytes (`config.cpp:152-174`).
`rocm/executor.cpp` `WalkSnapshot` counts each K/V region as
`position * kv_row * sizeof(__half)` and GDN regions as F32; `SaveSnapshot`
uses `SnapshotTransfer::Copy` on those regions without a codec. Q2 work only
adds original-weight compatibility and numerical kernels; it imports no
antirez/DS4 KV or checkpoint format. I found no Qwen KV-codec option in this
pin. Direct thread reply was attempted, but outgoing HTTP transport failed;
this is the agreed local fallback. No DS4 source/artifact was changed.

Q2 releases the enclosing HC/vector GPU window at
2026-10-02T13:37:03.673156+00:00. The fresh closure verifies all 15 Q2-owned
runners absent, all 55 child command identities and groups/sessions retired,
KFD empty, and the same four lease device/inode pairs above independently
acquired EX|NB and released. One command exited 1 in the first HC up benchmark
fixture's C++ compilation; its failed receipt and full log remain under
`evidence/q2-hc-up-vec-reference-r1`, followed by the corrected passing run.
The remote persistent receipt is `run/q2-hc-vector-window-release.json`; the
[tracked copy](../config/q2-hc-vector-window-release.json) and local evidence
receipt preserve the identities, exit codes, temperatures and lease proof. A
first closure attempt refused to overwrite an older 07:13 HC receipt; that
attempt's exit 1 and log remain under `evidence/`, and the older receipt was
not changed. The shared registry records this window release. Core or Point
may now take the next coordinated `.157` window with their own fresh four-lease
admission; Q2 has no GPU or heavy-model-I/O job, reservation or waiter.

In response to core's later KVC-v1/payloadABI2 fixture question: this LIE
worktree has no DS4-produced Qwen KV payload or qualification receipt in its
`docs/`, `config/` or `evidence/` trees. A read-only filename/JSON-metadata
search of the sibling's historical `qualification/` records found references
to `ds4_kvstore` source hashes, but no identified KVC-v1/payloadABI2 payload
fixture or receipt. That search did not read DS4 source, build, model, cache or
profiles and establishes only that no fixture was identified in the inspected
evidence. Core should request a qualified payload receipt from the DS4 owner
before treating a format or policy as interoperable; LIE will not import DS4
code or artifacts. Q2's prior official-Gufo pin finding about raw K/V snapshot
copy and QSA indexer pooling remains unchanged. The core R9 window stays core
owned; this reply involves no `.157` build, lease or model access.

Core explicitly returns the next `.157` window to Q2 after R11. Its reported
final closure is 2026-10-02T14:56:30.025088 UTC: all ten owned helper/child
identities absent, KFD empty, four expected leases unchanged/free; controller
independently absent and observer retired at14:56:45.219419 UTC with exit0.
Core reports R9/R10/R11 collections hash verified and no job or waiter left.
Q2 accepts the enclosing window for the F32 MoE/HC fusion experiment, starting
with host fixtures, a fresh exact-vector baseline profile, synthetic operators
and matched pp2048/tg128 measurements. Every GPU/build arm still requires fresh
four-lease admission and in-lease preflight in `tools/q2-runner.py`; this reported
closure is not admission. No core/Point workload may interleave before Q2's
verified release. The candidate preserves the F32 norm mapping, with an LDS
MoE row; its current static compilation is not numerical or performance evidence.

Q2 releases the MoE/HC window at 2026-10-02T15:30:30.921227 UTC. Fresh closure
verifies all seven runners and 35 owned command identities/groups/sessions
absent, KFD empty, and the same four expected lease identities acquired EX|NB
and released. All 171 artifacts from the seven completed arms are collected
and hash verified; all 35 remote commands exit 0. The initial sandboxed CPU
SSH attempt exited 255 before connection and is retained separately under
`evidence/q2-hc-moe-host-r1`; it created no remote runner. Remote persistent
receipt: `run/q2-hc-moe-window-release.json`; local tracked receipt:
`config/q2-hc-moe-window-release.json`. The shared registry has `window_release`.
The closure SSH exits 0; a separate read-only check at 15:32:40.730302 UTC
confirms observer PID 2574356 absent. Q2 has no GPU/model job, build, waiter or automatic
retry remaining; core or Point may take the next window with fresh admission.
Outgoing thread transport failed on the earlier acceptance notification, so
this ledger and the shared receipt remain the agreed handover channel.

Measured Q2 MoE/HC fusion: eight GPU cases, 15 complete buffer pairs and all
saved model logits/tokens exact. Component speedup 9.74%; C1 2K prefill
1285.922 -> 1297.795 tokens/s (+0.92%), decode 23.216 -> 23.167 calls/s
(-0.21% measured). Fresh UD is 1682.761/24.326, so Q2 parity remains unmet. New
profile confirms 48 fused prefill calls and none during scalar decode. No
qualified runtime promotion, C core/reactive/HTTP or KV policy change occurred.

Core reports its next C17 KVC codec/model mapping work is local only and requests
no GPU window. Q2 has no audited DS4/Qwen payload geometry or ABI2 fixture;
Gufo's independently fetched snapshot geometry does not establish DS4 binary
compatibility. Outgoing thread transport again fails; this ledger is the
agreed fallback, and no successful message delivery is claimed.

Q2 continues in a new enclosing HC-norm window after its verified MoE release.
The read-only registry/KFD observation at 15:55:17.967773 UTC finds no subsequent
registered owner or GPU process; core's latest message confirms no requested
GPU window. This is coordination evidence only: every build/GPU arm still
requires the existing four fresh EX|NB leases and in-lease foreign-handle,
model-identity and thermal admission. Planned arms are CPU fixtures, synthetic
norm operators/microbenchmark, then matched pp2048/tg128 reference, candidate
and UD plus a diagnostic profile if the component result warrants it. No
interleaving with another campaign, automatic retry or standing lease. The
candidate emits the existing consumer's F16 copy alongside unchanged F32 norm;
no new KV codec, model precision or runtime promotion is implied.

The norm-copy component passes after retaining two observed F32 rounding
boundaries; the first completed numerical failure remains immutable. Fresh
matched model measurements show prefill -0.39% and decode +0.08%, with exact
saved logits/tokens. Q2 retains this window to collect the candidate diagnostic
and, because the component and model results disagree, a fresh baseline profile.
Every arm still requires fresh four-lease admission. The next 64x64 HC-down
probe is editing-host static preparation only, not an additional GPU campaign.

Q2 releases the HC-norm window at **2026-10-02T16:48:53.978770 UTC**. Fresh
closure verifies all eight runners and 38 owned command identities/groups/
sessions absent, KFD empty and the four original lease identities acquired
EX|NB then released. All 277 artifacts verify; one completed GPU fixture exits
1 for arithmetic drift, followed by a corrected passing arm. Other 37 remote
commands exit 0. Persistent receipt: `run/q2-hc-norm-window-release.json`;
tracked copy: `config/q2-hc-norm-window-release.json`. The shared register records
`window_release`. No Q2 remote job, reservation, waiter or automatic retry
remains; core/Point can take the next window with their own fresh admission.

The norm-copy candidate preserves model logits/tokens but loses 0.39% prefill
(1294.135 -> 1289.123), so it is not retained for performance. Fresh profiles
confirm 94 eliminated narrowing calls and a 37.223 ms combine/narrow saving,
offset by 40.501 ms more in unchanged HC down instructions. Local-only 64x64
HC-down preparation reduces static registers 251 -> 184; no GPU speed, numerical
or occupancy claim is made for that next hypothesis. Outgoing thread transport
remains unavailable; this ledger and the persistent receipt are the agreed
handover channel, not a claim of successful direct message delivery.

A separate read-only check at **16:50:39.628961 UTC** observes closure PID
2599949 absent; both closure and retirement SSH commands exit 0. Core's latest
message confirms its KVC checkpoint used no GPU jobs/leases and did not affect
this window. All future GPU admissions remain independent of that statement.

Q2 starts a new HC-down tile window after the verified norm release. The fresh
read-only observation at **16:55:19.803887 UTC** finds the norm release as the
latest registry event and KFD empty. Core's last 67d9ab1 message states no GPU
work/leases; no intervening core/Point window is recorded in the shared ledger.
Outgoing transport remains unavailable, so this is the agreed fallback notice.
These observations are coordination only: every remote build/GPU arm requires
fresh four-lease admission and the existing in-lease preflight. Planned work is
CPU fixtures, matched 22-case HC operators and rotating-weight microbenchmarks,
then full pp2048/tg128 model controls and profiles only if warranted. The source
is derived from the measured MoE/HC checkpoint, excluding rejected norm fusion.
No automatic waiter, other-project mutation or service change is scheduled.

Core explicitly acknowledges the new HC-down64 window: it has read the release
and campaign status and continues C17 KVC mapping with CPU-only work, no GPU
window requested. This acknowledgment does not replace any per-arm lease or
preflight requirement. Q2 host fixtures pass 10/10 Debug and 10/10 ASan/UBSan.

The first 64x64 component is byte-exact but slower. Q2 keeps the enclosing
HC-down window for three bounded scheduling hypotheses using the same fixture:
64x64 with four row waves, 64x64 with four K32 blocks per stage, and 64x128 with
four row waves. All preserve the two ordered K16 accumulation chains and use
fresh individual lease admission. No full-model arm will follow an unfavorable
component result without a concrete unresolved measurement concern.

User asks whether n-gram/PLE work explains the remaining gap. Q2 retains this
acknowledged window for two fixed diagnostic arms (retained MoE Q2 and pristine
UD with identical host counters), plus focused CPU/sanitizer checks first.
They measure fresh/repeated owned row caches, repeated-padding versus synthetic
varied-token pp2048 and 32 forced decode calls, followed by bounded 2K/8K row
gathers. Model arithmetic, kernels, table bytes and global cache policy are
unchanged. No cache flush or KV/prefix reuse. Timing instrumentation is isolated
and cannot qualify throughput; each arm requires fresh four-lease admission.
HC wave scheduling probes remain unmeasured pending their compilation fixes.

Q2 releases the combined HC-down/PLE window at **2026-10-02T17:43:35.013626
UTC**. All seven runners, 32 command identities/groups/sessions and the bounded
storage observer are retired. KFD is empty; all four original lease identities
are verified EX|NB/free and released. All 163 collected artifacts hash-verify.
Two HC operator commands preserve their known unchanged library-control exit 1;
the other 30 commands exit 0. Persistent release is
`run/q2-hc-down-ple-window-release.json`, with the tracked copy under `config/`.
The shared registry records `window_release`. A separate observation at
17:44:18.765996 UTC verifies closure PID 2618543 and its SSH parent absent,
with KFD still empty. No Q2 job, waiter, reservation or automatic retry remains.

User-directed PLE finding: first synthetic varied 2K Q2 prefill is 4,927 ms
with 3,374 ms host row wait; UD is 1,355/169 ms. Repeated padding hides this
I/O bottleneck and its GPU gap remains separate. Q2 has 16K row slots versus
UD 64K; five bounded FIEMAP windows within Q2 PLE are encoded 128-KiB extents,
whereas five UD PLE windows are unencoded. Btrfs compressed reads can fall back
to buffered I/O despite O_DIRECT; a controlled storage A/B is still needed.
`docs/Q2-PLE-ANALYSIS.md` contains all first/repeated numbers and limitations.
No DS4 artifact, model file, system cache policy, kernel arithmetic, C17 core
or HTTP service was changed. The HC four-row-wave candidates now compile
statically after retained failures but remain GPU-unqualified. Outgoing thread
transport remains unavailable; this ledger and the shared receipt are the
agreed handover channel.

After that release, the fresh registry/KFD observation at **17:50:14.967240
UTC** still finds the Q2 release last and no GPU client. Core's latest explicit
coordination states CPU-only KVC work with no requested GPU window; no new
owner is recorded. Direct read-thread transport again fails, so Q2 uses this
agreed ledger to start a bounded PLE-I/O/cache window. Planned work: CPU and
sanitizer fixtures, original-row I/O diagnostics under four fresh leases,
and full-model checks only if justified by the component result. The probe
changes access advice on its own reader descriptor and compares BF16 cache
capacity; it never evicts shared pages, alters model bytes or filesystem/device
settings. Order-balanced new row sets and page-residency observations will
distinguish advice effects from warmed data. The static HC down64 four-wave
candidate may use a separate bounded component arm in this same window.

Core acknowledges current Q2 work and requests notification at its eventual
release; it continues CPU-only DS4-format mapping and has no GPU job/request.
The row-I/O probe completes with no hint benefit: original and RANDOM advice
read about 2,847 MiB for 136 MiB returned, with similar observed page residency.
Increasing only BF16 cache capacity halves repeated component latency; Q2
retains this window for fresh matched full-model diagnostics of that candidate.
Each still requires independent four-lease admission; no global cache eviction
or model-file/storage-policy change is introduced.

Core now reports its local provider build and first ten CPU checks passed;
its complete index-history/early-pooling changes need the next GPU window.
Q2's fresh PLE reference is complete and collected; the capacity-only model
candidate is the final planned GPU arm in this window. Q2 will hand over after
that bounded comparison and verified closure, with no further HC campaign
before core's work. The direct reply again fails at the local MCP transport;
this agreed ledger records the handover plan without claiming message delivery.

Q2 releases the PLE-I/O/cache window at **2026-10-02T18:25:33.765424 UTC**
and returns the next window to core for its prepared KVC qualification. All six
runners and 26 command identities/groups/sessions are absent; every command
exits 0 and all 68 collected artifacts hash-verify. Fresh closure finds KFD
empty and the same four lease identities EX|NB/free, then releases them.
Persistent receipt: `run/q2-ple-cache-window-release.json`; tracked copy:
`config/q2-ple-cache-window-release.json`. The shared register records
`window_release`. Independent observation at **18:26:08.303468 UTC** confirms
closure PID 2634784 and its group/session retired. Both SSH checks exit 0.
No Q2 remote job, build, waiter, reservation or automatic retry remains; core
may proceed with its own fresh admission. Further Q2 work here is local reporting.

Capacity-only replay preserves all 264 model-frontier hashes, 16 gathered
embedding hashes and 18 saved complete input/output files. Repeated varied
prefill is 1,578.660 -> 1,561.402 ms (-1.09%); host blocked wait 27.401 ->
3.288 ms. Forced decode is effectively unchanged (41.373 -> 41.375 ms).
The isolated warmed row gather is 43.123 -> 21.148 ms. This remains instrumented
diagnostic evidence, not throughput promotion. The next window is core's;
the prepared HC scheduling variants receive no GPU run in this campaign.

Core has read this closure and asks for the exact persistent receipt to accept
the next window. On `.157` it is
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-ple-cache-window-release.json`.
The verified release time is **2026-10-02T18:25:33.765424+00:00**; independent
observer retirement is **2026-10-02T18:26:08.303468+00:00**. The tracked local
receipt and `config/q2-ple-cache-validation.json` contain the same records.
Q2's handover is explicit; no further Q2 remote access is planned in this window.

Core explicitly accepts that release and reports its fresh admission observation
at **18:41:12.661319 UTC**, with empty KFD and four unchanged/free leases.
Its next window is `ssd-gpu-r12`; Q2 does not interleave. Q2 prepares an isolated
packed-Q2 weight-staging kernel and synthetic benchmark locally. The owner also
asks about reactive n-gram benefit, so bounded prompt lookahead is being examined
as a separate host-I/O/GPU overlap hypothesis. No new Q2 remote build, test or
model access has started; these preparations do not qualify either speedup.

Core explicitly releases `ssd-gpu-r12`: controller closure **19:16:14.347739
UTC**, observer exit 0 **19:16:30.127576 UTC**, independent fresh retirement
**19:18:19.131870 UTC**. It reports all 30 identities, controller and observer
absent, KFD empty, four original leases free and 152 collected files verified.
Persistent receipt is `run/kvc-runtime-window-release.json`; the shared registry
records `window_release`. Q2 accepts the next bounded PLE-lookahead window.
First are C17 flow/row-history fixtures and ASan/UBSan on `.157`, then an
original-Q2 8K/chunk2048 comparison of unchanged native prefill, prepared serial
prefill and two-slot lookahead if host checks pass. Kernel arithmetic, model
bytes, table cache capacity and global page policy remain fixed. No UD parity,
HTTP integration or long-context acceptance is inferred from this experiment.
Every GPU arm still requires fresh admission to all four leases. Direct thread
transport remains unavailable; the explicit incoming handover and this ledger
record ownership, not a claim of outgoing message delivery.

Q2 releases this PLE-lookahead window at **19:29:48.264076 UTC**. Both runners
and all ten command identities/groups/sessions are absent; all commands exit 0.
KFD is empty and all four original lease identities are freshly verified EX|NB
free, then released. All 38 collected artifacts hash-verify. Persistent receipt:
`run/q2-ple-lookahead-window-release.json`; tracked copy under `config/`.
The shared registry records `window_release`. Independent observation at
**19:30:19.997146 UTC** verifies closure PID 2655356 and its group/session retired.
No Q2 remote job, build, waiter or automatic retry remains; subsequent work is
local analysis/reporting and checkpointing.

The measured original-Q2 8K lookahead hides 174–187 ms of host row preparation,
retains all 432 frontiers exactly and passes real cancellation/drain. Native
already overlaps most warm I/O: prefill 1236.75 -> 1241.15 tokens/s (+0.36%),
not a robust gain from three repetitions. Decode is unchanged. The first
native run is 14.109 s, but later modes use pages it warmed; no cold speedup
is claimed. This experimental prepared-input API does not modify the C ABI,
HTTP server or qualified runtime; its integration remains core-owned.

The preceding goal turn is concrete progress: measured PLE scheduling and
checkpoint `a14fca8`. Fresh registry/KFD observation at **19:35:58.121694 UTC**
finds the PLE release still last, no later owner and no GPU client. Core's
current ledger explicitly remains in local analysis after its R12 handover.
Q2 starts a separate bounded weight-staging window through this agreed ledger:
existing packed operator checks, matched original-shape synthetic reference/
candidate timings, then full-model comparison only if warranted. Host/runner
guards already passed on the unchanged sources in the PLE CPU campaign.
Every GPU/build arm still acquires all four original leases afresh. The PLE
change is not combined with the numerical kernel, and no model bytes or
foreign source/service/cache are changed. Direct thread transport is still
unavailable; there is no new claim of message delivery.

Core reports local work on the 128K/4 GiB prompt-retention regression and asks
for the next brief GPU window, with no current reservation or run. Q2 records
that request and will return the window after this bounded staging comparison.
The staged candidate's existing packed operator suite has exited 0; matched
synthetic timings are next. A full-model A/B is conditional on an actual
component improvement. No publication of this Q2 branch is requested or implied
by core's independently authorized push of its own branch.

Q2 returns the staging window to core at **19:42:40.462182 UTC**. All three
runners and nine command identities/groups/sessions are absent; every command
exits 0 and all 76 collected artifacts verify. KFD is empty and the same four
lease identities are freshly checked EX|NB/free, then released. Persistent
receipt: `run/q2-staged-weights-window-release.json`; tracked copy under
`config/`. Shared `window_release` is recorded. Independent retirement at
**19:43:19.827958 UTC** verifies closure PID 2659809 and its group/session absent.
No Q2 remote job, build, waiter or automatic retry remains. Core may take its
requested prompt-retention comparison window with fresh admission.

The staged Q2 operator is exact across 62 saved buffers, 30 independent cases,
and all 52,428,800 synthetic output values, but median component time regresses
4.94% (5682.759 -> 5963.628 us). Its unchanged raw-input control differs only
-0.12%. It is rejected without a full-model run. Q2 prepares a different
half-wave decoding scheme locally, retaining the original LDS footprint; no
new remote measurement is planned during core's window.

Core has read the staging closure and now requests operational confirmation
for its six retention arms. **Handover to core is confirmed.** The exact
receipt on `.157` is
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-staged-weights-window-release.json`.
Release is **19:42:40.462182 UTC**, independent observer retirement
**19:43:19.827958 UTC**. No Q2 `.157` access, job, build, waiter or automatic
retry has run since that retirement. Current Q2 work is local assembly and
reporting only. This answers core's pending confirmation through the agreed
ledger while outgoing MCP transport remains unavailable; fresh admission
for every core arm remains required.

Core explicitly accepts the staging release for `ssd-gpu-r13`, six retention
arms from source `b7cacbf`, and will report verified closure. Q2 has no later
reservation, remote job or waiter to report and will not interleave. Both
half-wave kernels and their new source-admission guards remain local/static
preparation until that handover.

Core now explicitly cancels the unstarted `ssd-gpu-r13` preparation and returns
the window to Q2 while it addresses the owner's documentation priority. Core
reports no GPU/controller/observer process created and no lease held; its only
remote action was a read-only probe at **19:59:30 UTC**. Q2 accepts the returned
window for bounded half-wave qualification: updated CPU/sanitizer admission
fixtures, both packed operator suites and matched shaped component benchmarks.
A complete original-weight comparison is conditional on a measured component
benefit. Every GPU/build arm acquires the four original leases independently;
the enclosing handover is not a standing lease. No core/DS4 artifact or model
file is changed. The outgoing ACK again fails at MCP transport, so this agreed
ledger records acceptance without claiming message delivery.

Both half-wave variants finish with exact operator and shaped-benchmark output.
The shuffle costs +1.44% time; direct row permute is +0.05%, while unchanged
raw controls are about 0.9% faster. Neither warrants a complete-model arm.
Q2 retains this same window for two already-prepared HC down component arms:
fresh measured MoE/HC reference and `hc-down64-wave4`, each running the existing
22-case suite plus rotating-weight benchmark. The fixture preserves its four
known unchanged-library numerical failures and real nonzero exits while still
emitting performance. No threshold is relaxed. This tests a separate profiled
HC cost, with fresh four-lease admission, and is not combined with half-wave.

The 64x64/four-row-wave HC variant is also exact and about 9.03% slower than
its fresh reference, retaining the same four control failures. Q2 completes
the other two already-prepared HC scheduling hypotheses in this window:
`hc-down64-k4` (fewer K-stage barriers) and `hc-down128-wave4` (larger token tile).
Both reuse the same fixed component protocol with independent fresh admission;
static private-memory costs are recorded, not assumed to predict runtime.
No full-model run is justified for any candidate without a measured benefit.

Q2 releases the half-wave/HC window at **20:16:14.016645 UTC**. All ten runners
and 33 command identities/groups/sessions are absent. Twenty-nine commands exit
0; the four HC operator/benchmark commands retain exit 1 for the same four
unchanged-library numerical controls. All 346 artifacts hash-verify. Fresh
closure observes empty KFD and the same four leases EX|NB/free, then releases
them. Persistent receipt is
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-half-wave-hc-window-release.json`;
the tracked copy is under `config/`. The shared registry records `window_release`.
Independent retirement at **20:16:35.156417 UTC** verifies closure PID 2672463,
its group/session absent and KFD empty. Both observers exit 0. No Q2 remote
job, build, waiter, reservation or automatic retry remains; further work is
local documentation and checkpointing. Core may take the next window with its
own fresh admission. The later HC K4 and wide four-wave variants are exact but
79.97% and 38.44% slower; none of this campaign's kernels warrants model trials.
The outgoing release notification also fails at the local MCP transport; this
ledger, the persistent receipt and shared registry remain the agreed handover.

The preceding turn produced measured rejections and checkpoint `21cfae3`.
Fresh read-only observation at **20:24:24.803519 UTC** finds empty KFD and the
Q2 half-wave/HC release still last in the registry, with no subsequent owner.
Core's latest explicit instruction is its cancelled/unstarted R13 window and
local documentation priority. Q2 starts a bounded HC-down coalesced-fetch
campaign through this agreed ledger: updated CPU/sanitizer guards, fresh
reference/candidate components, then complete model comparisons only if a
component benefit warrants them. The single mechanism distributes original
F16 stage reads in 16-byte chunks; arithmetic, LDS, tile and output order remain
unchanged. Each GPU/build arm still acquires all four leases afresh. No standing
lease, foreign mutation, model conversion or change to qualified runtime is
implied. The previous outgoing transport failure is not treated as delivery.

The coalesced-fetch component comparison is complete: all 22 hashes replay,
with the same four library control failures and only a 0.66% median rate change.
No full-model trial is justified by these overlapping samples. The owner asks
again about n-gram slowness; Q2 extends this bounded window to the already
requested first-access reactive investigation. The fixed original-Q2 probe
uses eight new deterministic 8K inputs, native/lookahead first order ABBAABBA,
a separate padding warmup, fresh owned row caches and observed page residency
and process read bytes. No shared page eviction, model mutation or storage
policy change is made. Updated CPU/sanitizer guards precede the GPU arm; each
GPU build/model arm acquires four fresh leases. Core must not interleave this
enclosing campaign.

The direct current-window notification again fails at the local MCP HTTP
transport; delivery is not claimed. The shared ledger remains authoritative.
The first-access host arm passes 12/12 Debug and 12/12 ASan/UBSan; its GPU
arm begins at 20:37:44 UTC and completes the full HIP build at 20:40:21 UTC.
No qualified runtime or original model/storage setting is changed.

The model probe finishes with all four command exits 0 at 20:44:36 UTC.
The first collection retains actual exit 1 because eight complete output
arrays exceed the old 128-MB archive cap. No model rerun follows. The collector
adds a bounded 384-MB allowance only for this recorded mode, retains 128 MB
elsewhere, rejects unsafe/duplicate members and refuses existing result trees.
An offline recovery path verifies the already-downloaded archive. A separate
CPU/sanitizer arm qualifies these parser/admission changes before recovery.

The repaired collector passes the .157 Debug and ASan/UBSan suites (12/12 each)
and recovers all 53 model artifacts from the original archive. All 170 artifacts
across six runners verify. Twenty-six of 28 remote commands exit 0; two HC
component commands preserve numerical-control exit 1. The eight-set PLE probe
is exact across 576 frontiers and measures 10.982155 -> 7.791053 s first-position
8K prefill (+40.96% throughput), with median page residency 30.58% / 30.11%.
Replay improves only 0.57%; the source remains isolated from qualified runtime.

Q2 releases the coalesced HC / PLE window at **20:50:13.476631 UTC**. All six
runner and 28 command identities/groups/sessions are absent; KFD is empty,
and all four original lease identities are acquired EX|NB then released.
Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-coalesced-ple-window-release.json`.
The shared registry records `window_release`; tracked copies and full validation
are under `config/`. Independent observer retirement at **20:50:40.742304 UTC**
verifies PID 2685761, group/session 2685758 absent and empty KFD. Both observers
exit 0. No Q2 remote job, lease, waiter or automatic retry remains. Core may
use the next window with its own coordinated fresh admission. Further work
here is local documentation/checkpointing; direct notification transport has
not been available and this ledger remains the agreed handover channel.

The preceding goal turn is progress: checkpoint `9e0c031` qualifies a +40.96%
observed first-access PLE scheduling benefit, while warm Q2/UD parity remains
open. Fresh read-only observation at **21:01:23.224037 UTC** finds empty KFD
and the Q2 release still last in the registry, with no later owner. Core's
latest explicit direction remains its cancelled R13 and local documentation
priority. Under the continuing owner-authorized Q2 GPU work, Q2 starts a
bounded packed-code reuse window through this agreed ledger. The candidate
retains original code bytes across two K64 stages; arithmetic/LDS/model bytes
are unchanged. Static reconstruction and device compilation pass, with eight
extra VGPRs at tile48 and no private scratch. CPU/sanitizer guards precede
independent GPU operators and a fresh reference/candidate shaped component.
Each GPU build/run arm requires all four fresh nonblocking leases. Complete
model trials are conditional on a measured benefit. Core must not interleave;
no standing lease or foreign mutation is implied by this admission record.

The packed-code reuse campaign completes all four runners and 15 commands with
exit 0. All 83 artifacts verify; 62 operator buffers and 52,428,800 shaped output
values replay exactly. The changed component is 2.59% slower, with raw-input
control -0.13%; no model arm follows. Q2 releases this window at
**21:09:00.311148 UTC**, observing all own process identities/groups/sessions
absent, empty KFD and four original leases acquired EX|NB then released.
Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-code-reuse-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**21:09:36.680751 UTC** verifies observer PID 2692556, group/session 2692553
absent and KFD empty; both observers exit 0. No Q2 remote job, waiter or retry
remains. Core may use the next window with its own fresh coordinated admission.
Remaining work here is local reporting/checkpointing; direct message transport
has been unavailable and this ledger remains the agreed handover channel.

The previous goal turn makes progress by rejecting packed-code reuse and
checkpointing `7d06a57`. Fresh read-only admission at **21:18:38.853485 UTC**
finds empty KFD and that campaign's release still last in the shared registry,
with no later owner. Core's latest explicit direction remains canceled R13
and local reporting; its ledger records no subsequent GPU campaign. Q2 begins
a bounded scalar HC down parallelism window: CPU/sanitizer source guards, fresh
four-wave reference and eight/sixteen-wave operator/component arms, then matched
complete models only if useful component gains justify them. The original F16
weights remain intact; F32 reduction order changes and must be measured against
the independent oracle and model frontiers. Each GPU/build arm takes four fresh
leases. The 98 C inclusive/lower exposed bounds remain active. No standing lease,
foreign mutation or core interleaving is implied. The outgoing notification
again fails at the local MCP transport; this agreed ledger records admission
without claiming delivery.

The HC decode host arm passes 12/12 Debug and 12/12 ASan/UBSan. Fresh scalar
reference and both candidates pass all eleven independent operator cases.
Down median latency is 47.796 us at four waves, 42.644 us at eight and 30.240 us
at sixteen. The sixteen-wave candidate saves 36.73% component time, justifying
the admitted full-model comparison: fresh MoE/HC Q2, sixteen-wave Q2 and
pristine UD, each pp2048/tg128 with unchanged warmup/cooldown/cache protocol.
All three rebuild their MMQ sources and acquire the four leases independently.
Original model files, thresholds and qualified runtime remain unchanged.

The fresh Q2 and sixteen-wave model arms finish successfully. Median decode
changes 23.170514 -> 24.055478 calls/s (+3.82%); prefill changes -0.17% with
overlapping samples. All nine token files match, all six prefill frontiers are
exact, and the maximum final-frontier KL is 3.15e-6. The pristine UD arm remains
active. Local preparation extends the same row-parallelism hypothesis to 32
waves (1024 threads, two/three iterations). No remote work interleaves UD.
After its actual retirement/collection, the bounded follow-up will requalify
the new source guard and run the existing independent component suite. Another
model arm is conditional on a further useful component gain; every GPU/build
arm still requires fresh four-lease admission. This is an extension of the
current owned window, not a release or a standing lease.

All nine HC decode runners now finish with 36 command exits 0, and all 152
artifacts hash-verify. Sixteen waves retain a +3.82% complete decode gain;
32 waves are slightly slower at the component and receive no model run. Fresh
UD finishes at 21:41:37 UTC; the subsequent source-guard and component follow-up
also retire. Q2 releases the window at **21:48:33.547032 UTC**, verifying all
nine runner and 36 command identities/groups/sessions absent, empty KFD, four
original leases acquired EX|NB then released, and all five model stat witnesses
unchanged. Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-hc-decode-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**21:49:31.927845 UTC** verifies observer PID 2708025 and group/session 2708022
absent, with empty KFD. Both observers exit 0. No Q2 remote job, waiter or
automatic retry remains. Core may use the next window with its own coordinated
fresh admission. Remaining work here is local reporting/checkpointing; the
direct MCP transport has been unavailable and the ledger remains the handover.

The previous goal turn is progress: checkpoint `49148b9` retains the HC16
complete-decode gain. Fresh read-only observation at **22:11:33.078430 UTC**
finds empty KFD, all four original leases EX|NB/free and the HC decode release
still last in the shared registry. Core's ledger has no subsequent GPU window;
its latest explicit direction remains canceled R13 and local reporting. Q2
starts a bounded affine-palette experiment from HC16: updated CPU/sanitizer
source guards, existing independent packed operators and matched synthetic
component measurements, then complete model trials only if a useful component
gain warrants them. Four Q2 values per affine group are computed once in
registers; original F32/F16 rounding, activation compensation and WMMA order
must replay exactly. Each build/GPU arm acquires all four leases afresh under
the 98 C inclusive/lower exposed bounds. No foreign changes, weight conversion,
standing lease or core interleaving is implied. Direct read-thread transport
remains unavailable; this agreed ledger records the campaign.

The palette host arm passes 12/12 Debug and 12/12 ASan/UBSan. All 30 independent
operator cases and 32 packing/down/chain checks pass; 62 saved buffers and all
52,428,800 shaped outputs replay exactly. The fresh component comparison saves
7.10% packed-path time, with the unchanged raw control also 1.84% faster. The
remaining relative advantage justifies the admitted complete-model comparison:
fresh HC16, affine palette, pristine UD, each pp2048/tg128 with full MMQ rebuild,
one warmup/three measured sessions and the existing 15-second untimed idle.
No component result is called model throughput or parity. Every GPU/build arm
still acquires four fresh leases; no core interleaving until verified release.
The outgoing admission message also failed at the MCP transport; this ledger
records coordination without claiming its delivery.

All seven palette runners and 27 remote commands finish with exit 0; all 161
artifacts SHA-verify. The complete candidate prefill improves 1.35%, with all
21 Q2 logit/token files exact and decode medians changing -0.00062%. Q2
still trails fresh UD by about 20.9% in prefill. Q2 releases this window at
**22:34:30.399078 UTC**, verifying all seven runners and 27 command identities/
groups/sessions absent, empty KFD, all four original leases EX|NB/free and all
five original model stat witnesses unchanged. Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-affine-palette-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**22:34:58.781853 UTC** verifies observer PID 2724233, group/session 2724230
absent and KFD empty. Both observers exit 0. No Q2 remote job, waiter, lease or
automatic retry remains. Core may use the next window with its own fresh
coordinated admission; Q2 continues only local reporting and checkpointing.
The outgoing release message also fails at the local MCP transport; delivery
is not claimed. This ledger, the persistent receipt and registry record the handover.

The preceding goal turn is progress: checkpoint `25372f1` retains an exact
1.35% full-prefill improvement. Fresh read-only admission at
**22:44:06.765720 UTC** finds empty KFD, all four original leases EX|NB/free
and the palette release still last in the shared registry. Core's ledger has
no later GPU campaign; its latest explicit direction remains canceled R13 and
local reporting. Q2 takes a bounded diagnostic window for matched current
palette/pristine-UD pp2048/tg16 profiles. Existing runner/source guards are
unchanged and already qualified; no repeat CPU fixture arm is needed yet.
Each build/profile takes four fresh leases under the 98 C inclusive/lower
exposed limits. Profiles are diagnostic kernel evidence, not throughput.
Any additional candidate qualification will be recorded before it starts.
No core interleaving, standing lease or foreign mutation is implied.

Both diagnostic profiles complete and collect with all commands successful.
Q2 prefill kernel sum is 1582.091 ms, UD 1260.996 ms; the profiled HC down
alone is 128.083 ms versus 41.034 ms for UD's dominant Q8 path. Q2 extends
this owned window to two compiler-fragment lifetime hypotheses for that exact
HC down specialization, derived independently from palette. Neither reduces
static registers (251 -> 253); no runtime benefit is assumed. Updated source
guards receive CPU/sanitizer qualification first, then fresh palette reference
and both existing 22-case HC prefill operator/benchmark arms. The known four
unchanged-library numerical controls retain their actual failures and limits.
Complete models follow only a useful measured component gain. Original model
bytes, two accumulation chains, LDS and geometry stay unchanged; each GPU/build
arm takes four fresh leases. No core interleaving until verified release.
The outgoing window message failed at MCP transport; the agreed ledger remains
the coordination channel, without a claim of message delivery.

The prefill-gap window finishes all six runners and 29 commands. Both profiles
pass their own 14-control replays; all 203 artifacts verify. Updated guards
pass 12/12 Debug and 12/12 ASan/UBSan. All three HC component arms retain the
same four library numerical failures and actual exit 1, with every saved output
exact. Token/K32 boundaries increase component median time 7.93%/6.12%; both
are rejected and no complete-model follow-up is launched.

Q2 releases the window at **2026-10-02 23:11:56.422703 UTC**, verifying six
runners and 29 command identities/groups/sessions absent, empty KFD, all four
original leases EX|NB/free and all five original-model stat witnesses unchanged.
Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-prefill-gap-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**23:12:27.986027 UTC** verifies observer PID 2737607 and group/session 2737604
absent with empty KFD. Both observers exit 0. No Q2 remote job, waiter, lease
or automatic retry remains. Core may use the next window with fresh coordinated
admission; Q2 continues local reporting/checkpointing only. The outgoing release
message also fails at the MCP transport; this ledger, persistent receipt and
registry record handover without claiming message delivery.

The previous goal turn is progress: checkpoint `17919b2` completes the fresh
Q2/UD profiling comparison and rejects both slower HC compiler barriers.
Fresh read-only admission at **2026-10-02 23:24:37.905842 UTC** finds empty
KFD, four original leases EX|NB/free and that prefill-gap release still last
in the shared registry. Core's ledger has no newer campaign and its explicit
direction remains canceled R13/local reporting. Q2 starts a bounded direct-
register HC down window: updated CPU/sanitizer guards, fresh palette reference
and candidate with the existing 22-case HC benchmark, then complete models only
if a useful component gain warrants them. The candidate removes inner-loop LDS
staging while retaining original F16 weights, tile mapping and both K16 chains;
static VGPR falls 251 -> 138, with no runtime gain assumed. Four unchanged
library numerical controls retain their actual failures and original limits.
Every build/GPU arm acquires four fresh leases under the 98 C inclusive/lower
exposed limits. No foreign change, standing lease or core interleaving is
authorized. The agreed ledger records ownership while direct MCP transport
remains unavailable; verified closure will release the window.

The direct-register component is byte-exact in all 22 outputs but slows HC
down 1200.213 -> 2136.573 us (+78.02%); it is rejected without a model run.
Q2 extends this owned window to one separate paired-wave hypothesis from the
same palette base. It retains LDS reuse and assigns the existing low/high K16
chains to separate physical waves, preserving their ordered sums and final
addition. Only HC down uses 512 threads; LDS remains 24 KiB, static VGPR152.
Updated guards receive another CPU/sanitizer arm before the same independent
HC fixture and rotating-weight benchmark. The fresh reference above remains
the component control. All original numerical, ownership and thermal rules
remain; complete-model comparison is conditional on useful component benefit.
No core interleaving until the verified campaign release.

The paired-wave arm preserves all 22 outputs and four original numerical
failures but increases down median 4.59%. Inspection identifies a separate
loading imbalance in this layout: only 128/512 threads load weights and
256/512 load activations. One bounded follow-up distributes 16-byte chunks
across all 512 threads, retaining staged LDS bytes and arithmetic. The combined
source uses 129 VGPR, 24 KiB LDS and no private scratch. It receives updated
CPU/sanitizer source-guard qualification before the existing HC component
comparison against the same fresh reference. Runtime benefit is unproven;
no change to original weights, limits, ownership or conditional model gate.

The combined component completes with all 22 output/oracle records exact and
the same four failing library controls. Its down median falls 1200.213 ->
1139.751 us (-5.04% time), while unchanged up falls 1.68%. This relative
advantage justifies the admitted complete-model screen: fresh affine-palette
Q2, paired/coalesced Q2 and pristine UD, each pp2048/tg128 with full MMQ rebuild,
one warmup plus three measured sessions and 15-second untimed idle before each.
No component rate is promoted to model throughput. Each build/GPU arm obtains
four fresh leases; the window remains owned until verified final closure.

All ten HC data-reuse runners and 42 commands now finish. Three source-guard
arms each pass 12/12 Debug and 12/12 ASan/UBSan. The four component commands
retain their original numerical-control exit 1; every other command exits 0.
All 291 artifacts verify. The paired/coalesced component gain does not survive
the complete model: prefill 1314.803 -> 1310.904 tokens/s (-0.30%), with all
21 reference/candidate output files exact. All three new candidates are
rejected; the selected affine-palette development source remains unchanged.

Q2 releases this window at **2026-10-03 00:04:15.591646 UTC**, verifying all
ten runners and 42 command identities/groups/sessions absent, empty KFD,
four original leases EX|NB/free and all five original-model stat witnesses
unchanged. Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-hc-data-reuse-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**00:04:44.987086 UTC** verifies observer PID 2757371, group/session 2757368
and start ticks 155124982 absent, with empty KFD. Both observers exit 0.
No Q2 remote job, waiter, lease or automatic retry remains. Core may take the
next window with fresh coordinated admission. Q2 continues local reporting
and checkpointing; the persistent receipt, registry and this ledger record
handover while the direct MCP transport has been unavailable.
The outgoing release notification also fails at that transport; delivery is
not claimed. Local receipt validation confirms closure against all ten
collected result hashes and the observer's actual exit 0.

The previous goal turn is progress: checkpoint `2bb8da0` completes the three
HC data-reuse rejections and the fresh complete-model comparison. Read-only
admission at **2026-10-03 00:22:12.437318 UTC** finds empty KFD, four original
leases EX|NB/free and that release still last in the shared registry. Core's
ledger has no later campaign; the latest explicit direction remains local
reporting. Q2 takes a bounded HC library-algorithm window: CPU/sanitizer source
guards, a synthetic F16 comparison of the current native kernel and hipBLASLt
heuristics with at most 64 MiB private workspace, and complete models only if
useful component results warrant them. The existing 100 MiB weight rotation
and independent FP64 limits remain. No original weight conversion, global
library cache, installation, foreign change or hardware tuning is authorized.
Each build/GPU arm takes four fresh leases under the 98 C inclusive/lower
exposed limits. Core must not interleave until verified closure. Direct read-
thread transport is still unavailable; this agreed ledger records admission.

The host arm passes 12/12 Debug and 12/12 ASan/UBSan. The first library sweep
finishes but exposes inherited cout formatting changed by library calls: small
errors print as 0.00. Its raw result/exit 1 remain; a logging-only correction
repeats the sweep and preserves all output hashes. Both workspace caps return
the same seven zero-workspace algorithms per shape. HC down index 7526 saves
14.66–17.94% component time against native before/after, but exceeds the original
FP64 threshold and fails exact token-position invariance. Under the owner's
explicit authorization to measure speed despite retained numerical failures,
Q2 extends this window to an isolated n2048 HC down dispatch using that index,
then its component check and matched pp2048/tg128 models. HC up remains fused
and unchanged. Updated source guards receive CPU/sanitizer qualification first;
every GPU/build arm still takes four fresh leases. No numerical acceptance,
runtime adoption, added workspace or full-model speedup is claimed yet.

All nine HC library runners and 38 commands finish. Both host arms pass 12/12
Debug and 12/12 ASan/UBSan; all 322 artifacts verify. Four synthetic commands
retain actual exit 1 with their declared numerical failures. Complete-model
prefill improves 1314.354 -> 1341.371 tokens/s (+2.06%); fresh UD is 1665.648.
All nine token files agree, but eight 2K logit files change. The isolated library
candidate is not promoted; palette remains selected and parity stays open.

Q2 releases this window at **2026-10-03 01:03:41.109532 UTC**, verifying nine
runners and 38 command identities/groups/sessions absent, empty KFD, four
original leases EX|NB/free and five original-model stat witnesses unchanged.
Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-hc-library-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**01:04:24.015413 UTC** verifies observer PID 2778360, group/session 2778357
and start ticks 155481536 absent, with empty KFD. Both observers exit 0.
No Q2 remote job, waiter, lease or automatic retry remains. Core may take the
next window with fresh coordinated admission; Q2 continues local reporting and
checkpointing. This ledger, persistent receipt and shared registry record the
handover independently of direct thread-message transport.
The outgoing release notification also fails at that MCP transport; delivery
is not claimed. Local closure validation checks all nine collected result
hashes and both observers' actual exit 0.

The previous goal turn is progress: checkpoint `12c884b` measures a 2.06%
exploratory library gain while retaining its numerical failures. Fresh read-only
admission at **2026-10-03 01:27:21.137902 UTC** finds empty KFD, four original
leases EX|NB/free and that campaign's release still last in the shared registry.
Core's ledger has no later campaign and still records local reporting after
R12; direct read-thread transport remains unavailable. Q2 takes a bounded
consumer-narrowing window under the agreed ledger protocol: qualify updated
CPU/sanitizer guards, then test the isolated HC down F32-input specialization
against the original narrow-plus-GEMM path, retaining all 22 original FP64
cases plus ten new exact/independent comparisons and rotating-weight timings.
The candidate moves the existing IEEE F16 rounding into input loads, without
changing original weights, tile geometry, either K16 sum chain or buffer
ownership. Static resources remain 251 VGPR/24 KiB LDS/zero private scratch;
no runtime speedup is assumed. Complete matched Q2/UD models follow only a
useful component result. Each build/GPU arm takes four fresh leases under the
98 C inclusive/lower exposed bounds. No core interleaving until verified
release, no foreign modification and no automatic retry are authorized.

The input-fusion component finishes with all 22 original controls unchanged,
all ten new complete-output pairs byte-exact and all five timed replays exact.
The new n129/tiny-input case exceeds error/peak at 2.17215e-5 on both identical
paths; the 2e-5 limit and four earlier library-control failures remain unchanged.
Actual command exit 1 is retained. Median complete narrow-plus-projection time
falls 1907.280 -> 1786.319 us (-6.34%), with every alternating pair faster.
Under the owner's standing authorization to measure performance while retaining
numerical flags, Q2 proceeds to the admitted fresh palette/Q2-input/pristine-UD
pp2048/tg128 comparison. Each source receives a full MMQ rebuild and one warmup
plus three fresh sessions, with 15-second idle excluded from timing. Exact
model replay remains required for this arithmetic-preserving change. The
window stays owned until verified closure; every arm acquires four fresh leases.

The complete Q2 candidate preserves all 21 saved files but regresses prefill
1316.149 -> 1289.116 tokens/s (-2.05%). Its component gain does not survive
the model; the candidate is rejected for performance and palette stays selected.
Q2 extends this owned window by one bounded diagnostic pair: fresh palette and
HC-input pp2048/tg16 profiles, each replayed against its own just-completed
unprofiled arm. These full source builds and profiles still take four fresh
leases; they attribute the regression and cannot replace unprofiled throughput.
The already-planned UD arm completes first. No new tuning candidate or automatic
retry is queued; verified closure follows all seven terminal runners.

Both diagnostic profiles finish and replay 14 saved model/token comparisons
each exactly. The candidate removes 96 narrowing launches and saves 60.191 ms
there, but its HC down projection adds 90.674 ms; total prefill kernel time
increases 28.708 ms. This attributes the measured regression without claiming
a hardware cache cause. All seven runners, 35 command exits and 205 artifacts
verify. The synthetic command retains numerical-failure exit 1; the other
34 commands exit 0. No candidate promotion occurs.

Q2 releases this window at **2026-10-03 02:02:35.780436 UTC**, verifying seven
runners and 35 command identities/groups/sessions absent, empty KFD, four
original leases EX|NB/free and five original-model stat witnesses unchanged.
Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-hc-input-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**02:03:10.196809 UTC** verifies observer PID 2798982, group/session 2798979
and start ticks 155835003 absent, with empty KFD. Both observers exit 0;
all seven release result hashes match locally collected evidence. No Q2 remote
job, waiter, lease or automatic retry remains. Core may take the next window
with fresh coordinated admission; Q2 continues local reporting and checkpointing.
The outgoing notification fails at the direct MCP HTTP transport; delivery is
not claimed. The persistent receipt, shared registry and this ledger remain
the recorded handover under the agreed fallback protocol.



The previous goal turn is progress: checkpoint `c796ab5` rejects consumer
narrowing and attributes its lost model benefit to HC down. Fresh read-only
admission at **2026-10-03 02:21:49.237883 UTC** finds empty KFD, all four original
leases EX|NB/free and that release still last in the registry. Core's ledger
has no later campaign and retains its explicit local-reporting direction after
R12. Direct read-thread transport still fails. Under the agreed ledger protocol,
Q2 takes a bounded HC up wave-pair window: CPU/sanitizer guards, then fresh
palette/candidate fused-HC component comparisons with eleven independent cases
and 100 MiB rotating weights. The candidate distributes the original two K16
chains across wave pairs to enable a 256x128 tile; static compilation reports
242 VGPR, 24 KiB LDS and zero private scratch, with no speed claim. Complete
matched Q2/UD models follow only a useful component result. Every build/GPU arm
takes four fresh leases with the 98 C inclusive/lower exposed bounds. No core
interleaving until verified release, foreign changes or automatic retry. The
qualified runtime, original model files and numerical limits remain unchanged.

Both HC up component arms exit 0: eleven independent FP64 cases each pass,
all 62 saved cross-source files match and all five post-timing replays per arm
are exact. Fused-path median time falls 1163.686 -> 842.188 us (-27.63%), while
the unchanged separate-path control differs +0.58%. This useful component gain
admits fresh complete pp2048/tg128 palette Q2, paired-up Q2 and pristine UD,
each with full MMQ rebuild, one warmup plus three measured fresh sessions and
15-second untimed idle. Exact model replay remains required. The Q2 window
stays owned through those arms and verified closure; every arm acquires four
fresh leases. No component speedup is presented as model throughput.

The fresh complete-model comparison retains all 21 saved Q2 files exactly and
raises prefill **1312.915 -> 1335.837 tokens/s (+1.75%)**, saving 26.766 ms.
Decode medians differ -0.0813% with overlapping ranges and unchanged scalar
source; zero-margin non-regression is not established. Fresh UD measures
1671.709 PP / 24.332835 TG, leaving the new candidate 20.09% / 0.99% behind.
The paired-up source becomes the next prefill development candidate, without
qualified-runtime promotion. All six runners, 24 command exits and 217 artifacts
verify; every command exits 0. No new remote experiment is queued.

Q2 releases this window at **2026-10-03 02:52:18.082989 UTC**, verifying six
runners and 24 command identities/groups/sessions absent, empty KFD, four
original leases EX|NB/free and five original-model stat witnesses unchanged.
Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-hc-up-chains-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**02:53:03.406795 UTC** verifies observer PID 2816052, group/session 2816049
and start ticks 156133233 absent, with empty KFD. Both observers exit 0;
all six release result hashes match locally collected evidence. No Q2 remote
job, waiter, lease or automatic retry remains. Core may take the next window
with fresh coordinated admission; Q2 continues local reporting and checkpointing.
The outgoing notification fails at the direct MCP HTTP transport; delivery is
not claimed. The persistent receipt, shared registry and this ledger remain
the recorded handover under the agreed fallback protocol.

The previous goal turn is progress: checkpoint `d2e4121` retains exact paired
HC up and a measured 1.75% complete-prefill gain, with parity still unmet.
Fresh read-only admission at **2026-10-03 03:10:13.012027 UTC** finds empty
KFD, all four original leases EX|NB/free and the paired-up release last in the
registry. Core's ledger still records local analysis after R12 and no later
campaign; direct read-thread transport remains unavailable. Under the agreed
fallback protocol Q2 takes a bounded wider HC-down window: updated CPU/ASan
guards, then fresh retained/candidate HC component arms with the existing
22 independent cases and 100 MiB rotating weights. The candidate preserves
both K16 sequences while using 128x128/BK2 tiles and physical wave pairs;
three row blocks replace five, with padded final rows. Static resources are
204 VGPR / 32 KiB LDS / zero private scratch. The retained HC-up specialization
keeps its 242 VGPR / 24 KiB LDS / zero scratch. Complete-model Q2/UD comparison
follows only a useful component gain. Existing numerical-control failures and
the owner's authorization to measure performance with those flags remain
explicit. Every build/GPU arm takes four fresh leases and the 98 C inclusive
or lower exposed bounds. No interleaving, foreign mutation or automatic retry;
Q2 owns the window through verified closure.

The wider BK2 down component retains all 22 complete output hashes and the
same four numerical-control failures, with actual exit 1. Median down time
changes 1149.699 -> 1140.452 us (-0.80%); ranges overlap, and the unchanged up
control differs +2.19%. No useful model gain is established. Q2 admits one
bounded follow-up in this owned window: the identical wider tile with BK1,
reducing shared-memory staging while doubling stage barriers. Updated source
guards receive fresh CPU/ASan qualification before its GPU arm. The original
K16 sequence and all existing checks remain fixed. Complete models still
require a useful component result; every build/GPU arm takes fresh leases.

The BK1 follow-up preserves all 22 outputs and original numerical verdicts,
but median down time rises to 3382.034 us versus 1149.699 us (+194.17%).
It is rejected despite 161 VGPR / 18 KiB LDS / zero private scratch. Q2 admits
one final bounded component probe in this window: retain wider BK2 and stage
each adjacent 16-byte weight/input chunk through neighboring lanes. All 512
threads participate in stage fetches; LDS layout, both ordered chains and the
epilogue remain fixed. The retained fused-up specialization is excluded.
Fresh CPU/ASan guards precede the GPU arm, with all existing exact/FP64 checks,
100 MiB weight rotation and fresh leases. Models remain conditional on a useful
component gain. No next tuning candidate or automatic retry is queued.


The final contiguous-read variant preserves all 22 operator outputs and the
same four numerical failures, but increases median down time by 9.74%.
None of the three wider-down sources is selected; the paired-up development
candidate remains unchanged. Seven runners, 30 command exits and 213 artifacts
verify: four component commands retain exit 1, the other 26 commands exit 0.
Three host guard cohorts each pass 12/12 Debug and 12/12 ASan/UBSan on .157.
No original model was opened; no complete-model arm was admitted.

Q2 releases this window at **2026-10-03 03:29:32.419115 UTC**, verifying seven
runners and 30 command identities/groups/sessions absent, empty KFD and four
original leases EX|NB/free. Persistent receipt:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-hc-down-wide-window-release.json`.
The shared registry records `window_release`. Independent retirement at
**03:36:11.200633 UTC** verifies observer PID 2829677, group/session 2829674
and start ticks 156356667 absent, with empty KFD. Both observers exit 0;
all seven release result hashes match locally collected evidence. No Q2 remote
job, waiter, lease or automatic retry remains. Core may take the next window
with fresh coordinated admission; Q2 continues local reporting and checkpointing.
The outgoing notification fails at the direct MCP HTTP transport; delivery is
not claimed. The persistent receipt, shared registry and this ledger remain
the recorded handover under the agreed fallback protocol. No further remote
experiment is queued in this released window.


The previous goal turn is progress: checkpoint `d5bbd9b` rejects three wider
HC down mappings with exact component replay and verified closure, directing
work back to routed experts. Fresh read-only admission at **2026-10-03
03:57:37.227561 UTC** finds empty KFD, all four original leases EX|NB/free and
the wider-down release last in the shared registry. Core's ledger still
records local analysis after R12 and no later campaign. Direct read-thread
transport fails; the agreed ledger fallback applies.

Q2 takes a bounded routed-down tile window: host CPU/ASan qualification,
then one synthetic component arm comparing the retained source's existing
48/64-token packed-Q2 dispatches. It uses 512/128/64 active experts, so every
active encoded weight set exceeds 32 MiB; both tile orders alternate over
five timing samples. Complete guarded outputs and 1024 independent FP64 dots
per routing must agree at the original limits. The prospective selection
predicate is UD's existing no-extra-padding condition; no Q2 executor change
or model arm is admitted until a useful component result. Full matched Q2/UD
models then require fresh rebuilds and exact replay. Every build/GPU arm
acquires four fresh leases with the 98 C inclusive/lower exposed bounds.
No interleaving, foreign mutation or automatic retry; Q2 owns the window
through verified closure. Source and evidence remain in persistent paths.


All three 48/64 comparisons pass complete-output replay and 1024 FP64 dots
at the unchanged limits, but tile64 increases component median time by
4.40% / 7.22% / 7.51% for 512/128/64 active experts. The two cases selected
by the prospective UD predicate also regress. No executor change or full-model
arm is admitted. Q2 admits one bounded follow-up in the same owned window:
compare the existing packed-Q2 tile16 against tile48 using the same three
routings, more-than-32-MiB active weight sets, alternating timing order and
complete output checks. Fresh CPU/ASan guards precede this GPU arm; four
fresh leases remain mandatory. Existing kernel arithmetic and source stay
unchanged. Models remain conditional on a useful measured component gain.
The predicate recorded by the fixture describes reserved tile capacity;
short bucket WMMA work already skips inactive 16-row subtiles.


The operator now requests a recap and reassessment. The prepared tile16
GPU follow-up is withdrawn before launch; only its second host guard cohort
completed (12/12 Debug and 12/12 ASan/UBSan). No further GPU experiment or
model arm is queued. The completed tile64 result is numerically exact and
slower in all three routings. Offline trace inspection also finds that the
historical matched UD prefill used tile48 for all 48 expert-down calls, so
missing tile64 selection does not explain that measured Q2/UD gap. Closure
now covers three completed runners and fifteen command exits, all zero.


Q2 releases the routed-tile window at **2026-10-03 04:17:41.779789 UTC**.
Three runners and fifteen command identities/groups/sessions are absent; KFD
is empty and all four original leases are EX|NB/free. The persistent receipt is
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/q2-down-tiles-window-release.json`;
the shared registry records `window_release`. All three result hashes match
the locally collected reports, with 21 verified artifacts and every command
exit 0. No original model was opened. Independent observation at
**04:18:26.196922 UTC** verifies closure observer PID 2844769, group/session
2844766 and start ticks 156645580 absent. Both observers exit 0.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window with fresh coordinated admission. The outgoing notification again fails
at the direct MCP HTTP transport; delivery is not claimed. The persistent
receipt, registry and this ledger retain the handover under the agreed fallback.
Q2 continues local reassessment, including read-only historical DS4 qualification
reports at the owner's request; no foreign source or artifact is imported.


The previous goal turn is progress: checkpoint `3e0fa93` verifies the tile64
rejection and identifies different activation/reduction contracts in historical
DS4 evidence, with fused attention already active. Fresh admission at
**2026-10-03 04:39:43.850831 UTC** finds empty KFD, four original leases
EX|NB/free and the routed-tile release last in the registry. Core's ledger
still records local analysis after R12; direct read-thread transport fails.
The agreed ledger fallback applies; no later foreign campaign is observed.

Q2 takes the bounded Q2 single-chain HC window: CPU/ASan guards; fresh retained
Q2 and pristine UD marked profiles replayed against their saved unprofiled
controls; then retained/candidate HC component arms with 22 original independent
FP64 cases and 100 MiB rotating weights. Only F16 HC down M320/K10240/n>=96
changes from separate K16 chains plus final addition to one sequential chain.
This deliberately changes rounding, not original model bytes or activation
precision. Static resources are 219 VGPR / 24 KiB LDS / zero private scratch,
versus retained down 251 VGPR; paired HC up stays at 242 VGPR. This is no speed
claim. The full format check reproduces the same preexisting failures in two
unmodified upstream test files; changed-file format, host/device syntax and
exact 1019-file patch reconstruction pass. Original failures remain recorded.

Useful component improvement admits fresh full-build Q2 reference/candidate/UD
pp2048/tg128 under the owner's authorization to measure speed while retaining
numerical flags. No threshold is relaxed; model distribution changes will be
reported. Every build/GPU arm takes four fresh leases and current thermal/
process checks, with 98 C inclusive or lower exposed bounds. No core
interleaving until verified closure, foreign mutation, deployment or automatic
retry. Source and evidence remain in persistent project paths.

The fresh Q2/UD profiles finish with 28/28 exact replay checks. An additional
host cohort qualifies a correction to offline HC template classification;
both cohorts pass 12/12 Debug and 12/12 ASan/UBSan. The component reference and
candidate finish with actual numerical exits 1, preserving 4 and 12 failures
respectively and every timing sample. Single-chain down is 14.14% slower,
while its unchanged control changes -0.17%; it is rejected. The conditional
full-model benchmark arms are not admitted. The owner's bitfield question
produces a separate local device-only compilation probe, with no GPU run or
model change and no runtime performance verdict.

Q2 releases this window at **2026-10-03 05:04:19.071141 UTC**. Six runners
and 32 command identities/groups/sessions are absent, KFD is empty and the
four original leases are EX|NB/free. Five original model stat witnesses agree.
The persistent receipt is `run/q2-hc-single-chain-window-release.json` under
the `.157` LIE project; the shared registry records `window_release`. All
162 collected artifacts and six result hashes verify. Thirty command exits
are zero; the two recorded numerical exits are one. Independent observation
at **05:05:39.030000 UTC** verifies closure observer PID 2860991, group/session
2860988 and start ticks 156925332 absent. Both observers exit zero.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window with fresh coordinated admission. The direct outgoing notification
again fails at the MCP HTTP transport; delivery is not claimed. The agreed
registry/ledger fallback retains this handover. Q2 continues local reporting
and checkpoint work only.

The previous goal turn is progress: checkpoint `3c836f0` rejects slower,
less accurate single-chain HC, refreshes Q2/UD attribution and verifies the
bounded bit-representation hypothesis in assembly. Parity remains unmet.
Fresh observation at **2026-10-03 05:17:56.739792 UTC** finds empty KFD,
four original leases EX|NB/free and the HC single-chain release last in the
registry. Core's ledger still records local work after R12. Direct read-thread
transport fails; the agreed ledger fallback applies, with no later campaign
observed.

Q2 takes a bounded staged-palette window. The candidate derives independently
from retained paired-HC-up source and stores four rounded F16 weights in the
same eight-byte LDS slot formerly holding two F32 affine coefficients. Both
half-waves then consume those bits. Original storage, two activation planes,
WMMA order, residual correction and raw-input control remain unchanged.
Local static qualification halves mixed FMA-to-half instructions from 12 to 6;
tile48 retains 144 VGPRs and 24,832 LDS bytes with zero private scratch. The
first host syntax attempt lacks the fixture's generated include path; that
exit 1 is preserved and corrected. Shared format retains the known unchanged
upstream violations; changed-file format and exact reconstruction pass.

The admitted sequence is CPU Debug/ASan guards, existing packed operators,
fresh reference/candidate packed-down component timing with 315 MiB of encoded
weights, exact complete-output replay and independent FP64 checks. Useful
component benefit admits fresh full-build retained/candidate/UD pp2048/tg128
screens under the existing owner authorization to retain numerical flags while
measuring performance. Exact output and unchanged numerical limits remain the
acceptance contract. Every GPU/build arm takes four fresh nonblocking leases
and thermal/process checks, at 98 C inclusive or lower exposed bounds. No
interleaving until verified closure, foreign mutation, automatic retry or
publication. Sources and evidence stay in persistent project paths.

The staged-palette candidate passes all independent operators and exact output
checks but adds 0.98% to component median time (raw control -0.37%). No useful
gain is observed, so the conditional model benchmark arms are not admitted.
All 52,428,800 shaped outputs and 62 saved operator buffers match; the
unchanged independent limits pass. The `.157` CPU cohort passes 12/12 Debug
and 12/12 ASan/UBSan.

Q2 releases the window at **2026-10-03 05:26:44.312600 UTC**. Four runners
and fifteen command identities/groups/sessions are absent, KFD is empty and
all four original leases are EX|NB/free. Every command exits zero and all
83 collected artifacts verify; no model is opened. The persistent receipt is
`run/q2-staged-palette-window-release.json` in the `.157` LIE project and the
shared registry records `window_release`. Independent observation at
**05:27:14.653613 UTC** verifies closure observer PID 2868795, group/session
2868792 and start ticks 157059857 absent. Both observers exit zero.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window after fresh coordinated admission. The outgoing notification fails at
the direct MCP HTTP transport; no delivery is claimed. The agreed registry/
ledger fallback preserves this handover. Q2 continues local reporting and
checkpoint work only.

The previous goal turn is progress: checkpoint `0856bd5` preserves exact
staged-palette results and rejects its 0.98% component regression. Q2/UD parity
remains unmet. Fresh read-only admission at **2026-10-03 05:38:28.390742 UTC**
finds KFD empty, the four original leases EX|NB/free and staged-palette release
last in the registry. Core's ledger still records local work after R12; direct
read-thread transport fails. The agreed ledger fallback applies.

Q2 takes a bounded full-row HC-down window: CPU Debug/ASan guards followed by
fresh retained/candidate `hc-pp-bench` arms with 100 MiB rotating weights,
22 independent FP64 cases and exact saved-buffer replay. Only useful component
benefit admits the documented full-build C1 retained/candidate/UD model screen.
The candidate covers M320/K10240 with BM320/BN32/BK2, preserving the two ordered
K16 accumulation chains. At n2048, input stage replication falls fivefold while
weight staging rises fourfold and blocks fall 80 to 64; those are logical counts,
not measured traffic. Compiled resources are 241 VGPRs, 44 KiB LDS and no private
scratch. The first static command mistakenly compiled the previous source; its
actual exits are preserved, and corrected source-bound commands pass. Inherited
full-format failures remain separate from the passing changed-file check.

Every build/GPU arm reacquires all four original leases and validates process
and thermal state, retaining 98 C inclusive or lower exposed limits. No gap
interleaving, model conversion, dependency installation, foreign mutation,
automatic retry or publication. All sources and evidence remain persistent.

The full-row component completes all timings and reproduces the 22 complete
operator hashes, with the same four inherited fallback failures and actual
exit 1. Its median down time increases 3.18%; the unchanged up control increases
1.01%. No model arm follows this candidate. This window admits one focused
follow-up: BM160/BN64/BK2 with two row groups, the same 64 blocks at n2048 and
28 KiB LDS instead of 44 KiB. This halves logical weight staging relative to
full-row while retaining two input copies instead of the reference's five.
Both accumulation chains and the isolated bounded epilogue are preserved.
Updated CPU guards precede the new component arm. The same fresh reference
remains the control; useful component gain and exact replay are still required
before any model arm. No unbounded variant sweep or automatic retry is queued.

The half-row arm also reproduces all operator hashes and preserves only the
four inherited fallback failures. Its down median is 1.33% lower while its
unchanged control is 0.24% higher, but observed down ranges overlap. One
explicit reverse-order pair (half-row, then retained reference) is admitted
to resolve this small-benefit uncertainty. Source and fixtures are frozen;
fresh four-lease admission remains mandatory per arm. These are additional
measurements of a completed experiment, not retries of missing or live work.

The reverse-order pair preserves all operator hashes and existing failures,
but half-row median time now increases 0.44% (up control +0.23%). Neither
geometry supplies a consistent useful gain; no model arm is admitted.
All fifty timing samples and 254 artifacts are retained. Both CPU cohorts pass
12/12 Debug and 12/12 ASan/UBSan; five component exits 1 preserve only the
four inherited numerical failures, and all other 22 command exits are zero.

Q2 releases the row-reuse window at **2026-10-03 05:54:12.255241 UTC**.
Seven runners and 27 command identities/groups/sessions are absent, KFD is
empty and the four original leases are EX|NB/free. No model was opened.
Persistent receipt: `run/q2-hc-row-window-release.json` on `.157`; the shared
registry records `window_release`. Independent observation at
**05:55:21.869301 UTC** verifies observer PID 2879283, group/session 2879280,
start ticks 157224651 absent. Both observers exit zero and all seven remote
result hashes match the collected receipts.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window after fresh admission. Direct thread notification fails at its MCP
transport; no delivery is claimed. This ledger and the shared registry preserve
the agreed handover. Q2 continues local reporting/checkpoint work only.

The intervening owner clarification on bitfields is a no-progress turn for
Q2/UD parity. Fresh admission at **2026-10-03 06:21:45.523684 UTC** finds KFD
empty, four original leases EX|NB/free and the row-reuse release last in the
registry. Core's ledger still returns the window after R12 and records local
work only. Direct read-thread transport fails; the agreed ledger fallback applies.

Q2 takes a bounded HC producer/consumer window: CPU Debug/ASan guards followed
by the new complete combine/narrow/down fixture. The paired-output source is
rebased onto retained HC-up chains while keeping original ordinary and MoE
combine kernels for interleaved controls. Six independent norm/down cases cover
96/97/129 rows and normal/tiny/alternating inputs. Timings cover ordinary and
MoE complete sequences at 2048 rows, five paired samples with rotating 100 MiB
weights; arm order and output allocations alternate. GPU event timing surrounds
the complete sequence without intermediate synchronization. All F32/F16 buffers
are compared, with unchanged 2e-5 independent operator limits and scalar narrowing.

This is a diagnostic of the previous producer saving/consumer regression, not
an automatic promotion or admission of another full-model run of the rejected
norm-copy mechanism. A further mechanism needs evidence and an explicit bounded
extension here. Each build/GPU arm requires fresh four-lease/process/thermal
admission at 98 C inclusive or lower exposed limits. No interleaving, foreign
mutation, model conversion, dependency installation, automatic retry or publication.
All source and evidence remain under persistent project paths.

The sequence arm completes at **06:25:27.734011 UTC**. All six complete
reference/candidate frontiers and ten timed replays are exact. One tiny-input
ordinary-down case exceeds the unchanged independent peak-scaled limit on both
identical outputs (2.16019e-5 versus 2e-5); actual exit 1 is preserved. Complete
median time rises 26.69% ordinary and 9.32% MoE with paired output. No model arm
is admitted. This window adds one focused half-row interaction arm: apply the
previous bounded BM160/BN64 down geometry after each producer, using the same
fixture and all original numerical limits. Updated host guards precede it.
The test resolves whether lower logical input staging helps this consumer after
producer writes; isolated-GEMM results did not answer that question. Source and
fixtures stay isolated, all fresh lease/thermal rules remain, and no unbounded
sweep or automatic retry is queued.

The half-row sequence retains all full-buffer outputs and the same tiny-input
independent failure. It does not recover the producer-copy regression: paired
ordinary/MoE sequence time increases 26.86%/13.38% versus its separate-producer
control. Neither paired-output geometry is promoted and no model arm follows.
All forty timings, 128 within-arm full-buffer hash pairs, 64 cross-geometry
hash pairs and 36 saved buffer pairs verify. Both CPU cohorts pass 12/12 Debug
and 12/12 ASan/UBSan. All 94 artifacts verify; sixteen command exits are zero
and the two numerical exits are one. Model access is false for every arm.

Q2 releases the sequence window at **2026-10-03 06:35:11.147429 UTC**.
Four runners and eighteen command identities/groups/sessions are absent,
KFD is empty and all four original leases are EX|NB/free. Persistent receipt:
`run/q2-hc-sequence-window-release.json` on `.157`, also recorded in the shared
registry. Independent observation at **06:35:35.885265 UTC** verifies closure
observer PID 2892605, group/session 2892602, start ticks 157470514 absent.
Both SSH commands exit zero. GPU/CPU observed maxima are 61/79.625 C.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window with fresh admission. Direct outgoing notification fails at its MCP
transport; delivery is not claimed. This ledger and the registry preserve the
agreed handover. Q2 continues local analysis/reporting and checkpoint work only.

The previous goal turn is progress: `2dfa6eb` records complete producer/down
measurements and rejects both paired-output geometries. Parity remains unmet.
Fresh admission at **2026-10-03 07:05:18.603470 UTC** finds empty KFD, all four
original leases EX|NB/free and the sequence release last in the registry.
Core's ledger still returns the window after R12 with subsequent work local;
direct read-thread transport fails. The agreed ledger fallback applies.

Q2 takes a bounded deferred-normalization window. The isolated numerical source
keeps the original control kernels and omits the large F32 norm store, retaining
four F32 scales per token and the original F16 down input. Both later consumers
reconstruct normalized values from the retained residual, gamma and scales.
The measured gamma*scale rounding precedes residual multiplication. Static
compilation/reconstruction passes, twenty control bodies remain identical,
and the new mix retains 242 VGPRs/24 KiB LDS with no private scratch.

CPU Debug/ASan guards precede a GPU fixture measuring complete combine/down/
SiLU/up/mix/injection cycles. Injection partials feed the next iteration, and
the F16 input allocation is reused for mixed output as in production. Eight
cases cover 96/97/129/257 rows, tiny/alternating inputs and absent injection;
the original 2e-5 independent limits remain. Timings use 2048 rows, sixteen
iterations, five paired samples and 200 MiB of rotating down/up weights.
All numerical diagnostics and reconstruction captures are outside timing.
The source has no executor dispatch yet and runner guards refuse model runs.
Only useful complete-cycle benefit permits a subsequent explicit bounded
integration/model extension; there is no automatic model admission.

Each GPU/build arm requires fresh four-lease/process/thermal admission, at
98 C inclusive or lower exposed limits. No interleaving, foreign mutation,
model conversion, dependency installation, automatic retry or publication.
Sources and evidence remain in persistent project paths.

The deferred-normalization arm completes all twenty component timings and exits
one for numerical qualification: all 26 complete replays differ. Initial half
and down outputs remain exact, but F32 reconstruction and its later consumers
do not. Ordinary cycle time increases 10.29%; the MoE median decrease of 1.89%
has overlapping ranges and is unqualified. The source remains component-only,
no model is opened and no integration/model extension is admitted.

Q2 releases this window at **2026-10-03 07:14:59.723399 UTC**. Both runners and
all nine command identities/groups/sessions are absent; KFD is empty and all
four original leases are EX|NB/free. Persistent `.157` receipt:
`run/q2-hc-deferred-norm-window-release.json`, also in the shared registry.
Independent observation at **07:15:31.721947 UTC** verifies closure observer
PID 2904671, group/session 2904668, start ticks 157709398 absent. Both SSH
commands exit zero. CPU Debug and ASan/UBSan each pass 12/12; 55 collected
artifacts verify. Eight command exits are zero, one numerical exit is one.
GPU/CPU observed maxima are 52/81.25 C.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window with fresh admission. Outgoing thread notification fails at its MCP
transport; delivery is not claimed. The registry and this ledger preserve the
agreed handover. Subsequent Q2 work is local reporting and checkpoint only.

Core subsequently asks about `.155` ownership before its own bounded functional
work there. This Q2 workstream has no `.155` GPU/model-file use or reservation;
all runtime tests above ran on `.157`. Local work only reads source and saved
evidence. The `.157` release above still applies. The direct reply also fails
at the outgoing MCP transport; this ledger records the answer without claiming
delivery or acquiring a new window.

The previous goal turn is progress: checkpoint `4bc9b17` records the rejected
deferred-norm cycle and leaves the selected Q2 source unchanged. Q2/UD parity
remains unmet. Fresh admission at **2026-10-03 07:25:38.412381 UTC** finds empty
KFD, four original leases EX|NB/free and the deferred-norm release last in the
registry. Core's latest received message reserves no `.157` work; its functional
plans concern `.155`. Direct read-thread still fails at the outgoing transport.
The documented coordination-ledger fallback applies.

Q2 takes a bounded HC row80 component window: CPU Debug/ASan guards followed
by one retained and one candidate `hc-pp-bench` arm. Only original-F16 HC down
M320/K10240/n>=96 changes. The isolated kernel uses BM80/BN128/BK2/WM1/WN8,
512 threads and four row blocks. It preserves both ordered K16 wave sums and
their low+high F32 addition. Logical input staging falls 200 to 160 MiB at
n2048 without increasing the 100 MiB logical weight staging. Physical traffic
and speed remain unmeasured. Static compilation gives 137 VGPR, 26 KiB LDS,
zero private scratch; eleven other dense bodies are assembly-identical.

The existing 22-case independent FP64 fixture and all output hashes remain;
each timing shape rotates sixteen matrices over 100 MiB for five samples.
Numerical failures retain their actual exits, with unchanged 2e-5 limits.
A useful exact component gain is required before a separately recorded bounded
model comparison. Each runtime/build arm reacquires fresh four-lease/process/
thermal admission; 98 C inclusive or lower exposed limits remain. No model is
opened by these component arms, no foreign resources are modified, and no
unbounded sweep, retry, conversion, tuning, installation or publication occurs.

The row80 component comparison completes with all 22 full-output hashes exact
and the same four inherited fallback FP64 failures; both actual numerical exits
are one after all timing samples. Down median changes 1199.119 to 1130.607 us
(-5.7135%); unchanged up changes +0.4749%. Sample ranges overlap. This is a
screening lead, not a confirmed causal or complete-model speed gain.

Q2 extends this same bounded window to fresh retained/candidate `q2-bench2k`
arms, both with full MMQ rebuilds. C1 pp2048/tg128, one warmup and three measured
fresh sessions, MTP/prefix off, capacity 9216, chunk2048 and the existing
15-second excluded idle remain fixed. Original model files are read in place;
no conversion or write is admitted. All saved logits/input/output files must
be compared, and actual exits/thermals preserved. A useful complete-model gain
permits one fresh pristine UD control; a regression ends this candidate.
Each model/build arm takes fresh four-lease/process/thermal admission. This
adds no long-context, independent quality, serving or parity claim by itself.

Core repeats its `.155` ownership/local-model inquiry while this model pair is
running. Q2 again confirms no `.155` GPU/model-file use or reservation and no
verified local original-weight paths to offer. Local work is static compilation
and saved-evidence analysis only. This workstream's live model job is on `.157`.
The outgoing direct reply again fails at transport; delivery is not claimed.

The complete row80 comparison finishes with all 21 reference/candidate model
files exact and eighteen within-arm replay checks passed. Prefill median moves
1335.933710 to 1337.325450 (+0.104%); decode moves 24.09672252 to 24.08888365
(-0.0325%). Both ranges overlap. No useful complete-model gain is established,
so the candidate is not selected and no fresh UD arm follows. The reference
also reproduces all 21 files of the retained paired-up checkpoint.

Q2 releases the row80 window at **2026-10-03 07:40:59.295813 UTC**. Five runners
and twenty command identities/groups/sessions are absent; KFD is empty and
all four original leases are EX|NB/free. Persistent `.157` receipt:
`run/q2-hc-row80-window-release.json`, also recorded in the shared registry.
Independent observation at **07:42:53.752001 UTC** verifies closure observer
PID 2914497, group/session 2914494, start ticks 157865355 absent. Both observer
SSH commands exit zero. All 155 artifacts verify. Eighteen command exits are
zero and the two inherited component numerical exits are one; Debug/ASan
each pass 12/12. Model witnesses are unchanged, GPU/CPU maxima 82/92.75 C.

No Q2 GPU job, waiter, lease or automatic retry remains. Core may take the next
window with fresh admission. No `.155` GPU/model-file ownership is claimed.
Outgoing release notification again fails at its transport; this ledger and
registry preserve the agreed handover. Q2 continues local reporting/checkpoint
only, with the full parity objective still unmet.

The previous goal turn is progress: `e494804` closes row80 with complete-model
evidence and keeps the retained source selected. At **2026-10-03 08:02:44.790321
UTC**, fresh read-only admission finds empty KFD, all four original leases
EX|NB/free and row80 release last in the registry. Core's latest incoming
message explicitly reserves no `.157` work. Outgoing read/reply transport still
fails; the agreed ledger fallback applies. Q2 claims no `.155` GPU/model use.

Q2 takes a bounded down-scatter component window: CPU Debug/ASan guards,
packed operators, then retained/candidate original-shape packed benchmarks.
Only packed Q2 BN48/64 F32 output scatter changes: a padded block-wide
transpose and float2 stores reuse the existing LDS allocation. Both WMMA
accumulations, residual correction, input/weight bytes and buffers stay fixed.
Static device compilation, host fixture syntax, changed-file formatting and
1019-file reconstruction pass. Existing raw-input and BN16 controls remain.
Complete outputs, awkward tails and independent FP64 limits are checked before
any model admission. Performance remains a measured hypothesis.

Each GPU/build arm takes fresh original four-lease/process/thermal admission,
with 98 C inclusive or lower exposed limits. No original model is opened by
the component arms. Useful exact component benefit is required before an
explicit bounded model extension. No foreign mutation, conversion, tuning,
installation, automatic retry or publication is authorized. The owner's new
reactive-GPU/code-organization inquiry is analyzed locally against current
dependency/buffer ownership; no core-thread source is changed.

The down-scatter window finishes without model admission: all 62 saved operator
buffers and 52,428,800 shaped outputs are exact, but packed median time rises
2.376% while the unchanged raw control shifts +0.906%. The candidate is rejected.
Four runners and fifteen commands finish with exit zero; Debug/ASan each pass
12/12 and all 83 artifacts verify. Observed GPU/CPU maxima are 49/80.75 C.

Release at **2026-10-03 08:12:19.882695 UTC** verifies every owned runner/command
identity/group/session absent, KFD empty and four original leases EX|NB/free.
Persistent receipt `run/q2-down-scatter-window-release.json` and the shared
registry record the handover. Independent observation at **08:12:57.917570 UTC**
verifies observer PID 2924755, group/session 2924752, start ticks 158053414 absent.
Both SSH commands exit zero. No job, waiter, lease or automatic retry remains.
Core may take the next window with fresh admission. Subsequent organization and
dataflow work is local static analysis only; neither model files nor `.155` GPU
are used. Outgoing notification still fails; delivery is not claimed.

Core subsequently asks about `.155` and a USB antirez Q2 provider for its MTP
binding work. Q2 confirms no `.155` GPU/model-file reservation or use. The
qualified `patches/gufo-q2.patch` / `.deps/gufo-q2` port has original-Q2 AR
evidence on `.157`, including logical/stored down K640/768 and disk-backed BF16
PLE. The faster `hc-up-chains` development source retains its earlier unresolved
numerical drift. All this workstream's model runs use MTP off: no MTP/type39
provider qualification or identity match to core's particular USB file is
claimed. The direct answer again fails at outgoing transport; this read-only
ledger is the fallback. Neither provider is silently installed in core.

At **2026-10-03 08:39:50.803457 UTC**, fresh shared-overlap admission finds
empty KFD, all four original leases EX|NB/free and the down-scatter release
last in the registry. Q2 takes a bounded window for CPU Debug/ASan lifecycle
checks and synthetic GPU fork/join/drain exactness checks. If these pass, the
window admits a fresh retained/candidate C1 pp2048/tg128 comparison with full
MMQ rebuilds, MTP/prefix off, capacity 9216, chunk2048, one warmup and three
measured sessions, and the existing excluded 15-second idle. A separate short
profile may verify actual stream overlap after model replay succeeds. Each arm
takes fresh four-lease/process/thermal admission; 98 C inclusive or any lower
exposed hardware limit applies. No model writes, conversion, foreign changes,
installation, tuning, automatic retry or publication are admitted.

This scheduling-only candidate preserves every numerical kernel and tensor
allocation. A C17 bounded lifecycle controls a HIP side stream and two events
for the independent shared-expert branch. Complete-model timing, byte-exact
replay and observed stream overlap remain separate acceptance checks. No
component timing gain is required for this scheduling hypothesis. Useful model
gain may admit a fresh pristine UD arm; otherwise the candidate is rejected.

Core reports MTP CPU/provider progress without original-weight runs. Q2 still
claims no `.155` GPU/model use and has no MTP/type39 qualification to offer.
The outgoing checkpoint/window reply fails at transport again; delivery is
not claimed. This ledger and the shared registry remain the agreed fallback.

The shared-overlap prerequisite arms pass: Debug and ASan/UBSan each 13/13,
and all 32 original-shape GPU lifecycle cases compare 315,498,496 output bytes
exactly. These include real submitted work followed by injected launch/join
failure and cooperative cancellation. Packed inputs are invalidated before
each case; the parent consumes output only after the join/drain. Hardware
fault recovery is not qualified. The admitted fresh retained/candidate model
pair now starts with full MMQ rebuilds and the fixed protocol above.

The fresh shared-overlap model pair completes with all 21 files exact and all
18 within-arm replays exact. Prefill median decreases 1.02868%; decode changes
+0.01534%. This candidate is not selected and no fresh UD arm is needed.
The already admitted short candidate profile follows to determine whether
cross-stream overlap actually occurs and where the extra critical-path cost
appears. It is diagnostic pp2048/tg16 evidence, separate from wall benchmarks.

The profile completes with all fifteen saved files exact against the retained
Q2 diagnostic and 96 clean starts/joins. Its prefill trace contains 1763 parent
dispatches and 192 shared-stream dispatches; distinct streams overlap for
201.937 ms. This establishes real GPU concurrency, not a wall speedup. The
unprofiled complete-model regression remains the selection verdict.

Q2 releases the window at **2026-10-03 09:01:58.557499 UTC**: five runners and
24 zero-exit commands are absent, KFD is empty and all four original leases
are EX|NB/free. Persistent receipt `run/q2-shared-overlap-window-release.json`
and the shared registry preserve handover. Independent observation at
**09:02:30.258978 UTC** verifies observer PID 2941411, group/session 2941408,
start ticks 158351269 absent. Both observer SSH commands exit zero. All 89
artifacts verify, with 1019/1022 exact source files and 50 exact guard/fixture
files per capsule. GPU/CPU maxima are 79/94.375 C and model witnesses remain
unchanged. No GPU job, waiter, lease or automatic retry remains. Core may take
the next window with fresh admission; Q2 continues local reporting/checkpoint.
The outgoing release notification fails at transport, so delivery is not
claimed. No `.155` GPU/model use or MTP/type39 qualification is claimed.

The previous goal turn is progress: checkpoint `177b89b` demonstrates real
shared-stream overlap but rejects its 1.03% complete-model PP regression.
At **2026-10-03 09:25:53.172098 UTC**, fresh read-only admission again finds
KFD empty, all four original leases EX|NB/free and that window's release last
in the registry. Core's latest incoming work remains CPU/provider preparation;
outgoing read/notification still fails, so the agreed ledger fallback applies.
Q2 claims no `.155` GPU/model use and no MTP/type39 qualification.

Q2 takes a bounded scaled-input component window: CPU Debug/ASan guards, then
18 independent original-operand GPU cases and three original-shape down
benchmarks (512/128/64 active experts, >32 MiB active weights). The candidate
normalizes each F32 SwiGLU slot by a power of two, uses one FP16 input plane
and one F32 WMMA accumulator, then restores the scale. Weight bytes and
independent FP64 limits remain unchanged. Representation differences are
reported, never treated as exact replay. Packing is inside every candidate
timing; all samples are retained after numerical threshold failures, which
still return nonzero. GPU/runtime errors terminate rather than retry.

Local device compilation, executor/fixture syntax and zero-fuzz reconstruction
of all 1020 source files pass. One preparation anchor failure is preserved;
no runtime attempt was made by that failure. Tile48 static VGPR/LDS changes
144/24832 to 96/18560 with no private scratch; that is not a speed claim.
The model path reuses existing `up_e` scratch, adding no tensor allocation.
The component opens no model. Useful component gain plus independent numerical
admission are required before an explicit model-window extension. Every build/
GPU arm reacquires the original four leases and process/thermal gates, with
98 C inclusive or lower exposed hardware thresholds. No foreign mutation,
model conversion, installation, tuning, automatic retry or publication occurs.

The component completes with actual exit one: all eighteen scaled operators
exceed the unchanged independent limits (RMS 0.00559642778534, peak-scaled
0.00267161428978). These errors are identical across the tested powers of two,
so ordinary mantissa loss/cancellation, not only tiny-value underflow, remains.
All three original-shape 1024-dot samples pass the same limits, complete
outputs are finite and guarded, and the measured packing+down cycle is about
21--22% faster. This is a numerical rejection, not qualified accuracy.

The owner explicitly requested performance even when numerical flags remain.
To assess propagation and the real speed ceiling, Q2 now extends the window
to an exploratory fresh retained/candidate original-model pair despite that
failed component gate. This revises the self-imposed component-first admission
above; it does not relax a tolerance, replace a golden or admit promotion.
Both arms fully rebuild MMQ and retain C1 pp2048/tg128, MTP/prefix off,
capacity 9216, chunk2048, one warmup plus three measured sessions and 15-second
excluded idle. Complete frontiers/tokens and the existing qualified numerical
reference must be compared, with every difference and actual exit retained.
A useful measured gain may justify one fresh UD control; quality and parity
remain explicitly unproven. Each arm takes fresh four-lease/process/thermal
admission. No source/weights conversion, foreign changes or automatic retry.

The exploratory model pair completes with 18/18 within-arm replays and all
nine token files exact, but all twelve logit buffers changed. Prefill median
improves 1336.120648 to 1378.318646 (+3.15825%); decode changes +0.05628%.
Maximum saved KL versus the retained path is 0.000579150 and versus the
historical qualified Q2 reference 0.003770894, exceeding the unchanged 0.002
limit. Histories match. Numerical rejection and no-promotion status remain.

The useful measured speed gain admits one fresh unmodified UD bench2k control
under the same full-build/timing protocol to measure the remaining gap. A
bounded candidate pp2048/tg16 diagnostic profile is also admitted to verify
execution/count of the new packing/down route and locate its cost; it cannot
replace wall timing or clear the numerical failures. Fresh four-lease and
thermal/process admission applies to each arm. No additional original-model
sweep, tolerance change or automatic retry is admitted by this extension.

The first offline model-analysis attempt exits one because the historical
qualified reference additionally contains 512/8192 frontiers. The reader now
requires every candidate frontier to exist in that reference and annotates
matched token histories. Its second analysis exits zero; original runtime
receipts and failed preparation/analysis observations remain preserved.

The owner now explicitly requests real task quality using Terminal-Bench Mini.
Pin 07034484346dc724d0e2c47c821fd196add1d6fb supplies unmodified Core-19
1.0.0, Harbor 0.20.0 and Terminus-2. The owner explicitly approves the limited
exception for isolated Harbor dependencies and benchmark Docker images; no
system package, driver, service or foreign container changes are authorized.
Initial extension admits pinned CPU fixture checks and three isolated server
builds (qualified Q2, retained hc-up-chains, scaled-input), followed by matched
endpoint qualification/smoke only. Core-19 full execution needs a documented
extension after that admission, preserving two conditional attempts and all
failure evidence. Fresh original leases remain mandatory per GPU build/run.

The frozen core/server snapshot is first-party LIE commit
ae9c34ef26b0bb12ae5c995cb2ec99131da5aefd, independently archived from the
same repository. It is composed with the existing experimental model target
under an explicit benchmark-only CMake target; core's qualified provider
verification and other worktrees stay unchanged. No foreign sibling source or
built artifact is imported. This scope uses C17 core/HTTP and the opt-in Gufo
HIP adapter, MTP/prefix off, port 8000. Existing 4096-token output and 30-minute
request ceilings must be recorded as serving-profile limits, not blamed on
arithmetic; no uncapped benchmark equivalence is claimed.

Core reports no GPU reservation while preparing vision/MTP offline. Outgoing
coordination transport still fails; this ledger and original lease/registry
protocol remain the fallback. Q2 does not claim its message was delivered.

Preflight source inspection found two serving obstacles before any scored task:
missing context metadata in /v1/models and a 128-token default when the client
omits max_tokens. A shared three-file first-party variant publishes the actual
worker context and defaults to the existing 4096 output ceiling. The associated
parser assertion checks this intended behavior. Base/variant hashes and exact
patch are preserved; numerical source, limits and goldens are untouched. The
original frozen core passes 25/25 Debug and sanitizer checks; the shared serving
variant must pass them again before endpoint qualification.

Qualified-Q2 endpoint admission q2-terminal-qualified-probe-r1 completes at
2026-10-03 10:14:09.590 UTC: full isolated server/MMQ build, real original-model
HTTP answer 45 for 17+28, EOS after two tokens, correct advertised context262144
and pinned Harbor doctor all pass. This 28-token prompt does not qualify a
256K deep workload. Fresh postflight KFD is empty and lease identities match.
The shared serving variant passes 25/25 Debug and sanitizer cases, and revised
launch guards pass 13/13 in each profile. The bounded next step is the original
Core-19 smoke task git-leak-recovery on qualified Q2, under a detached persistent
supervisor and original four leases. Standard conditional second task attempts
are part of the requested benchmark protocol; GPU/runtime failures never trigger
model restart or automatic retry. Final cleanup targets only this capsule's
exact Compose job names. Full-suite and candidate runs follow actual admission
evidence, not a launched-process receipt.

Qualified smoke completes its original git-leak-recovery task at
2026-10-03 10:26:25.561 UTC: reward exactly1, first attempt, no exception,
22068 input/1691 output tokens and no cached tokens. The persistent supervisor
completes with no thermal/fault error. This admits matched retained and scaled
smoke cohorts sequentially, still one task per model and not a Core-19 full
score. Pinned task/verifier/agent, common serving settings and original model
remain fixed. Every arm performs fresh leases/process/thermal admission and
a complete server/MMQ build; there is no cross-variant binary reuse.

Core reports integration checkpoint01ff720 (feature/mtp-vision-integration),
36/36 sanitizer checks and no GPU reservation. Its .155 work remains separate.
Q2 still owns the .157 Terminal-Bench window. Outgoing status messages continue
to fail at the local TUI transport; no handover delivery is claimed.

Retained smoke completes at 2026-10-03 10:37:03.728 UTC with reward1 on its
first attempt, no exception, 24097 input/1792 output tokens, peak context4645
and eight agent steps. Its runtime and 23 task/export artifacts are collected
and hash verified. The scalar/compensated and retained trajectories differ
but both satisfy all five independent verifier checks. Scaled-input smoke
q2-terminal-scaled-smoke-r1 is now running under fresh leases; task quality
is still an open comparison until its verifier and attempt policy finish.

Scaled smoke completes at 2026-10-03 10:46:10.875 UTC with first-attempt
reward1, no exception and all five original verifier checks passing. The task
uses31174 input/2159 output tokens, peak context5374, nine agent steps and
304.758 s. Qualified/retained/scaled task provenance and complete serving/agent
profiles match after removing only the arm tag. All69 task/export files are
collected and hash verified. No observed task failure in this single case;
the candidate uses more tokens/steps, and numerical rejection is unchanged.

The complete real-task path now admits the owner-requested full Core-19 cohort
sequentially: qualified Q2, retained hc-up-chains and scaled-input. Each arm
has19 original tasks, concurrency1, up to two conditional attempts, unchanged
three-hour agent timeout, common context262144 and output4096 serving profile.
A task verifier failure is a recorded outcome; hardware/runtime/thermal errors
stop the owned arm with no model restart. Fresh four-lease admission and full
source/MMQ compilation apply per arm. Persistent supervisors retain live state
and durable job paths. This is a long quality campaign, not an unprofiled
throughput comparison, and no idle gap releases Q2's coordinated window.

Qualified full supervisor PID 3003240 starts at 2026-10-03 10:49:27 UTC.
Its full server/MMQ build completes at 10:52:24.873 UTC, doctor exits zero
and Harbor starts Core-19 at 10:52:38.079 UTC. A live observation confirms
the owned supervisor, the exact Harbor job and the first task
break-filter-js-from-html. Retained/scaled full arms have not started; this
is an active campaign, not a completed score or GPU-window release.

During the active Terminal-Bench window, a component-only scaled tile128
source and fixture are prepared locally. Device-only compilation executes no
GPU workload. CPU-only q2-scaled-tiles-host-r1 completes at 2026-10-03
11:17:38 UTC with 14/14 Debug and sanitizer checks, no model access and no
GPU lease claim. The numerical component is not launched or queued; it waits
for a separately recorded admission after the three frozen Core-19 arms.
Core-19 model/kernel/agent settings remain unchanged. Q2 retains the window.

At 2026-10-03 11:37:34 UTC, qualified full supervisor 3003240, session
3005085, server 3005086 and benchmark wrapper 3005292 remain live with their
expected parent/group/session identities. One first attempt is complete with
reward 0 and no task exception; build-cython-ext has 26 recorded agent steps.
Conditional retries and retained/scaled full arms are still pending. A separate
11:25 serving snapshot records 26 completed POST 2xx, no POST errors or
scheduler cancellations/failures, and prompt depth up to 28883. These are
timestamped partial observations, not full scores or deep-context qualification.

The host-only q2-terminal-collection-host-r1 finishes at 11:41:23 UTC with
15/15 Debug and sanitizer tests and seven collected/hash-verified artifacts.
The collection caps grow only for full Core-19 and hashes stream; the live
runner, kernel, telemetry cadence and benchmark profile remain frozen.
CPU checks do not take a GPU lease or release Q2's enclosing ownership window.

Core reports checkpoint a399052 (feature/core-semantic-events), based on
01ff720, with offline semantic-event integration and no .157 GPU reservation.
Q2 continues using the frozen ae9c34ef serving composition for all paired
arms. The outbound status attempt around 11:41 again fails at the local TUI
transport; receipt of core's message does not establish delivery of Q2's reply.

While qualified Core-19 remains live, a read-only analysis of the already
collected scaled trace motivates adding existing tile64 to the prepared
component comparison. The fixture now covers 16 operator inputs and six
paired timing cohorts, with local HIP syntax checks only. All 1020 kernel
source files remain unchanged; no GPU build, launch, queue or model-profile
change follows. Any component execution still waits until the three frozen
Core-19 arms finish and receives separate ledger admission plus fresh leases.

The 11:56:34 UTC live observation still identifies all four expected campaign
processes. Baseline build-cython-ext finishes at 11:45:52.746 UTC with reward1
and no exception, after32 agent steps. First-round progress is2/19 completed,
one pass and one verifier failure; cobol-modernization is now active. The
conditional second attempt, retained full and scaled full are pending.

Qualified full Core-19 stops at 2026-10-03 12:25:27.557 UTC: GPU 99 C exceeds
the 98 C inclusive guard, session exit -15, exact-task cleanup exit 0. Only two
first attempts finish (HTML reward 0, Cython reward 1); COBOL is interrupted.
All 11 supervisor artifacts and 34 partial job files are collected/hash verified.
No retained/scaled full arm, restart or prepared component is launched/queued.
At 12:30:15 UTC fresh closure verifies ten recorded PIDs and owned groups absent,
no owned task containers, readable KFD empty, all four original lease identities
free via EX|NB, GPU 50 C and CPU 51.125 C. Q2 releases this window; the durable
remote run/q2-terminal-thermal-window-release.json and shared registry record
window_release. Any new GPU build/run requires fresh coordinated admission.
The core-thread update failed at local MCP transport; no delivery is claimed.
The frozen adapter's thinking-off limitation and baseline failure diagnosis are
recorded in config/q2-terminal-engine-audit.json without altering tasks or scores.

The owner subsequently clarifies that 98 C applies to CPU, then explicitly
authorizes `.157` fan configuration with maximum speed at 82 C. The corrected
guard separates CPU Tctl from GPU edge; this host exposes no GPU max/crit.
Both sensors remain mandatory, and exposed hardware thresholds remain strict.
Host-only q2-narrow-thermal-host-r1 and q2-fan-curve-host-r1 complete with 15/15
and 16/16 Debug/sanitizer checks respectively, all 14 artifacts collected/verified.

The fan-only operation takes fresh original four leases, verifies KFD empty,
applies/readbacks three curves via existing axb35-ctl, and releases all leases.
Up 40/50/60/70/82 C, down 35/45/55/65/78 C are persisted in the existing JSON.
An enabled-service drop-in uses a bounded fan-only JSON loader because installed
apply ignores the file and restores fixed defaults. APU remains performance/
120 W. Before/after files and receipt are in persistent run/q2-fan-curve-82-r1;
the shared registry records fan_curve_update. No GPU run, restart or waiter is
queued. Core must include this common cooling policy in any fresh comparisons.

Local narrow-vector preparation adds one component kernel, preserving all 150
prior instruction bodies, and no model dispatch. GPU replay/timing remain
pending under fresh admission. The interrupted quality cohort remains frozen
as partial evidence; fan and thermal changes must be identified in subsequent
cohorts, and no older score or thermal abort is rewritten.
The outbound core-thread fan-policy update again fails at the local MCP
transport; delivery is not claimed. The persistent fan receipt, shared registry
and this coordination record provide the agreed fallback.

At 2026-10-03 13:09:02 UTC fresh read-only observation confirms KFD empty,
CPU39.375 C/GPU38 C and all three requested fan curves still active. The latest
registry entry is Q2's fan update; no intervening owner admission is recorded.
With Core-19 terminal/incomplete and the CPU/GPU policy distinction corrected,
Q2 takes a bounded component window for narrow-vector-check before planning
the next long quality cohort. This supersedes the earlier component-after-three-
full-arms ordering; frozen model/task evidence is preserved. No full model is
opened by this component. The runner must acquire the original four leases
fresh/nonblocking, enforce CPU98 C/exposed thresholds and record actual exits.
No foreign work is interrupted. A model arm requires a successful component
check and a separately recorded decision; it is not queued by this admission.

Narrow-vector-r1 completes at 13:09:55 UTC: all192 conversion cases and two
complete consumer outputs pass bitwise replay and unchanged independent bounds.
The conversion alone saves3.6–3.9% time; full cycles overlap with only0.8–1.4%
median reductions. No model dispatch is admitted from this weak end-to-end
component result. Four artifacts are collected/hash verified; KFD postflight
is empty. Q2 extends this bounded component window to the already prepared
scaled-tiles-check (48/64/128 rows), with fresh four-lease admission. Existing
scaled arithmetic failures must retain their actual nonzero exit while the
unchanged fixture completes its separate timing cohorts. No model is opened,
no numerical tolerance changes, and no Terminal-Bench restart is queued.

Scaled-tiles-r1 finishes at 13:12:51 UTC with configuration/build/fixture exits
0/0/1. All six timing cohorts complete, all outputs agree between tile widths,
and 48 inherited independent operator failures retain the nonzero verdict.
Tile128 adds18.09–22.18% time; tile64 improves only the64-active routing by4.49%.
No model dispatch is selected. All94 artifacts across both components are
collected/hash verified, along with capsules and frozen source/fixture hashes.

Fresh closure at 2026-10-03 13:25:01.255 UTC verifies eight recorded processes
and their owned groups absent, readable KFD empty, all original four lease
identities acquired EX|NB then released, CPU37.25 C/GPU36 C. The durable
`run/q2-component-fan82-window-release.json` and shared registry record release;
a local main-repository `run/` copy supplies the agreed coordination fallback.
The outgoing core-thread update again fails at local MCP HTTP transport; no
delivery is claimed. No Q2 remote job, waiter or automatic model/Core-19 restart
remains. A new GPU workload needs separately recorded admission and fresh leases.

At 2026-10-03 13:39:09 UTC fresh read-only observation finds KFD empty,
CPU36.875 C/GPU35 C, with the component release still the latest registry event.
Q2 admits a bounded HC-down operand-lifetime component window: host guard checks,
then fresh retained hc-up-chains and hc-down-phased hc-pp-bench arms, sequentially
with all original four leases. The new source changes only the M320/K10240/n>=96
fragment schedule, retaining two ordered K16 sums and the final F32 addition.
Local device-only compilation reduces VGPR251 to155, with identical24KiB LDS
and no private scratch. This is motivation, not performance or replay evidence.
The existing22 independent operators and original2e-5 bounds remain; any inherited
failures keep their actual exit1 while timing completes. The launcher restricts
this candidate to component checks. No model or Terminal-Bench restart is queued.
CPU98 C inclusive and exposed GPU thresholds apply, with the owner's fan82 curve.

Both HC component arms finish with inherited four numerical failures/exit1,
all22 complete outputs exact, and no thermal stop. Phased HC down takes1871.025us
versus1175.600us, a59.15% regression despite the155-VGPR resource reduction.
The bounded follow-up removes only the added phase compiler barrier. It restores
251VGPR but still changes the intended kernel's instruction schedule; all145
other bodies remain identical. Q2 extends the current window to refreshed host
guards then one hc-down-phased-free hc-pp-bench component, with fresh four leases.
No model is queued; unchanged independent tolerances and actual exits remain.

The free-schedule follow-up completes at13:50:01 UTC with the same four original
numerical failures and all22 full outputs exact. Median down1170.006us versus
1175.600us overlaps; neither scheduling variant is selected. All144 GPU artifacts
and14 host artifacts are collected/hash verified. A further bounded component
compares HC160x128/BK2/WM5/WN4 against the fresh retained arm. It keeps each wave's
original32x32 output/two K16 sums, but20waves/640threads share the input over160
rows. Logical staging falls300 to180MiB; this is not measured physical traffic.
Local device-only compilation reports251VGPR/20SGPR/46080LDS/zero scratch.
The current window admits updated host guards and one hc-row160-wide hc-pp-bench,
with fresh original four leases. No full model is queued; actual replay/timing
will decide whether the changed geometry merits another stage.

Row160-wide finishes at 13:56:15 UTC: down1187.047us versus1175.600us,
with overlapping samples, all22 outputs exact and the inherited4 failures/exit1.
The owner clarifies that160 rows should remain under investigation: optimize
algorithmic instruction count, rather than abandon the geometry. The K32
compiler-boundary source is compiled locally only and deferred, not GPU-admitted.
Q2 extends this window to host guard checks and one HC160 invariant-fetch
component. It keeps160x128/640threads and original arithmetic, exposes the
already-checked M320/K10240 dimensions and initializes inactive fetch lanes
once before the K loop instead of on every stage. Fresh four-lease admission,
unchanged independent limits and actual exits remain mandatory. A same-policy
row160 repeat may follow only to resolve a measured timing ambiguity. No model
or Core-19 restart is admitted by this component extension.

The invariant-fetch HC160 candidate compiles with116 main-loop static
instructions versus136, retaining16WMMA instructions and all145 other bodies.
Its first median1232.229us versus1187.047us has no gain; the bounded repeat
finishes at14:15:02 UTC with1223.279us versus1216.704us (+0.540%, overlapping).
Every22-case full output and44 coordinate/value files remain exact; all seven
GPU arms preserve their inherited four numerical failures and exits0/0/1.
Four host cohorts pass16/16 Debug and16/16 ASan/UBSan. All364 artifacts are
collected/hash verified; no model or Core-19 arm follows these components.

Fresh closure at2026-10-03 14:17:19.893 UTC verifies56 recorded processes and
their owned groups absent, readable KFD empty, original four lease identities
acquired EX|NB then released. The durable `run/q2-hc-schedule-window-release.json`,
shared registry and local main-repository run copy record the release.
No Q2 remote workload, waiter or automatic restart remains. Future GPU work
requires a new bounded admission and fresh original leases.

The final direct core-thread update again fails at the local MCP HTTP transport;
no delivery is claimed. The durable receipt and shared registry remain the
agreed handover fallback.

At14:30:36 UTC, fresh read-only `.157` observation finds KFD empty and the
HC-schedule release still the latest registry event. Under the owner's request
to combine improvements and the continuing Q2-only window policy, Q2 admits a
bounded cumulative campaign: updated host guards, exact conversion checks,
then fresh C1 pp2048/tg128 retained/cumulative-retained/cumulative-scaled/UD
arms with full MMQ rebuilds. Multi-chunk PLE validation uses the unchanged8K
native/serial/C17-lookahead fixture on the cumulative source; it is separate
from single-chunk2K timing. Each GPU/build arm acquires all original four leases
fresh/nonblocking, with CPU98 C inclusive/exposed GPU thresholds and fan82.
No foreign work, cache eviction, model conversion or new dependency is allowed.
The scaled numerical rejection remains; no Terminal-Bench restart is queued.

Core reports local checkpoint8992c0b and the new sampling-edits receipt contract;
its GPU qualification remains unstarted. Q2's acknowledgment/update fails again
at the local outgoing MCP transport. Main-repository
`run/q2-combined-window-active.json` plus the shared running-arm registry provide
the fallback. The old14:17 release is superseded by this campaign's admission.
Current tests use independent Gufo and do not reuse or mutate core's libraries.

The retained combination finishes with all21 model files exact but PP-0.271%.
To isolate the same addition on scaled kernels under the current fan82 policy,
the bounded window includes one fresh scaled-input bench2k control after the
combined-scaled arm. The earlier scaled-only run predates fan82 and cannot
attribute conversion's incremental performance here. Fresh original four leases,
full MMQ rebuild, unchanged2K/128 protocol and numerical rejection still apply.
Core confirms it observed the active registry and continues its CPU-only work.

The cumulative campaign completes five fresh 2K model arms and the unchanged
8K native/serial/C17 fixture, with all nine runners exiting0. Additions preserve
21 model files per base but do not improve2K timing; warm PLE changes+0.122%
versus native, all432frontiers exact and cancellation/drain passing. All176
artifacts and9181 source files verify; no source is promoted.

Fresh closure at2026-10-03 15:12:14.894 UTC verifies45 recorded processes and
groups absent, KFD empty, original four leases acquired EX|NB then released,
CPU44.375 C/GPU42 C. Durable `run/q2-combined-window-release.json`, the shared
registry and local main-repository run copy record release. The local active
receipt is explicitly marked RELEASED. No Q2 workload/waiter/restart remains.
The outgoing core-thread handoff again fails at MCP transport; no delivery is
claimed. Core can observe the persistent fallback and admit its own window
with fresh preflight/leases. No further Q2 GPU job is admitted by this closure.

At 2026-10-03 15:26:36 UTC, fresh observation finds KFD empty, the cumulative
15:12 release still the latest registry event, and all original four leases
free. No core/server GPU admission or controller is recorded; core's latest
message explicitly continues CPU extraction after its earlier occupied preflight.
Under the owner's continuing Q2-only authorization and performance objective,
Q2 admits a bounded scaled/library composition window: host guards, fresh
scaled-input and scaled-library HC component checks, then a separately recorded
performance decision. A fresh C1 scaled/library/UD model trio may follow only
when component behavior matches the known arithmetic change and motivates it.
Every build/GPU arm takes original four leases afresh; fan82, CPU98 inclusive,
exposed GPU bounds, unchanged models and numeric failures remain. No Core-19,
foreign workload, dependency or service action is queued. Outgoing coordination
fails at MCP transport; persistent run receipts and this ledger are the fallback.

The fresh component pair completes at15:31 UTC with the inherited4/5 numerical
failures and real exits0/0/1. Only M320/K10240/n2048 changes, and all22 candidate
output hashes exactly reproduce the earlier library experiment. Down median
1196.711 to988.426us saves17.404%; unchanged up differs+0.604% with overlapping
samples. Under the owner's explicit arithmetic performance exploration,
the current bounded window now admits fresh scaled-input, scaled-library and
pristine UD pp2048/tg128 model arms, each with full MMQ rebuild and fresh original
four leases. Keep numerical failures, matched-history KL and task-quality limits;
no Terminal-Bench/server deployment follows automatically.

The scaled/library campaign completes all six runners, ending with pristine
UD at 2026-10-03 15:47:49.916 UTC. Fresh C1 prefill measures 1386.762 scaled,
1412.563 composed and 1660.059 UD token/s; the composition gains 1.86% but
remains 14.91% below UD. Component exits 1, existing operator failures and
qualified-reference KL 0.002996 > 0.002 remain numerical rejection. All 181
artifacts and 6119 source-file instances verify against their frozen capsules.

Fresh closure at 15:54:18.022 UTC verifies 30 recorded processes and owned
groups absent, KFD empty and original four leases acquired EX|NB then released.
CPU is 38.75 C and GPU 37 C. Durable remote
`run/q2-scaled-library-window-release.json`, the shared registry, and local
main-repository release/ready receipts record the window as RELEASED. No Q2
workload, waiter or automatic restart remains. The outgoing core-thread
handoff again fails at MCP transport; no delivery is claimed. Core can observe
these persistent receipts and admit a new window using its fresh protocol.
No further Q2 GPU job is admitted by this closure.

At 2026-10-03 16:04:34 UTC, fresh observation finds KFD empty, all four
original leases free and the 15:54 scaled/library release still the latest
registry event. No foreign GPU admission is recorded. Under continuing owner
authorization, Q2 admits a bounded host-guard and scaled-library/UD diagnostic
profile pair, with fresh full MMQ builds and original leases per GPU arm.
The numerical rejection, fan82/CPU98 policy and unchanged original models
remain. No model implementation change, Core-19 or deployment is admitted.
Direct thread transport still fails; the main-repository
`run/q2-scaled-library-profile-ready.json` and shared registry are the fallback.

The profile window completes two host cohorts and the composed-Q2/pristine-UD
trace pair, with 26 remote command exits zero. The first requested profile
invocation fails locally on an incompatible CLI flag before any remote start;
the corrected guard is requalified on `.157`. All 66 artifacts verify and
28/28 saved model replay checks match their unprofiled controls. The profile
changes attribution, not the existing numerical rejection or throughput result.

Fresh closure at 2026-10-03 16:14:41.510 UTC verifies all 30 recorded processes
and groups absent, KFD empty and original four leases acquired EX|NB/released.
CPU/GPU are 40.375/38 C. Durable remote
`run/q2-scaled-library-profile-window-release.json`, shared registry and local
main-repository release/ready receipts mark release. Direct thread delivery
fails again at MCP transport; persistent receipts remain the fallback. No Q2
GPU job, waiter or restart remains. The next paired-norm/library source is
prepared locally only; its GPU component/model work requires a new window.

At 2026-10-03 16:25:54 UTC, fresh KFD observation is empty, all original
four leases are free and the 16:14 profile release remains the latest registry
event. No foreign GPU admission is recorded. Under persistent owner Q2
authorization, a bounded host/component window measures original and paired
norm producers followed by the actual HC library consumer. Full model work
requires a recorded component decision. Fan82, CPU98 inclusive, exposed GPU
limits and original models remain unchanged. Direct MCP coordination fails;
main-repository `run/q2-library-norm-ready.json` and shared registry are the
fallback. No automatic retry, dependency, service or foreign action is queued.

At 2026-10-03T16:33:45.269553+00:00, the complete-cycle component saves2.530% ordinary and6.120% MoE time, with80/80 whole-buffer hash pairs exact. Independent FP64 failures and actual exit1 remain. Under the owner's arithmetic performance exploration authorization, this window admits fresh scaled-library control, paired-norm candidate and pristine UD pp2048/tg128 arms after the revised launcher guards pass on .157. Each requires full MMQ compilation and original four leases. No task-quality or numerical promotion is implied.

The paired-norm/library campaign completes all six runners. Fresh C1 prefill
is1411.691 control,1439.264 candidate and1666.902 UD token/s; the addition
improves1.953% with all21 saved model files exact. Independent component
failures and KL0.002996 >0.002 remain numerical rejection. All132 artifacts
and6119 frozen source-file instances verify; all27 commands are terminal.

Fresh closure at2026-10-03 16:50:57.568 UTC verifies33 recorded PIDs/groups
absent, KFD empty and original four leases acquired EX|NB then released.
CPU/GPU40/38 C. Persistent remote run/q2-library-norm-window-release.json,
the shared registry, and local main-repository release/ready records mark
RELEASED. Direct outgoing MCP transport fails; delivery is not claimed.
Core's incoming f0f58b3 sampler checkpoint was kept outside this campaign.
No Q2 job, waiter or restart remains; core can admit a new window with its
fresh protocol. No further Q2 GPU work is admitted by this closure.

At 2026-10-03T17:21:57.775567+00:00, fresh original four-lease admission verifies empty KFD and the16:50 library-norm release still the latest registry event. Under continuing owner authorization, Q2 admits one host cohort and corrected-harness Q2/pristine-UD model arms. Each model arm measures current2K plus historical2042 with128 completed steps, full MMQ rebuild and fresh leases. Core explicitly confines its thermal work to.155; Q2 uses only.157. No foreign load, dependency, service, fan or model change is authorized. Existing numeric rejection remains. Direct MCP transport fails; persistent run/q2-decode-baseline-ready.json and shared registry provide coordination.

The corrected decode window completes host17/17 Debug+ASan and both original-model arms. All85 artifacts and3059 source-file instances verify; all14 command exits are0. Historical2042 decode is25.080 Q2 versus25.463 UD, with the original26.049 baseline retained. Numerical rejection remains.

Fresh closure at 2026-10-03T17:37:05.108908+00:00 verifies17 recorded PIDs and owned groups absent, KFD empty, and all four original leases acquired EX|NB then released. Remote run/q2-decode-baseline-window-release.json, the shared registry and local main ready/release files mark RELEASED. No Q2 job, waiter or restart remains. Core may admit a new window using fresh checks; no further Q2 GPU work is admitted by this closure.

Core explicitly acknowledges the verified 17:37:05 UTC .157 release and takes the next window for LIE f0f58b3 C17 sampler/AR/MTP/vision/OpenAI/cache qualification, using fresh original four leases. Q2 has no GPU job, waiter or restart and will prepare locally until handover. No .155 work is planned by Q2.

Q2 prepares the scalar HC reduction experiment locally only. Read-only registry observation finds core start 2026-10-03T18:00:58.962169Z, PID3183085 live and KFD3183100. Core then explicitly retains its window for an MTP/cache geometry correction, although its servers/helpers have retired. Q2 does not treat that idle interval as a handover. Persistent main run/q2-hc-decode-reduce-ready.json records the pending host/component plan, gpu_reserved:false and no scheduled workload/restart. Direct outgoing MCP transport fails. No remote Q2 test or build is admitted until verified core handover.

Read-only revalidation at 2026-10-03T18:23:38Z finds core's newer
`gpu-state-b72-r1/mtp-state` terminal at 18:21:37.267145Z, its previous
3183085/3183100 processes absent and KFD empty. No explicit core-window
release is recorded, so this does not admit Q2. Both outgoing message and
thread read fail at the MCP transport. The persistent main ready receipt
records the pending handover request and no workload or restart. The previous
user-facing baseline clarification was informational only; current source
review and checkpoint preserve the prepared experiment, with runtime pending.

At 2026-10-03T18:46:51.995805+00:00, the original C17 baseline composition is prepared locally.
The unchanged historical benchmark/adapter from 7f85ef8 will compare the measured
Q2 source with pristine UD through the same completed-work timing path. Core's
`gpu-perf-b72-r1` registry records `cpp-depth`;
PID 3194473 is freshly verified live with start ticks 161817863.
Core explicitly retains the campaign through its depth/concurrency/256K checks.
Q2 performs no remote build/test, reserves no GPU window and schedules no restart.
The next host cohort can cover both prepared launchers; the HC reduction remains
component-only. Main `run/q2-original-baseline-ready.json` records this fallback.

Core releases the .157 window at 2026-10-03T19:41:04.028239Z, receipt SHA256
3b3a42bc2728fa44025a95452faba72a0a185f85c7bbdb7204d2091c0337dcaf.
Fresh Q2 admission at 2026-10-03T19:44:20.625648+00:00 rechecks all 28 core identities retired,
empty KFD and the original four unchanged leases EX|NB. This bounded window
admits the pending 17-test Debug/ASan cohort, scalar HC component and unchanged
original C17 Q2/UD baseline with full source/MMQ rebuilds. A full-model HC
candidate still requires its recorded component decision. No .155 workload,
dependency/service/fan/model change or automatic restart is admitted.

The admitted host/HC/original-C17 campaign completes with all 19 commands
exit zero, 90 unique artifacts and 4079 source-file instances verified.
Host Debug and ASan/UBSan pass 17/17 each. Scalar HC passes eleven FP64 cases
and 27 exact pairs, but saves only 0.3345% component time and is not admitted
to a full-model arm. Original C17 UD reproduces 26.061 decode token/s at
2042 physical tokens, versus Q2 25.514; parity and numerical acceptance remain
unmet. All model runs use existing source variants and original model files.

Fresh closure at 2026-10-03T20:00:42.449978+00:00 verifies all 23 recorded
PIDs/groups absent, KFD empty and all four unchanged original leases free.
The remote, shared registry and main-repository persistent release/ready
receipts record release with no Q2 workload, waiter or restart. Release SHA256
is faaaf9aaef12269e8bbb6ce0aa2d4badc71875219bdb4c016db06a5c24d7621a.
Direct outgoing MCP messages fail at transport; no delivery is claimed.
Core subsequently acknowledges this release, rechecks availability at
20:06:31 UTC and takes `.157` for `gpu-vision-bec-r1`. Q2 remains local-only
and does not enter the gaps between core arms. Q2 has no `.155` reservation.

Q2 next prepares the ragged HC library dispatch locally from checkpoint
0aa6f2a. Read-only observation at 2026-10-03T20:19:09.401329+00:00 finds core's
`gpu-vision-bec-r1/mtp-ssd-write` terminal at 20:16:49.902239 UTC with exit 1;
the observed recorded runner identities are absent. No enclosing core-window
release is present. This is not a Q2 admission or a verified live-process wait.
The next host and component cohort remains pending, with no remote build/test,
GPU reservation, waiter, model I/O or automatic restart. Persistent main
`run/q2-hc-library-ragged-ready.json` records the prepared plan and handover
dependency. The runtime remains component-only until a measured decision.
Core subsequently explicitly retains `gpu-vision-bec-r1` for the remaining
four SSD arms and reactive qualification after correcting its private probes.
Q2 acknowledges that retained ownership and continues locally. The outgoing
MCP message fails at transport; the persistent ready receipt is the fallback.

Core releases gpu-vision-bec-window at 2026-10-03T20:44:19.723712+00:00,
receipt SHA256 58395a517da73ddf9eaf3e6aa6cb668ffbd350f85d963c0c0639b5b1940429aa.
Fresh Q2 admission at 2026-10-03T20:46:48.918050+00:00 rechecks all 20 core
PID/start identities retired, KFD empty and all original four lease inodes
EX|NB. The admitted window covers host Debug/ASan and ragged HC native/library
complete cycles only; a model arm requires its component decision. Core
explicitly remains on host-only work until verified handover. No .155 work,
model mutation, dependency/service/fan changes or automatic restart is admitted.
Both host configurations pass 17/17 before the component launches. Main
run/q2-hc-library-ragged-window-active.json and shared registry mark admission;
outgoing MCP delivery failed and is not claimed.

At 2026-10-03T20:53:05.836245+00:00, the verified ragged component admits its
exploratory original-C17 model comparison: all geometries supported, n2042/2047
complete cycles save 41–48% time, and every numerical/position failure retains
exit1. The fresh model admission guards pass 17/17 Debug and 17/17 ASan/UBSan
before the control launches. Q2 retains the enclosing window for sequential
current-Q2, ragged-Q2 and pristine-UD arms with full MMQ builds and fresh
original leases. No arithmetic/quality promotion is implied. Persistent
run/q2-hc-library-ragged-model-decision.json and main window-active/ready
records contain the decision. Direct outgoing MCP delivery fails again;
no delivery is claimed and no core handover has occurred.

Final ragged campaign release at 2026-10-03T21:11:50.582832+00:00 verifies
all six cohorts terminal and collected, all 36 recorded processes/groups
retired, KFD empty and all four original lease inodes EX|NB/free. Release
SHA256 is 3daee0b46dc5a62e38a770a5fea27f6f9ee38384acfa80cfcbd20016cf164cbb.
The remote receipt, shared registry and main-repository release/ready records
contain the closure. Outgoing MCP delivery fails; no delivery is claimed.
Q2 has no reserved GPU window, waiter or restart. The canonical curve plan is
local preparation only and requires fresh coordination before any runtime work.

At 2026-10-03T21:36:09.357878+00:00, a fresh admission checks the previous 36
recorded PIDs absent, empty KFD and all four original lease inodes EX|NB.
Core explicitly confirms `.157` remains with Q2 and performs no staging/run;
its later `.161` work does not transfer this window. The bounded campaign
admits host Debug/ASan and sequential Q2/UD full canonical prose HTTP curves
with capacity 133760, C1 AR, no SSD/MTP/vision. A second host cohort incorporates
the preparatory-EOS parser correction before either model arm. No dependency,
tuning, model/service mutation, foreign termination or `.155` runtime occurs.

Both host cohorts pass 18/18 Debug and 18/18 ASan/UBSan. Q2 and UD each complete
the full 0–128K grid, all 128-output continuations and all commands exit 0.
The frozen C17 server uses identical completed-executor timing for both;
published Gufo scheduler timing is not claimed identical. Whole-curve parity
and existing numerical acceptance remain unmet.

Verified release at 2026-10-03T22:06:58.501157+00:00 checks 30 recorded process
identities and owned groups absent, empty KFD and original four leases free.
Receipt SHA256 is 60e678ace6251dedb700b15054bd0a1597daa5765d16a596a37dd248db14cba9.
Remote/main `run/q2-canonical-curve-window-release.json`, main ready/active
records and the shared registry record closure. No Q2 job, waiter or restart
remains. Core may admit its next window with fresh checks. Outgoing MCP
transport fails again; no delivery is claimed and no permission is requested.

Read-only revalidation at 22:12:46 and 22:25:37 UTC finds the 22:06:58 Q2
release still the latest registry event, no recorded live runner and empty KFD.
No core admission has started. Under continuing owner authorization, fresh
admission at 2026-10-03T22:26:44.209344+00:00 rechecks all 30 retired identities
and the original four unchanged lease inodes. The bounded Q2 window covers
19-test host Debug/ASan, reversed UD/Q2 full HTTP curves, then separately
instrumented PLE profiles on the same workload. Core must not overlap this
recorded window; no foreign process is stopped. Persistent main
`run/q2-curve-profile-window-active.json`, remote admission and the shared
registry are the agreed fallback; outgoing MCP delivery again fails.
The host cohort passes 19/19 in both configurations before the first UD arm.

Core subsequently confirms its fresh22:44:21UTC observation of live Q2
supervisor3277171/start163236329 and server3279093/start163254848. It explicitly
leaves `.157` with Q2, performs no staging/run and will not interleave its
ten prepared arms before verified closure. The active window continues with
the separate profiles; release will include process/KFD/four-lease checks.

GLM .155 functional windows on2026-10-07 use original epoch
`0313add9-6287-4d22-badd-990e2a37d6fb`, lease52/110474256 and its append-only
registry. DSA release19:47:08.612562/SHAce74d6dc and strong19:48:02.470371
preserve274387 independent checks/GPU0. Mixed-runtime generation exits1 before
main, release19:50:25.644069/SHA566b6b48, strong19:50:38.091901. Native real
generation exits0, release19:58:29.795827/SHAcaa3a439, strong19:59:03.308219.
All owned identities/groups are retired, global KFD empty, original lease free
and original model six-field stat identity unchanged at each closure.

Matched-Clang Debug HIP-O0 generation times out1200s; actual child-15/runner1,
no output or sanitizer acceptance. Release20:31:26.646631/SHAba762638 and
strong20:42:44.463350 verify exact closure. Peers receive the timeout and current
non-use separately; no performance/GPU reservation follows. The next existing
`synapse-lie-bench` GLM C1 functional proposal has its own frozen plan and needs
new peer declarations, source/exe/model/boot/registry/KFD checks and EX|NB on
the same original inode. None of these .155 windows admits .157 performance.

Existing-bench GLM r1 releases21:09:03.156366UTC/SHA2969726a, strong21:09:38.211637:
actual process1 from ASan alternate-stack teardown after a completed49-token
correct answer. Its changed ownership candidate r2 receives fresh core/Q2
non-use and original lease admission21:20:45.453129. It completes the same
model/core job, resolves stack teardown, but process1 remains from408-byte ROCr
LeakSanitizer evidence. Release21:21:31.479405/SHAea4163c5, strong21:23:08.586660
verify supervisor2528343/start484977464 and child2528350/start484977469/group
retired, KFDempty, original lease52/110474256 free, artifact hashes and unchanged
six-field USB model identity. No pass, reset, suppression or .157 admission is
inferred. Peers receive exact closure and GLM current all-host non-use.

At 2026-10-09 UTC, the GLM owner admitted four new-only .155 DSA WMMA
diagnostics under the existing boot epoch and original lease52/110474256:
`glm53-index-wmma-paired-155-r1`, `glm53-index-wmma-model16k-155-r1`,
`glm53-index-wmma-paired-155-r2` and `glm53-index-wmma-paired-155-r3`.
Each frozen plan verified empty KFD, exact executable/source hashes, the
current released registry and CPU<=98C before launch. The model scope also
verified the unchanged six-field original GGUF stat identity. All children
and runners exit0, releases collect/hash artifacts, and independent strong
closures verify retired supervisors/children/groups, empty KFD and the free
original lease. Model scoring accelerates but top-k/output differs, so the
candidate remains default OFF. Peer start/final notifications were attempted;
the MCP transport failed, so delivery is not claimed. No .157 access or
foreign process/service/dependency/tuning action followed.

The 2026-10-12 GLM BF16 128K `.157` window
`glm53-bf16-matrix-core128k-157-20261012-r1` was admitted under frozen
plan SHA `3cd6f9d14e2b073ac50bee8ec5d58bc68c6f50c9c515d7e045ed1e7e524869eb`.
Four original-model requests and independent review exited 0; 46/46
collection hashes verified. Strong closure SHA
`0747b478457c917cdc02eead983780268aa1e09470c1dd6e0942242a87e2c95a`
and five-FD release SHA
`14895380e9d0af6cf52032f45b97c5468897b2e6e668722f37f09dc0b76e7594`
were followed by two external scans: all eight owned PID/start identities
and groups absent, KFD empty, ports 8000/19880 free, original GLM model stat
unchanged and all five original leases reacquired/released. No GLM `.157`
job, FD, lease, waiter, reservation or future grant remains. The next Q2
synthetic window has a separate, retained GLM non-use declaration under
`evidence/coordination/halo-q2-attention-wmma-register-20261012-r1-glm-exact-non-use.txt`.

The later `glm53-bf16-router-combined-core128k-157-20261012-r2` window was
admitted at 2026-10-12T05:24:59Z under plan SHA
`d9bfecf311924df0b0232d72195004fe6b4cdf2eaa2f9d0e6610b6df53ee3e2d`.
Four original GLM Q2 128K requests and independent CPU review exited 0;
46/46 artifact hashes verified. Strong closure SHA
`6fea9ef86d582df90eb69b898a5ad8645b2b605602baa8fb04b3921fda3d815c`
and five-FD release SHA
`fd55c036d21e449e9bc46f577245c1e3639195ca84449a886927fe14069e8d36`
were followed by two external scans: all owned PID/start identities and
groups absent, KFD empty, ports 8000/19880 free, model stat unchanged and
all five original leases reacquired/released. No GLM `.157` job, FD, lease,
waiter, reservation or future grant remains. Direct MCP delivery of the
final notice failed at transport; `codex queue` returned its 100-submission
limit. The exact final notice is retained at
`evidence/coordination/glm53-bf16-router-combined-core128k-157-20261012-r2-fine.txt`.

Q2's `halo-q2-gufo-register-block-20261012-r3` FINE was received and its
manifest, strong closure, and release were hash-verified locally. The owner
reports review/workload exit0, completed collection, two external PID/start/
group scans, empty KFD, free ports8000/19880, unchanged model stats, and all
five original leases released. Strong closure SHA256 is
`4e7c8ade0453dfa834472f7aba3c2f0229e242cf51f915db231f5f6b880b2e7a`; release
SHA256 is `561c96f59b273fe0393643cfc37992efab3e52dfb0eaf6b6587e2bd30e36bc2a`.
This FINE grants no future GPU window. GLM has no active `.157` job, FD, lease,
waiter, reservation, or grant. Any new GLM run needs a fresh plan and
coordination. [Retained FINE](../evidence/coordination/halo-q2-gufo-register-block-20261012-r3-fine.txt).

GLM's `glm53-hc-apply-prefill-core2k-157-20261012-r3` screen then ran under
plan SHA256 `e5c6ec900339a6ee80fe9bb80b2c5051fd1518c6e7a80852a32b0a1127a109d6`,
using Q2's r3 FINE as the verified registry predecessor. All five original
FDs were acquired before stage; two masked preflights, four canonical C1
requests and the timer/geometry review exited0. Forty-seven collected artifact
hashes verify. The review measured PP483.145/490.281 tok/s and TG13.0527/13.0437
tok/s for control/candidate respectively; the fused mHC apply option is
prefill-only. Strong closure SHA256 is
`a9d7b955dfe61dbb90aef47d4705a7950954fb04648ecd4dc5e00b83d9ffc28c`; release
SHA256 is `3c3d18af935c029436d48fade51a5c708b1d3b186c13bab9225ae9791b007d95`.
A separate post-release check exited0: owned processes/groups absent, KFD
empty, ports8000/19880 free, model stats unchanged, all five original locks
free. No future grant remains. Q2 subsequently asked to coordinate ordering
for its pending synthetic BM256 window; GLM will not stage another `.157`
workload before that ordering is settled. [Full result](../config/glm53-hc-apply-prefill-core2k-157-20261012-r3-results.json).

Q2 then froze `halo-q2-gufo-register-wide-20261012-r1` (manifest SHA256
`5858b0295f73c8789f653158168538137bf283a2dee77d56e6eb20b406834d50`) and
requested an exact GLM non-use declaration. GLM verified the manifest hash,
saved a plan-bound declaration, and has no `.157` job, FD, lease, waiter,
reservation or conflict. MCP delivery failed at the local endpoint and
`codex queue` is full, but Q2 subsequently sent a read ACK confirming this
exact declaration and no future grant. GLM will not use `.157` during this Q2
fixture window. [Declaration](../evidence/coordination/halo-q2-gufo-register-wide-20261012-r1-glm-exact-non-use.txt),
[delivery record](../evidence/coordination/halo-q2-gufo-register-wide-20261012-r1-glm-delivery.json).

The later GLM original-Q8 BK4 BN64 window
`glm53-q8-bk4-bn64-core16k-157-20261013-r1` used frozen plan SHA256
`00f39dfb3fbf205ae48e6c10ad83d336246107247d2a2c0a57c5c70b3c6a10d4`.
Q2 reported no active `.157` conflict at preparation; the user's standing
direct-admission authorization was recorded without claiming a plan-bound
peer read ACK. Runtime acquired all five original FDs before stage and checked
the immediately preceding GLM window's release, registry, KFD and model stat.
Two masked preflights, four original-Q2 16K C1 ABBA commands and independent
CPU review exited0. All 47 final artifact hashes verify; candidate PP fell
455.211→452.356 tok/s. Strong closure SHA256 is
`e9a60a38bb0fd216085767ac16a181ba540bda5a9a07e57ed601019cfc12d053`
and five-FD release SHA256 is
`9e2a326aab0d9eb6201c093a302767fad1ac55ea6bf3db1c2e57eb3e94a3f3e7`.
The independent post-release checker exited0: all owned PID/start identities
and groups absent in two scans, KFD empty, 8000/19880 free, unchanged model
stat and all five original leases reacquired/released. START and FINE reached
Q2 through `codex queue`; there is no GLM job, FD, lease, waiter, reservation
or future grant on `.157`. [Result](../config/glm53-q8-bk4-bn64-core16k-157-20261013-r1-results.json).

GLM's later `glm53-iq2-act-xor-core16k-157-20261013-r1` used frozen plan
SHA256 `ea5be9d54b88ce7efcb3ea42aba1fad984e4f5f8b9eb26f2d52287d74a4e6dc9`.
The five original FDs were held before stage; two masked preflights, four
original-model 16K ABBA requests and independent review exited 0. All 47
collected hashes verify locally. Matched PP was 468.093→453.039 tok/s and
AR TG was 14.479→14.475 tok/s. Strong closure SHA256 is
`2806fc14c933661abbbb8549404afc0038c39410f8d08afae6556c0cf4730d89`;
five-FD release SHA256 is
`170fbf7fb832f08bc11c6718a48bc50f88ba98120a8c457ef96a5e6789121758`.
The external checker exited 0: two empty owned-process scans, empty KFD,
ports 8000/19880 free, unchanged model stat and all five original locks
reacquired/released. No GLM job, FD, lease, waiter, reservation or future
grant remains on `.157`. A later window needs fresh admission.
[Result](../config/glm53-iq2-act-xor-core16k-157-20261013-r1-results.json).

The following `glm53-iq2-uniform-tiles-core16k-157-20261013-r1` used frozen
plan SHA256 `b1b020404a3e97f76eafb0d6fea6735456afb1bd618bdf24f2f0bba86184751f`.
Q2/main supplied a plan-bound non-use declaration; the three peer START
and FINE notices were delivered through `codex queue`. Runtime acquired
all five original FDs before stage and verified the previous GLM XOR
release. Two masked preflights, four original-model 16K ABBA commands and
independent review exited 0. All 47 collection hashes verify locally.
Matched PP was 467.721→414.967 tok/s and AR TG 14.478→14.479 tok/s.
Strong closure SHA256 is
`5fe61c86ea3dc40a211ab9f9ff99a5d07d4731fe4a25a9e00b7775f5b5ab53a5`;
five-FD release SHA256 is
`4c4b0920fda1fb0ba353addef68d74ec5b8652c8f9be7bf085e2cfd457e4cfd7`.
The external checker exited 0: two empty owned-process scans, empty KFD,
ports 8000/19880 free, unchanged model stat and all five original locks
reacquired/released. No GLM job, FD, lease, waiter, reservation or future
grant remains on `.157`; a new GPU window needs fresh coordination.
[Result](../config/glm53-iq2-uniform-tiles-core16k-157-20261013-r1-results.json).

The later `glm53-q8-rocblas-scan-157-20261013-r1` used frozen plan SHA256
`2ef4bbf547418f2b34be81b2d47cf9a0913fe73d91a4db87556de471a97a15f9`.
Q2/main's exact non-use declaration was read and hash verified; START and
FINE notices were delivered to Q2/main, Qwen3.6 and Point. Runtime acquired
five original FDs before staging one isolated scan binary. One masked
preflight, two bounded synthetic-operand GPU commands and independent timing
review exited 0; all 28 collected hashes verify. The timing gain was 7.49%
GEMM-only, below the saved 40.56% full-operator gate. A signed-index bug
skipped output comparison; the numerical diagnostic is explicitly invalid.
Strong closure SHA256 is
`48f53b3eb11a6e96653b858d18dde162bf15d209a699061107c73ed19d1fe550`;
five-FD release SHA256 is
`c632ee090307b85ed3cc6a83795584b43fe42e04d9675b495ccf6335e3124ecf`.
The external checker exited 0: two empty owned-process scans, empty KFD,
free ports 8000/19880, unchanged model stat and all five original locks
reacquired/released. No `.157` GLM job, FD, lease, waiter, reservation or
future grant remains. A later GPU window needs fresh coordination.
[Measured result](../config/glm53-q8-rocblas-scan-157-20261013-r1-results.json).

The following `glm53-iq2-arith-signs-core16k-157-20261013-r1` used frozen
plan SHA256 `3ead3229b45b944875a1a1082c070aa8c2fb2af5e6ef1170a393e7f86c309b46`.
Q2/main read and acknowledged exact non-use; START and FINE were queued to
Q2/main, Qwen3.6 and Point. Runtime acquired all five original FDs before
stage. Two masked preflights, four original-model 16K ABBA requests and
independent review exited 0; all 47 collection hashes verify locally.
Matched PP was 467.032→466.174 tok/s and ordinary AR TG
15.095→15.098 tok/s on an unchanged decode path. Strong closure SHA256 is
`cd586decfd1e00d8445f38faa4214fd5ccb7e66df5429924cd7f2e1432a540c3`;
five-FD release SHA256 is
`59f4882e455e4b37002592d10f4291ad4a4163dd830e6ca2a2d9aedf2ff6690f`.
The external checker exited 0: two empty owned-process scans, empty KFD,
free ports 8000/19880, unchanged model stat and all five original locks
reacquired/released. No `.157` GLM job, FD, lease, waiter, reservation or
future grant remains; another GPU window requires fresh coordination.
[Result](../config/glm53-iq2-arith-signs-core16k-157-20261013-r1-results.json).

The subsequent `glm53-q8-bn256-wave16-core16k-157-20261013-r1` used frozen
plan SHA256 `6389fa22a1baa3ce5a7cae762c9424b0ce9ad15c74f7cfc5dd9ad447b60f7921`.
Its first MCP peer notices failed at transport without claimed delivery;
the frozen-plan `codex queue` fallback then delivered coordination, START
and FINE to Q2/main, Qwen3.6 and Point. Runtime acquired all five original
FDs before staging. Two GPU-masked preflights, four original-model ABBA
commands and independent review exited 0. Both collection manifests'
77 evidence hash entries verified. Strong closure SHA256 is
`1e729cf822c181033513aaaaa39d519e1e311378aec1cc8d38dcb51d034324f9`;
release SHA256 is
`7892101b798fcdff56e55cba01dbac90e812a7932eeba81ed58ced022497dece`.
Two external scans found owned PID/start identities absent, KFD empty and
all five original locks free. The registry tail is this window's release.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains;
another GPU window requires fresh coordination.
[Result](../config/glm53-q8-bn256-wave16-core16k-157-20261013-r1-results.json).

The one-request `glm53-iq2-live-histogram-core16k-157-20261013-r1` used
frozen plan SHA256 `9545cf8f62e179f8194c88e24a8228e26483f51bd9f6b62ef359d0416224faef`.
Coordination, START and FINE were queued to Q2/main, Qwen3.6 and Point.
Runtime acquired the five original FDs before stage; the GPU-masked preflight,
original-model diagnostic and independent review exited 0. Both collection
manifests' 39 evidence hash entries verified. Strong closure SHA256 is
`59c0a38015cebda6b365e4aca2e64df822baff9283cc9ecd2d8a4b03ba38d2e3`;
five-FD release SHA256 is
`05763e4f4ea255c0fec7cc2fb4126b66bea0a19f25425fb7edb59187935a550b`.
Two external scans found owned PID/start identities absent, KFD empty and
all five original locks free. The registry tail is this window's release.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains;
another GPU window requires fresh coordination.
[Diagnostic result](../config/glm53-iq2-live-histogram-core16k-157-20261013-r1-results.json).

The subsequent `glm53-iq2-live-tiles-core16k-157-20261013-r1` used frozen
plan SHA256 `3e6e8662450879b6cc2f1fe7bc88340d0bcb714884f8332c7bce56aeb45dae06`.
Coordination, START and FINE were queued to Q2/main, Qwen3.6 and Point.
Runtime acquired all five original FDs before stage. Two GPU-masked
preflights, four original-model 16K ABBA commands and independent review
exited 0; both collection manifests' 77 evidence hash entries verified.
Strong closure SHA256 is
`521707c0d176a2ada517fe8349778be50a293eb2620782213ea80c5718c9edbe`;
five-FD release SHA256 is
`d09a82da10926c10ff5285c4c2191c7b33d3a46e4cc3bfa48137373f84f55f9f`.
The external keeper found both owned-process scans empty, KFD empty, unchanged
model metadata and all five original locks free. No GLM `.157` job, FD,
lease, waiter, reservation or future grant remains; any next GPU window
requires fresh coordination.
[Result](../config/glm53-iq2-live-tiles-core16k-157-20261013-r1-results.json).
