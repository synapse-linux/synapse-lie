<!-- SPDX-License-Identifier: MIT -->
# R466 sustained ordinary-AR cost and HC guard assessment

Four original-Q2 profiles pass: identical R461 binary OFF/ON at8K/254K,
C1/chunk2048/TG128/noMTP,capacity262273/YaRN2,RAM0/liveOFF/SSD0.
All512observed decode steps derive independently from router/MoE counts;
all four128-ID output vectors match the closed native witnesses. Actual
selected HC full images and per-step decode counts/geometry agree.92hashes,
exact unchanged CPU replay and two external retirement scans pass.

These are profiler durations, not new PP/AR throughput measurements. Each
process prefills the full physical prefix; suffix PP2048 results remain R463.

| Depth | Arm | Kernel ms/step | Inside-step gap ms/step | Total traced ms/step | Largest between-step gap us | Largest step ms |
|---:|---|---:|---:|---:|---:|---:|
| 8192 | OFF | 34.022925 | 3.164168 | 37.189894 | 3.400 | 43.644129 |
| 8192 | ON | 33.994443 | 3.164756 | 37.161777 | 3.200 | 43.673404 |
| 260096 | OFF | 37.181813 | 3.517030 | 40.701392 | 2.840 | 59.660797 |
| 260096 | ON | 37.138144 | 3.510099 | 40.650785 | 2.880 | 59.713236 |

Inside-step gaps account for the large majority of uncovered intervals.
Token-to-token gaps are only a few microseconds here. This localizes the
intervals; it does not prove whether their internal cause is command delivery,
host work, dependencies or device scheduling. No API/capture/replay trace was
collected. More CPU threads or a handoff rewrite alone have no established gain.

## Actual kernel-family costs, control

| Family | 8K ms/step | 8K kernel share | 254K ms/step | 254K kernel share |
|---|---:|---:|---:|---:|
| Q8 dense projection | 14.101556 | 41.447% | 14.152905 | 38.064% |
| HC projection and mixing | 6.983315 | 20.525% | 7.047327 | 18.954% |
| routed experts and preparation | 4.642321 | 13.645% | 4.698986 | 12.638% |
| Q8 vocabulary projection | 2.865911 | 8.423% | 2.868924 | 7.716% |
| small dense projection | 1.886301 | 5.544% | 1.901809 | 5.115% |
| GDN PLE recurrent state | 1.206498 | 3.546% | 1.219802 | 3.281% |
| Attention scalar and preparation | 1.031558 | 3.032% | 2.424752 | 6.521% |
| Q8 activation quantization | 0.420378 | 1.236% | 0.427707 | 1.150% |
| expert router | 0.282822 | 0.831% | 0.286971 | 0.772% |
| expert combine and counts | 0.161928 | 0.476% | 0.144741 | 0.389% |
| activation and casts | 0.143982 | 0.423% | 0.138455 | 0.372% |
| Indexer score and mark | 0.135690 | 0.399% | 1.699271 | 4.570% |
| normalization | 0.061923 | 0.182% | 0.068372 | 0.184% |
| Attention row storage and RoPE | 0.048003 | 0.141% | 0.049794 | 0.134% |
| runtime buffer operations | 0.023579 | 0.069% | 0.024581 | 0.066% |
| Attention key/value pooling | 0.019934 | 0.059% | 0.019873 | 0.053% |
| embedding | 0.007225 | 0.021% | 0.007542 | 0.020% |

Dense Q8 and complete HC together are about62% of kernel time at8K; the
vocabulary Q8 head adds about8.4%. Keep fixed-path operand/weight delivery
and original formats as primary AR work. Routed work and the context-dependent
attention/indexer costs remain explicit. These are time shares, not measured
DRAM bytes, a bandwidth ceiling, or a forecast that the2300PP/37AR targets follow.

## HC assessment and limits

OFF/ON decode names, per-step geometry and all outputs remain identical.
At8192, ON minus OFF over128steps is -3.645637ms kernels, +0.046584ms gaps and -3.599053ms span, with exact signed closure.
At260096, ON minus OFF over128steps is -5.589597ms kernels, -0.888154ms gaps and -6.477751ms span, with exact signed closure.

No isolated200ms pause is present in these four traces. This does not identify
the cause of the older R463254K cumulative decode difference. The profiled
small favorable changes do not establish unprofiled AR non-inferiority or
an AR speedup. R463's observed-0.036627% AR, opposing paired signs and every
slow cell remain published unchanged.

The assessment finds no changed ordinary-AR dispatch or repeated adverse
profile signal. Retain the positive R463PP result and advance its prefill-only
normal-delivery work with native fallbacks; do not discard it because it is
small or demand another unchanged full256Kcurve merely to explain one spike.
The selected R420 build remains unchanged until that delivery is built and
qualified. Actual normal delivery is not claimed here. Original-F32 fidelity,
task quality, serving/concurrency and broader targets remain open; MTP stays paused.

## Closure

Main driver0 in677.879s; collection/replay/attribution0. CPU/GPU peaks96.375/85C. Strong `88216f1db0e9b595812219f94ede017bc75f9245ddfeb39d16610dc121974cc3`; release `2c0725f1739a6eeeb95e4ddc164044240fabdae6fd1d6d05fbdeca0800f7aa99` at2026-10-27T16:54:51.620841+00:00.

External owned PID/start/groups and KFD are empty in two scans; boot/model
metadata and exact release registry tail match. Ports were not configured or
checked in this CLI-only scope. Standing leases=[]/owner-waived-five-fds;
no waived lock was operated. No owned GPU work or future ownership grant remains.
The R465 pre-admission inventory failure is preserved, not erased by this pass.

[Phases](SUSTAINED-AR-PROFILE-R466-PHASES.csv),
[all families](SUSTAINED-AR-PROFILE-R466-FAMILIES.csv),
[kernel/geometry rows](SUSTAINED-AR-PROFILE-R466-KERNELS.csv),
[all512steps](SUSTAINED-AR-PROFILE-R466-STEPS.csv).
