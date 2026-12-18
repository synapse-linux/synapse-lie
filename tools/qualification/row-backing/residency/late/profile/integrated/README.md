<!-- SPDX-License-Identifier: MIT -->
# Q4 prefill selection at 10K on Strix Halo

G01.B, ECO-P0-02/05. Keep the prefill candidate. Its gain survives
both orders in AR and MTP. Evaluate the decode path on a common
continuation before drawing a conclusion about that phase.

## Integrated comparison

On December 17, 2026 the native run used the same
`synapse-lie-bench` built from `d4b7a1403` for all timed and natural
stop cases. Each pair compares the default 8K cutoff with only
`LIE_DIAG_QWEN_Q4_PREFILL_20K=1`. All 10,240 physical prompt tokens
are fresh in five 2,048-token chunks. The C1 text model uses original
Q4_K gate/up and MXFP4 down, YaRN2, 262,273 positions, no prefix
retention, no restore and greedy selection. The MTP predictor is
embedded. A new process handles each sample. There are no warmups.

| Mode | Phase | Default tok/s, median [range] | Extended tok/s, median [range] | Paired changes, a / b |
| --- | --- | --- | --- | --- |
| AR | PP | 1039.65 [998.92, 1080.38] | 1382.43 [1359.06, 1405.81] | +36.05% / +30.12% |
| AR | TG | 28.16 [28.02, 28.30] | 28.26 [28.23, 28.29] | +0.74% / −0.02% |
| MTP | PP | 1075.15 [1075.07, 1075.23] | 1375.69 [1375.42, 1375.95] | +27.99% / +27.92% |
| MTP | TG | 33.92 [33.91, 33.92] | 33.22 [33.19, 33.24] | −2.00% / −2.11% |

PP covers the entire 10K prompt. TG covers 128 generated IDs with
end markers ignored. AR order was ABBA and MTP order BAAB. Two
values per arm show sensitivity to order and leave uncertainty
about other workloads. The phase criterion is improvement in both
orders. These are direct core timers. Summing them excludes setup
and teardown.

At each setting all repeats and the separate diagnostic agree on
all IDs, including AR versus MTP. Across settings the third token
changes from 11 to 1789 and 126 positions differ. The first turn
ends after four tokens on the control. The trial has no turn end
within 128. MTP accepts 57/76 proposals on the control and 52/74
on the trial. Calls rise from 71 to 76 while measured TG time
per call falls from 53.14–53.17 to 50.66–50.74 ms. Total PP plus
TG falls from 13.298–13.299 to 11.292–11.301 seconds. The changed
workload prevents attributing TG differences to a kernel regression.
The [common continuation](../forced/README.md) isolates AR only.

The eight separate natural-stop chat jobs match the independent
10,240-token rendering. Exact recall emits six IDs and structured
arithmetic emits twelve. Both pass across both modes and settings
with identical IDs per task. These two fixtures cannot establish
general quality or dismiss the previously observed loss change.

## Host dispatch evidence

[route.c](route.c) wraps host calls in a separate executable.
The native probe and timed client contain the same 40,613,608-byte
HIP section, including 47 device objects. The measured binary
has no probe. The host counters report successful submissions.
A wide-down count can include both full and tail tiles in one layer.

| Chunk | GDN panel | Deferred HC resume | Wide down |
| --- | ---: | ---: | ---: |
| Each through 8K, all arms | 36 | 47 | 96 |
| 8K to 10K, both defaults | 0 | 0 | 0 |
| 8K to 10K, extended AR | 36 | 47 | 96 |
| 8K to 10K, extended MTP | 0 | 0 | 96 |

The earlier compressed observer stopped at SIGXFSZ. Its first
partial COMGR object matches the first 524,288 bytes of the
1,710,072-byte native HC image. Keep the failure in the replay.
The corrected observer uses native bundles. Gzip is used only for
archival after the observer retires. No throughput comes from a
diagnostic or failed process.

## Separate MTP prefill paths at 10K

The next screen on `170342c0c` keeps the extension on in every
case. The fifth block always takes the wide expert down projection.
The AR reference already includes the GDN input panel and deferred
HC residual. The four MTP settings use the same decoder. The table
reports two full fresh prompts per arm in forward and reverse order.

| Arm | PP tok/s a / b | TG tok/s a / b | PP change vs MTP wide a / b |
| --- | --- | --- | --- |
| AR reference | 1407.39 / 1405.73 | 28.32 / 28.27 | separate control |
| MTP wide | 1378.74 / 1377.42 | 32.48 / 33.20 | baseline |
| MTP wide + GDN | 1386.49 / 1385.39 | 33.15 / 33.13 | +0.563% / +0.579% |
| MTP wide + HC | 1386.03 / 1388.53 | 33.14 / 33.23 | +0.529% / +0.807% |
| MTP wide + both | 1398.86 / 1398.80 | 32.89 / 33.12 | +1.460% / +1.553% |

Set `LIE_DIAG_QWEN_Q4_PREFILL_20K=1` for the wide arm. Add
`LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL=1` for both. With those two
switches set, `LIE_DIAG_QWEN_Q4_LATE_RESIDUAL=0` isolates GDN,
and `LIE_DIAG_QWEN_LATE_GDN_PANEL16=0` isolates HC. Use clean
processes and the recorded settings for these diagnostic controls.

Each probe records 36 GDN, 47 HC and 96 wide submissions per
block through 8K. At 10K the MTP rows have respectively 0/0,
36/0, 0/47 and 36/47 GDN/HC submissions. All retain 96 wide
submissions. All 15 walks including the probes agree on every
generated ID. MTP always accepted 52 of 74 proposals in 76 calls.
The two natural-stop tasks passed in AR, MTP wide and MTP with
both operations. The isolated variants have no separate chat score.

Keep both paths for prefill qualification. Adding GDN after HC
improves PP by 0.926% and 0.740%. Adding HC after GDN improves PP
by 0.892% and 0.968%. TG with both changes by +1.267% and −0.233%
against wide. This provides no consistent decode gain. Two pairs
on one input cannot establish general performance or quality.
The earlier extension changes the third token against the original
8K cutoff. That finding still applies. The default stays unchanged.

The [incremental AR decision test](choices/README.md) isolates the
fifth and sixth prefill blocks. At 12K changing either one alone
changes the next token, even with no speculative decoder.

## Reproduce the offline checks

Use the unified worktree with the retained private evidence, Python
with NumPy and Jinja2, and LLVM readelf. The validation path below
assumes the adjacent roadmap checkout. No GPU is involved.

```bash
r=tools/qualification/row-backing/residency/late/profile
i=$r/integrated
v=../eco-p00-roadmap/docs/development/validation
export PYTHONPATH="$i:$r:$r/experts:tools/qualification/qwen-mtp-confidence${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest discover -s "$i"
python3 -B -m unittest discover -s "$i/shared"
python3 -B "$i/result.py" evidence "$v" > evidence/g01-q4-integrated-10k-20261217-r2/recheck.json
cmp evidence/g01-q4-integrated-10k-20261217-r2/recheck.json "$v/g01-halo-q4-10k-integrated-2026-12-17.json"
stage=evidence/g01-q4-mtp-share-10k-20261217-r1
python3 -B "$i/shared/shared_result.py" evidence "$v" > "$stage/recheck.json"
cmp "$stage/recheck.json" "$v/g01-halo-q4-10k-shared-2026-12-17.json"
```

[The reviewer](integrated_review.py) reconstructs the exact command
vectors and the sole per-arm override. Supply a stage path and model
path to `commands` for inspection. The immutable input is the physical
token file of `g01-q4-profile-routing-20261217-r1`.
[The report](result.py) verifies the sealed inventory and both
retirement scans, reproduces the review, checks the prior failure,
renders and grades the chat fixtures and compares each phase.
The private plan, binaries, outputs, build and closure receipts are
in `evidence/g01-q4-integrated-10k-20261217-r{1,2}/`. The two
frozen windows have ended.

The [shared target screen](shared/screen.py) builds a standalone
reviewer from the pinned integrated protocol. In the unified checkout
the native observer and throughput client both come from `170342c0c`.
The first attempt to compare raw HIP sections to `d4b7a1403` failed.
The [device check](shared/device.py) independently verifies the
47 native images in order. Debug paths, HIP compilation unit identifiers
and symbol tables differ across builds. The allocated instruction,
read-only data and note sections agree, as do the normalized dynamic
symbols. Within the new build the measured and diagnostic clients
have identical HIP sections. Only the diagnostic has submission counters.

The [new replay](shared/shared_result.py) checks the SHA256 link from
the strong receipt to the separate phase details, ownership scans and
artifact inventory. It validates both archived copies and reads the
reviewer from pinned local source. Neither the collected code nor the
model is executed during replay.
