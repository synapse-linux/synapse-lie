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
python3 -B "$i/result.py" evidence "$v" > evidence/g01-q4-integrated-10k-20261217-r2/recheck.json
cmp evidence/g01-q4-integrated-10k-20261217-r2/recheck.json "$v/g01-halo-q4-10k-integrated-2026-12-17.json"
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
