<!-- SPDX-License-Identifier: MIT -->
# R456 HC fixed caller surface — complete operator result

The prebuilt synthetic qualifier, frozen independent review, full saved
array CPU replay and external retirement pass. This is the exact native
HC-down/SiLU/F32+F16 operator versus its existing four-pointer entry.
Original F16 inputs, both output chains and graph behavior are preserved.
No model inference, PP/TG result, precision narrowing or default change.

Complete outputs: 120 pairs, including 104 private and 16 native-fallback pairs; 216 FP64 witnesses.
Three actual graphs and three distinct timing operand banks are verified.
Both complete loaded module images match their frozen identities.

| Scope | Native ms/call | Fixed-entry ms/call | Elapsed change | Improving pairs |
|---|---:|---:|---:|---:|
|All 12 measured pairs|0.746886618|0.732856949|-1.878420%|9/12|
|First arm 0|0.757004725|0.727585117|-3.886318%|6/6|
|First arm 1|0.736768510|0.738128782|+0.184627%|3/6|

Two equal warmup rounds remain in the complete timing CSV, followed by
12 alternating measured rounds with 48 complete calls per arm. Negative
elapsed change means faster. No minimum-gain threshold is applied.

**Decision:** positive aggregate with an order interaction; retain for calibration, with no automatic default or permanent algorithm veto.

Retain the positive complete-operator aggregate and every timing pair. Order strata disagree: calibrate order/first-use behavior with matched controls before any performance-default decision; this is not a minimum-gain veto or a permanent algorithm rejection.

All 30 collected artifact hashes and the exact frozen review replay pass.
Released `2026-10-27T11:37:41.409732+00:00`.
Strong SHA256 `4bb2070fb6105c29462a7bea1a497b66e27c13f4b506f1b5cb29821c79f81414`.
Release SHA256 `c42f7ac5050797bbe3410b7259bad7ec3f3780f81d598aeac1322d7dcc4051c9`.
Normal R420 remains selected; MTP stays paused. Original-F32/task quality
and 2300 PP / 37 AR remain open. No waived locks or future grant.

[Every timing pair](HC-FIXED-SURFACE-R456-TIMINGS.csv).
[Machine receipt](../../../../../development/validation/qwen-hc-fixed-surface-result-2026-10-27.json).
