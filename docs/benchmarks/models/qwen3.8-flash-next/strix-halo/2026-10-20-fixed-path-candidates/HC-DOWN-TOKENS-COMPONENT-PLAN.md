<!-- SPDX-License-Identifier: MIT -->
# HC-down wider-token component — R405 frozen scope

Run `lie-q2-hc-down-tokens-20261026-r405`, plan SHA256
`e6640a5718b9160287109a81298e7b50c2d7a2b3a08a7ee03a0948e99b2898b9`.
This is a frozen synthetic scope, not admission or a performance result.

The two saved fixtures compare the same 64x64/BK128 token-width candidate
separately with the actual selected 64x32/BK256 native and a matched
64x32/BK128 control. They retain original F16 operands, ordered K16/F32
accumulation, F32 rounding before SiLU and original half publication.
No model tensor is requantized or model file opened by the fixtures.

Two GPU-masked build-info preflights precede the two sequential fixtures.
Each validates complete F32/F16 arrays, FP64 witnesses, tails, changed-input
graphs and invalid bindings. Each retains two declared timing warmups and
twelve measured pairs, balanced order, three banks and 48 calls per round.
Actual loaded whole images and graph function/ABI are checked against the
unchanged R404 numerical objects. All raw arrays remain on the target and
are independently hash-verified and replayed on CPU; all other artifacts
are collected locally. No local raw-array copy is claimed.

The current native image is
`8fd0b3bbe6e5d206db8e991247cfc6350bac45e62d126b7057a84ae5880a6612`;
the matched image is
`0bd1f487500cf88b430f2fc8d92d8c2828d282959e52fcd4b84d7b38c7ef23c3`;
the candidate image is
`1aef9ff405938a24079d249b06973834d2aaab361af450c3df5e8166c5d2df32`.
The captured host binaries are respectively
`e742d70c5fe0e077648803f2560178cbbc8fd197c223cfd38bc9c74daa1b20f1`
and `67c0dfd128c836f52146c40f76875e56446fc8453de90300b9c46878a27916bc`.

Predecessor R403 strong
`8673d4ae94235c6f16150a94e5464ffce893cc5ff0dd1be46d941f4e21ec9521`
and release
`8efb9059712186e7cef56390135be2f49891035590268f90be58b72f63b841ad`
are verified with all210 hashes, exact CPU replay and independent external
closure. Fresh boot/registry/KFD/model-stat/RAM/disk/thermal checks repeat
before staging. Stop at the first failed command and retain its actual exit.
Whole scope2400s, each fixture900s, review600s, CPU100C. Owned workload/group
retirement, strong closure/release and independent external scans are required.

Standing owner waiver: leases=[] and lease_policy=owner-waived-five-fds.
No waived-lock claim, original-model inference, remote build/install/tuning,
model hash/copy/mutation, foreign cleanup, service change or future grant.
The candidate must improve the actual native operator before model delivery;
beating only the slower matched control is insufficient. Larger P05 and the
2300 PP / 37 AR targets remain open; MTP stays paused.

[Prepared numerical contract](HC-DOWN-WIDE-TOKEN-PREPARATION.md).
[CPU method receipt](../../../../../development/validation/qwen-hc-down-tokens-method-2026-10-26.json).
Local immutable scope:
`evidence/q2-ar-prefill-recovery-20261019/r405-hc-down-tokens-component/window-plan.json`.
