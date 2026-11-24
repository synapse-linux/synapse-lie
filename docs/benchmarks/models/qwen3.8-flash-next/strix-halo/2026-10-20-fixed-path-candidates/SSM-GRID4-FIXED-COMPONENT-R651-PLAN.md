<!-- SPDX-License-Identifier: MIT -->
# R651: frozen current SSM fixed-grid GPU qualification

Run `lie-ssm-grid4-fixed-20261031-r651`; plan SHA256 `ba57d3a7b780c36f5055f2493c23b00b69b4e6de8ce80c9d3f59afd0f564aa06`.
Frozen scope only; no GPU admission or measured result at this record.

The exact R650 numerical object is reused without recompilation. The shared
fixed-row harness selects the actual current LDS-colour native and private
fixed4 symbols with the same 160-byte/12-argument ABI. Sixteen CPU CTests pass,
including both graph sanitizers, legacy readers and the new schema/selection
negative controls. Method tests reject 60 invalid states; fresh-state tests
reject 20. Numerical/header/witness/timing/graph oracles remain unchanged.

One masked build-info and one bounded complete synthetic GPU fixture:

- Original-Q8 encoding and existing F16 operand reconstruction; F32 accumulation.
  M16384/K2560, channels10240, four-tap convolution; no model inference.
- Eleven cases, 22 complete allocation-array pairs, guards/required stores and
  inactive tails, 44 independent FP64 witnesses; one-bit checker controls.
- Five2048-row private cases/10pairs; six native tail controls are separate
  from private qualification. Unsupported neighboring bindings refuse.
- Three changed-input graph replays; exact selected function/arguments/edges.
  Actual complete loaded code image proof for both symbols.
- Three distinct 44.56MB weight banks, separate outputs; complete projection
  plus boundary GPU events, 24 equal conditioning calls/arm/round.
- All eight timing rounds retained: two declared warmups and six measured
  pairs, alternating first arm; 48 complete timed-array checks. No gain floor.
- Fixture900s, independent review600s, whole2400s, CPU100C. Stop first failure;
  owned retirement/strong closure/release, two external scans, inventory hashes
  and independent exact full-array CPU replay required.
- Raw arrays retained remotely; metadata collected locally. No model access,
  heavyweight model hash, remote build/install/conversion/tuning/cleanup.

R649 strong/release,169 artifact hashes and exact replay reverified. Fresh
read-only boot/registry/KFD/model-stat/resources/numpy checks pass; the keeper
repeats live gates before stage. Owner-waived leases=[]/ports=[] apply; no
waived operation, peer notice or future grant is claimed. Normal R648 selected,
MTP optimization paused. Numerical acceptance and latency are still unproven.
[Actual R650 code, CPU tests and ISA](SSM-GRID4-FIXED-PREPARATION-R650.md).
