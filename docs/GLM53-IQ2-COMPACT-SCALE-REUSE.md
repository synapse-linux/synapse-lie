<!-- SPDX-License-Identifier: MIT -->
# IQ2 compact prefetch with superblock-scale reuse

The existing default-OFF `LIE_GLM53_IQ2_COMPACT_PREFETCH` path can now be
combined with `LIE_GLM53_IQ2_SCALE_REUSE`. The control fetches each original
8-byte IQ2 code group and its 16-bit F16 scale into registers, then expands the
codes at the LDS commit. The combined path keeps that deferred expansion and
loads the unchanged F16 superblock scale only for the first of its four
`BK=2` stages. It widens that half value once to F32 and reuses it while the
four code groups are decoded. Since every representable F16 value is exactly
representable in F32, this removes three repeated 16-bit scale reads without
changing the scale value, group factor, multiplication order, final F16
rounding, GGUF bytes, weights, activation route or prefill/decode dispatch.

This combines Kyojin's repeated-weight reuse principle with LIE's existing
compact original-format IQ2 loader. It does not import or invoke Kyojin's
EXL3 decoder and it does not convert weights. The generic/default profile
remains unchanged. The measured `KyojinCandidate` profile enables scale reuse
alongside compact prefetch; the switch still requires explicit batched prefill
and the routed kernel is not used by single-token decode.

Matched local gfx1151 Release builds are saved under
`run/glm53-iq2-compact-scale-reuse-r1/`. Both use the same source tree and
build options, with only `LIE_GLM53_IQ2_SCALE_REUSE` OFF versus ON. The bench
and numeric-fixture targets compile in both variants. The routed archive has
one member in each build and only `qwen_routed.hip.cpp.o` differs, confirming
that the experiment reaches the intended operator. Both binaries compiled for
gfx1151. The paired original-model result is recorded in
[the 16K comparison](../evidence/glm53-iq2-compact-scale-reuse-core16k-157-20261012-r2/remote-stage/evidence/independent-review.json).
The option remains default-OFF outside the named profile.

[Build receipt](../config/glm53-iq2-compact-scale-reuse-build-20261012.json)
records binary hashes and the exact option delta. On the original GLM Q2 model,
the fixed 16,384-token ABBA window measured prefill at 264.32 tok/s for control
and 266.20 tok/s with scale reuse (+0.71%). Decode was 4.246 versus 4.243 tok/s
(−0.07%), a difference of 0.003 tok/s. All four samples completed with 128
output tokens; the independent review used no quality or output-ID gate. This
flag only changes the routed IQ2 prefill loader, so decode movement is
background variation and is not causally attributed to it. The small prefill
gain is retained in `KyojinCandidate`; the standard profile does not opt into
batched prefill or this switch.

The named profile was reconfigured and rebuilt locally after selecting this
measured increment; `BATCH_PREFILL`, `IQ2_COMPACT_PREFETCH` and
`IQ2_SCALE_REUSE` are all ON in that build, while the generic profile is
unchanged. [Profile build receipt](../config/glm53-iq2-compact-scale-reuse-profile-build-20261012.json).

The first frozen window stopped after the candidate sample because its control
command named `control/synapse-lie-bench` while the staged binary was under
`parent/`. Its one candidate reading is diagnostic only. Both strong closures
passed, all 28/46 remote artifact hashes verify locally, and both runs released
all five original FDs. See the [failed r1 evidence](../evidence/glm53-iq2-compact-scale-reuse-core16k-157-20261012-r1/)
and [complete r2 evidence](../evidence/glm53-iq2-compact-scale-reuse-core16k-157-20261012-r2/).
