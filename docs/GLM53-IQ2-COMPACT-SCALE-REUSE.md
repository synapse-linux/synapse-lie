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
EXL3 decoder and it does not convert weights. Both switches remain OFF in the
generic/default profile; the named composition does not silently enable the
new combined path.

Matched local gfx1151 Release builds are saved under
`run/glm53-iq2-compact-scale-reuse-r1/`. Both use the same source tree and
build options, with only `LIE_GLM53_IQ2_SCALE_REUSE` OFF versus ON. The bench
and numeric-fixture targets compile in both variants. The routed archive has
one member in each build and only `qwen_routed.hip.cpp.o` differs, confirming
that the experiment reaches the intended operator. These are compile and
dispatch artifacts only: no GPU fixture, original-model request, component
rate or end-to-end rate has been collected yet. The scale-reuse candidate
therefore remains an unqualified, default-OFF prefill experiment.

[Build receipt](../config/glm53-iq2-compact-scale-reuse-build-20261012.json)
records binary hashes and the exact option delta. The next performance window
should compare these saved binaries on the original Q2 model and fixed
physical prompt IDs, report PP and TG separately, and retain any failed run.
