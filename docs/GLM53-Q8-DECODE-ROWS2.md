<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 decode: two output rows per wave

The selected original-Q8 K4096 decode projection accounts for about
1.737 s/request in the saved 16K kernel trace. Its selected `q8_decode_pipeline`
uses one wave per output row. For every row, each lane fetches the same
Q8_1 activation block and its scale again. The opt-in
`LIE_GLM53_Q8_DECODE_ROWS2` port gives one wave two output rows, reads each
activation block once and applies it to two independently loaded original
Q8_0 weight rows. Each row keeps its own scale and the selected two-group
K-loop addition order. The C17/HIP wrapper selects it only for K4096 in
the already reached single-token Q8 decode path; prefill, MTP rows and
K2048/K8192/K16384 retain their selected dispatch. The ordinary and named
Kyojin profiles keep the option OFF pending model measurement.

This is an adaptation of Kyojin's multi-output ownership and activation
reuse, not its EXL3 weight decoding. The source reference is the independently
pinned [Kyojin MoE prefill kernel](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu);
the original-Q8_0/Q8_1 readers remain LIE's existing implementation.

GPU-masked local Release gfx1151 control and candidate builds pass. Their
only effective CMake option delta is `Q8_DECODE_ROWS2=OFF/ON`. The selected
K4096 kernel remains byte and opcode identical between objects. Per CTA,
the new two-row kernel has 12 static global loads versus two selected
one-row CTAs' 16 loads, and 28 versus 19 VGPR per thread. It has no reported
spill or private segment. These counts are a static scheduling screen; they
do not establish dynamic memory traffic or whole-model speed.
[Code-generation receipt](../config/glm53-q8-decode-rows2-codegen-20261013-r1.json).
