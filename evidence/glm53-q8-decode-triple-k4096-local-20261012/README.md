# GLM original-Q8 decode lookahead — local candidate only

This adapts a Kyojin scheduling idea to the original antirez GGUF path. The
pinned Kyojin `exl3_gemv_int8_kernel.cuh` overlaps independent loads and dot
work; its EXL3 bitstream decoder, activation quantizer, Hadamard transform and
weight arithmetic do not transfer. LIE retains its Q8_0 weights, Q8_1 input,
`v_dot4_i32_iu8` arithmetic and accumulation order.

The current decode trace assigns 3.774340 s/request to the Q8 family. Its four
specializations cost 3.169806 s; `K=4096` alone costs 1.736771 s across 16,000
calls (54.8% of those four specializations). The existing kernel already loads
two independent eight-block groups before consuming them. This candidate adds
a third group only for decode `K=4096`; other shapes and prefill keep the
current kernel. The candidate loop covers blocks 0–119 in five 24-block
iterations and blocks 120–127 in one tail, in the original accumulation order.
The build option defaults OFF and remains outside `KyojinCandidate` until a
model comparison qualifies it.

Local configure, build and `--build-info` exited 0 with HIP/ROCR visibility
masked. Control and candidate CMake caches differ only in
`LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS=OFF→ON`; the standard K=4096 kernel is
byte-identical in the two device images. Static codegen gives:

| Kernel | Bytes | VGPR | SGPR | LDS | Private | Spills | Static loads | `s_waitcnt` | dot4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing two-group | 644 | 19 | 11 | 0 | 0 | 0 | 8 | 8 | 4 |
| Three-group body + tail | 840 | 25 | 11 | 0 | 0 | 0 | 16 | 18 | 8 |

These are whole-function static instruction counts, not dynamic counts or
performance. Register use rises by six VGPR and static loads/waits increase;
the code still has no LDS or private scratch. This tradeoff is plausible enough
to preserve as an opt-in screen because the selected specialization is a large
measured decode cost, but it is not a presumed win. The next evidence should be
a fresh original-model 16K C1 ABBA on `.157` after the pending IQ2 screen,
reporting TG as the target and PP separately. No correctness/quality gate is
used to discard a performance sample.

The audit script's first extraction attempt exited 1 because it assumed a
single gfx1151 image; the binary contains ten HIP images. It now scans for the
image carrying the exact Q8 symbol. A subsequent `py_compile` attempt exited 1
on an indentation error in that scanner; the indentation was corrected. The
final audit exits 0 and is retained in `device-audit.json`. The local configure,
build and identity command lines with their actual exits are in `build-commands.json`.

No GPU was accessed, no original model was opened, and no benchmark was run.
