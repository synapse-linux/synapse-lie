/* SPDX-License-Identifier: MIT */
/* CPU arithmetic fixture only. No model or HIP execution.
 * cc -O2 -std=c17 -ffp-contract=off q8_bias_check.c -lm -o check-bias
 * With --all-dots also sweep every K8 dot for every normalized significand.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && sizeof(float) == 4,
               "IEEE binary32 required");

static float as_float(int32_t bits) {
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

static int check(float scale, int dot) {
    const float ref = scale * (float)dot;
    const float encoded = as_float(0x4b400000 + dot);
    const float fused = fmaf(scale, encoded, scale * -12582912.0f);
    /* Cancellation can give a different zero sign in the intermediate.
     * Each K8 accumulator starts at +0. The smallest nonzero product of
     * two half scales is 2^-48, so finite inputs cannot underflow. */
    if (ref == fused && (ref != 0.0f ||
        (!signbit(fmaf(-1.0f, fused, 0.0f)) && !signbit(fmaf(1.0f, fused, 0.0f)))))
        return 0;
    fprintf(stderr, "scale=%a dot=%d reference=%a fused=%a\n", scale, dot, ref, fused);
    return 1;
}

int main(int argc, char **argv) {
    static const int dots[] = {0, 1, 3, 127, 128, 16383, 16384, 32767, 65535, 130048, 131071, 131072};
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--all-dots"))) return 2;
    for (int h = 0; h < 0x7c00; ++h) {
        const int e = h >> 10;
        const float scale = ldexpf((float)((h & 1023) + (e ? 1024 : 0)), e ? e-25 : -24);
        for (size_t i = 0; i < sizeof(dots)/sizeof(dots[0]); ++i) {
            if (check(scale, dots[i]) || check(-scale, dots[i]) ||
                check(scale, -dots[i]) || check(-scale, -dots[i])) return 1;
        }
    }
    puts("All 63,488 finite binary16 scales passed signed boundary cases");
    if (argc == 2) {
        for (int m = 1024; m < 2048; ++m)
            for (int dot = -131072; dot <= 131072; ++dot)
                if (check((float)m, dot) || check(-(float)m, dot)) return 1;
        puts("All signed normalized significands passed the full K8 dot range");
    }
    return 0;
}
