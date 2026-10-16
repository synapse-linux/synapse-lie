/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUANTIZED_GEOMETRY_H
#define LIE_QUANTIZED_GEOMETRY_H
/* Compiled quantized-kernel geometry. Not model/format admission.
 * Arguments: canonical storage ID, values per block, decoded ratio, words.
 * Words0 preserves the original F16 trait without a qi member. */
#define LIE_QUANTIZED_GEOMETRY(X) \
    X(1,1,1,0) \
    X(41,128,1,4) \
    X(2,32,2,4) \
    X(3,32,2,4) \
    X(6,32,2,4) \
    X(7,32,2,4) \
    X(8,32,1,8) \
    X(39,32,2,4) \
    X(40,64,2,8) \
    X(10,256,4,16) \
    X(11,256,4,16) \
    X(12,256,2,32) \
    X(13,256,2,32) \
    X(14,256,2,32) \
    X(16,256,4,16) \
    X(17,256,4,16) \
    X(22,256,4,16) \
    X(18,256,4,16) \
    X(19,256,8,8) \
    X(29,256,8,8) \
    X(20,32,2,4) \
    X(23,256,2,32) \
    X(21,256,4,16)
#endif
