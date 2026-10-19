/* SPDX-License-Identifier: MIT */
#include "gguf_decode_internal.h"
#include "lie/gguf.h"
lie_status lie_gguf_type_geometry(uint32_t type, uint32_t *elements,
                                  uint32_t *bytes, lie_error *e) {
  if (!elements || !bytes)
    return lie_gguf_decode_error(e, LIE_INVALID,
                                 "Missing GGUF block geometry destination");
  uint32_t block = 0, size = 0;
  switch (type) {
  case LIE_GGUF_F32:
    block = 1;
    size = 4;
    break;
  case LIE_GGUF_F16:
  case LIE_GGUF_BF16:
    block = 1;
    size = 2;
    break;
  case LIE_GGUF_Q4_0:
    block = 32;
    size = 18;
    break;
  case LIE_GGUF_Q4_1:
    block = 32;
    size = 20;
    break;
  case LIE_GGUF_Q5_0:
    block = 32;
    size = 22;
    break;
  case LIE_GGUF_Q5_1:
    block = 32;
    size = 24;
    break;
  case LIE_GGUF_Q8_0:
    block = 32;
    size = 34;
    break;
  case LIE_GGUF_Q8_1:
    block = 32;
    size = 36;
    break;
  case LIE_GGUF_Q2_K:
    block = 256;
    size = 84;
    break;
  case LIE_GGUF_Q3_K:
    block = 256;
    size = 110;
    break;
  case LIE_GGUF_Q4_K:
    block = 256;
    size = 144;
    break;
  case LIE_GGUF_Q5_K:
    block = 256;
    size = 176;
    break;
  case LIE_GGUF_Q6_K:
    block = 256;
    size = 210;
    break;
  case LIE_GGUF_Q8_K:
    block = 256;
    size = 292;
    break;
  case LIE_GGUF_IQ2_XXS:
    block = 256;
    size = 66;
    break;
  case LIE_GGUF_IQ2_XS:
    block = 256;
    size = 74;
    break;
  case LIE_GGUF_IQ3_XXS:
    block = 256;
    size = 98;
    break;
  case LIE_GGUF_IQ1_S:
    block = 256;
    size = 50;
    break;
  case LIE_GGUF_IQ4_NL:
    block = 32;
    size = 18;
    break;
  case LIE_GGUF_IQ3_S:
    block = 256;
    size = 110;
    break;
  case LIE_GGUF_IQ2_S:
    block = 256;
    size = 82;
    break;
  case LIE_GGUF_IQ4_XS:
    block = 256;
    size = 136;
    break;
  case LIE_GGUF_I8:
    block = 1;
    size = 1;
    break;
  case LIE_GGUF_I16:
    block = 1;
    size = 2;
    break;
  case LIE_GGUF_I32:
    block = 1;
    size = 4;
    break;
  case LIE_GGUF_I64:
  case LIE_GGUF_F64:
    block = 1;
    size = 8;
    break;
  case LIE_GGUF_IQ1_M:
    block = 256;
    size = 56;
    break;
  case LIE_GGUF_TQ1_0:
    block = 256;
    size = 54;
    break;
  case LIE_GGUF_TQ2_0:
    block = 256;
    size = 66;
    break;
  case LIE_GGUF_MXFP4:
    block = 32;
    size = 17;
    break;
  default:
    return lie_gguf_decode_error(e, LIE_UNSUPPORTED,
                                 "Unsupported GGUF tensor encoding");
  }
  *elements = block;
  *bytes = size;
  return LIE_OK;
}
