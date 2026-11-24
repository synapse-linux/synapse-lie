/* SPDX-License-Identifier: MIT */
/* Recorded GGUF metadata, not model payload or a numerical oracle.
 * R209 source SHA256 00c132ea70731933c13e52b9d9910d4ddd40f102ff67bdf9f799faab9b873828 */
#ifndef LIE_QWEN_RETENTION_FIXTURE_H
#define LIE_QWEN_RETENTION_FIXTURE_H
#include "lie/qwen_row_retention.h"
static lie_qwen_ngram_options retention_fixture_profile(void) {
    lie_qwen_ngram_options o; lie_qwen_ngram_options_init(&o);
    o.order = 3; o.heads_per_order = 8; o.eos_token = 248044;
    o.multipliers[0] = UINT64_C(23703573157769);
    o.multipliers[1] = UINT64_C(20109073645365);
    o.multipliers[2] = UINT64_C(8052911324071);
    o.vocab[0] = 20000003;
    o.vocab[1] = 20000023;
    o.vocab[2] = 20000033;
    o.vocab[3] = 20000047;
    o.vocab[4] = 20000059;
    o.vocab[5] = 20000063;
    o.vocab[6] = 20000069;
    o.vocab[7] = 20000077;
    o.vocab[8] = 20000081;
    o.vocab[9] = 20000093;
    o.vocab[10] = 20000107;
    o.vocab[11] = 20000147;
    o.vocab[12] = 20000153;
    o.vocab[13] = 20000159;
    o.vocab[14] = 20000161;
    o.vocab[15] = 20000171;
    o.offsets[0] = 0;
    o.offsets[1] = 20000003;
    o.offsets[2] = 40000026;
    o.offsets[3] = 60000059;
    o.offsets[4] = 80000106;
    o.offsets[5] = 100000165;
    o.offsets[6] = 120000228;
    o.offsets[7] = 140000297;
    o.offsets[8] = 160000374;
    o.offsets[9] = 180000455;
    o.offsets[10] = 200000548;
    o.offsets[11] = 220000655;
    o.offsets[12] = 240000802;
    o.offsets[13] = 260000955;
    o.offsets[14] = 280001114;
    o.offsets[15] = 300001275;
    return o;
}
#endif
