# SPDX-License-Identifier: MIT
"""Compose the retained HC capture and scheduler trace in a separate, untimed link."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source():
    trace = (HERE / "seed_peers/c8-http.c").read_text()
    trace = trace[trace.index('#include'):trace.index('lie_status __real_lie_sequence_prefill')]
    capture = (HERE / "c1_hc_witness.c").read_text()
    capture = capture[capture.index('#include'):capture.index('extern lie_status __real_lie_sequence_prefill')]
    for old, new in (("layout.token_count != 2048", "layout.token_count != 8192"),
                     ("layout.context_tokens != 4096", "layout.context_tokens != 16384")):
        if capture.count(old) != 1:
            raise ValueError("HC capture shape changed")
        capture = capture.replace(old, new)
    return '/* SPDX-License-Identifier: MIT */\n' + trace + capture + r"""
#include "lie/hip_qwen_recurrent.h"

static _Thread_local unsigned panels;
#define GDN_PROBE(name) \
    extern bool __real_##name(const lie_qwen_gdn_bindings *, bool, void *); \
    bool __wrap_##name(const lie_qwen_gdn_bindings *b, bool split, void *stream) { \
        bool ok = __real_##name(b, split, stream); \
        if (ok && active) ++panels; \
        return ok; \
    }

GDN_PROBE(lie_hip_qwen_gdn_prefill_panel16)
GDN_PROBE(lie_hip_qwen_gdn_prefill_boundary_panel16)

extern lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *,
                                              size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *ids,
                                       size_t tokens, lie_error *error) {
    if (active) return LIE_INVALID;
    submissions calls = {0};
    active = &calls;
    panels = 0;
    lie_status status = __real_lie_sequence_prefill(s, ids, tokens, error);
    active = NULL;
    fprintf(stderr, "G01_CHUNK %zu %d %u %u %u %u\n", tokens, (int)status,
            panels, calls.regular, calls.produced, calls.resumed);
    if (status == LIE_OK && tokens == 8192) {
        lie_error probe = {0};
        if (!capture(s, calls, &probe))
            fputs("G01_STATE unavailable\n", stderr);
    }
    return status;
}
"""


if __name__ == "__main__":
    print(source(), end="")
