/* SPDX-License-Identifier: MIT */
#include "lie/qwen_session_control.h"
#include <assert.h>
#include <string.h>

typedef struct {
    unsigned events[3], count, fail_at;
    bool has_work;
} fixture;
static lie_status record(fixture *f, unsigned event) {
    assert(f->count < 3);
    f->events[f->count++] = event;
    return f->fail_at == event ? LIE_BACKEND_FAILED : LIE_OK;
}
static lie_status prepare(void *context, bool *has_work, lie_error *error) {
    (void)error;
    fixture *f = context;
    *has_work = f->has_work;
    return record(f, 1);
}
static lie_status forward(void *context, lie_error *error) {
    (void)error;
    return record(context, 2);
}
static lie_status finish(void *context, lie_error *error) {
    (void)error;
    return record(context, 3);
}
int main(void) {
    const lie_qwen_session_decode_operations ops = {prepare, forward, finish};
    for (unsigned failure = 0; failure <= 3; ++failure) {
        lie_qwen_session_host host;
        lie_qwen_session_host_init(&host);
        host.valid = true;
        fixture f = {.fail_at = failure, .has_work = true};
        assert(lie_qwen_session_decode(&host, &ops, &f, NULL) ==
               (failure ? LIE_BACKEND_FAILED : LIE_OK));
        assert(host.valid == (failure == 0));
        assert(f.count == (failure ? failure : 3));
        for (unsigned i = 0; i < f.count; ++i) assert(f.events[i] == i + 1);
        lie_qwen_session_host_release(&host);
    }
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    host.valid = true;
    fixture empty = {.has_work = false};
    assert(lie_qwen_session_decode(&host, &ops, &empty, NULL) == LIE_OK);
    assert(host.valid && empty.count == 1 && empty.events[0] == 1);
    lie_error error = {0};
    assert(lie_qwen_session_decode(&host, NULL, &empty, &error) == LIE_INVALID);
    assert(host.valid && empty.count == 1);
    assert(!strcmp(error.message, "Invalid Qwen decode binding"));
    host.valid = false;
    memset(&error, 0, sizeof(error));
    assert(lie_qwen_session_decode(&host, &ops, &empty, &error) == LIE_INVALID);
    assert(empty.count == 1);
    assert(!strcmp(error.message,
        "session needs a successful Sync after a failed operation"));
    lie_qwen_session_host_release(&host);
    return 0;
}
