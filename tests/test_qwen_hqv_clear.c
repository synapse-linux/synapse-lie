/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_q8_norm_view.h"
#include <assert.h>

static void populate(lie_qwen_hqv_ticket *ticket, void *data) {
    ticket->binding.rows = 2048;
    ticket->live = true;
    ticket->failed = true;
    for (unsigned i = 0; i < LIE_QWEN_HQV_COUNT; ++i) {
        ticket->binding.span[i].data = data;
        ticket->binding.span[i].bytes = 16 + i;
    }
}

static void empty_binding(const lie_qwen_hqv_ticket *ticket) {
    assert(ticket->binding.rows == 0);
    assert(!ticket->live);
    for (unsigned i = 0; i < LIE_QWEN_HQV_COUNT; ++i) {
        assert(ticket->binding.span[i].data == NULL);
        assert(ticket->binding.span[i].bytes == 0);
    }
}

int main(void) {
    int data = 0;
    lie_qwen_hqv_ticket ticket;
    lie_qwen_hqv_clear(NULL);
    lie_qwen_hqv_fail(NULL);
    populate(&ticket, &data);
    lie_qwen_hqv_clear(&ticket);
    empty_binding(&ticket);
    assert(!ticket.failed);
    populate(&ticket, &data);
    lie_qwen_hqv_fail(&ticket);
    empty_binding(&ticket);
    assert(ticket.failed);
    lie_qwen_hqv_clear(&ticket);
    empty_binding(&ticket);
    assert(!ticket.failed);
    return 0;
}
