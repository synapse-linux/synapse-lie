/* SPDX-License-Identifier: MIT */
#include "output-loan-capture.h"
#include <inttypes.h>
#include <stdio.h>
size_t lie_output_loan_format(char *data, size_t capacity, uint32_t sequence,
    const void *weights, const void *input, const float *output,
    size_t rows, size_t m, size_t k, void *stream) {
    const uintptr_t w=(uintptr_t)weights, x=(uintptr_t)input, y=(uintptr_t)output;
    const size_t wb=16711680, xb=25165824, yb=20971520;
    if (!data || !capacity || !sequence || sequence>LIE_OUTPUT_LOAN_EVENTS ||
        rows!=2048 || m!=2560 || k!=6144 || !w || !x || !y ||
        w>UINTPTR_MAX-wb || x>UINTPTR_MAX-xb || y>UINTPTR_MAX-yb)
        return 0;
    const int n=snprintf(data,capacity,
        "LIE_QWEN_OUTPUT_LOAN {\"schema\":\"synapse-lie.qwen-output-loan.v1\","
        "\"sequence\":%u,\"rows\":2048,\"m\":2560,\"k\":6144,"
        "\"weights\":%" PRIuPTR ",\"input\":%" PRIuPTR ",\"output\":%" PRIuPTR ","
        "\"stream\":%" PRIuPTR ",\"weights_bytes\":%zu,\"input_bytes\":%zu,\"output_bytes\":%zu,"
        "\"payload_mod256\":[%" PRIuPTR ",%" PRIuPTR ",%" PRIuPTR "],"
        "\"enqueue_status\":true,\"model_values_read\":false,\"performance_valid\":false}\n",
        sequence,w,x,y,(uintptr_t)stream,wb,xb,yb,w%256,x%256,y%256);
    return n>0 && (size_t)n<capacity ? (size_t)n : 0;
}
