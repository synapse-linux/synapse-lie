/* SPDX-License-Identifier: MIT */
#include "lie/executor.h"
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

/* This links the real CUDA optional-capability shim on a CPU host. It never
 * opens a model or device and is not inference or numerical qualification. */
int main(void) {
    lie_kernel_plan_info plan, expected, saved;
    lie_error error = {{0}};
    memset(&plan, 0xa5, sizeof(plan));
    plan.abi_version = LIE_KERNEL_PLAN_ABI;
    plan.struct_bytes = sizeof(plan);
    lie_kernel_plan_info_init(&expected);
    CHECK(lie_model_kernel_plan_snapshot(NULL, &plan, &error) == LIE_OK);
    CHECK(!memcmp(&plan, &expected, sizeof(plan)));
    CHECK(lie_model_kernel_plan_snapshot(NULL, &plan, NULL) == LIE_OK);
    CHECK(lie_model_kernel_plan_snapshot(NULL, NULL, &error) == LIE_INVALID);
    CHECK(error.message[0]);
    CHECK(lie_model_kernel_plan_snapshot(NULL, NULL, NULL) == LIE_INVALID);
    plan.abi_version++;
    saved = plan;
    CHECK(lie_model_kernel_plan_snapshot(NULL, &plan, &error) == LIE_INVALID);
    CHECK(!memcmp(&plan, &saved, sizeof(plan)));
    plan = expected;
    plan.struct_bytes--;
    saved = plan;
    CHECK(lie_model_kernel_plan_snapshot(NULL, &plan, NULL) == LIE_INVALID);
    CHECK(!memcmp(&plan, &saved, sizeof(plan)));
    return 0;
}
