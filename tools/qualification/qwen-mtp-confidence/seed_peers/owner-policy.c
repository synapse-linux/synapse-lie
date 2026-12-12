/* SPDX-License-Identifier: MIT */
/* Keep the retained frontend and native timers. Set policy before admission
 * with no trace collector or callback on the model execution path. */
#include "lie/core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

lie_status __real_lie_core_diagnostics_enable(lie_core *, bool, lie_error *);
lie_status __wrap_lie_core_diagnostics_enable(lie_core *core, bool on, lie_error *error) {
    lie_status status = __real_lie_core_diagnostics_enable(core, on, error);
    if (status != LIE_OK || !on)
        return status;
    const char *policy = getenv("G01_COHORT_POLICY");
    if (!policy || strcmp(policy, "cold-exclusive"))
        abort();
    status = lie_core_set_schedule_mode(core, LIE_SCHEDULE_COLD_EXCLUSIVE, error);
    if (status == LIE_OK)
        fputs("G01_OWNER cold-exclusive\n", stderr);
    return status;
}
