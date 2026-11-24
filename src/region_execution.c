/* SPDX-License-Identifier: MIT */
#include "lie/region_execution.h"
#include <stdio.h>
/* Metadata-only optional capabilities. They never open a model, create a
 * scheduler/cache, select a policy, invoke a kernel or perform payload I/O. */
__attribute__((weak)) int lie_backend_region_execution_supported(void) {return 0;}
__attribute__((weak)) lie_status lie_model_region_execution(lie_model *model,
    lie_region_api *api,lie_region_resources *resources,lie_error *e) {
    (void)model;(void)api;(void)resources;
    if(e)snprintf(e->message,sizeof(e->message),"Common-core region execution is unavailable");
    return LIE_UNSUPPORTED;
}
