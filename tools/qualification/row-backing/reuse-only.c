/* SPDX-License-Identifier: MIT */
#include "lie/row_backing.h"

lie_backing_status __real_lie_backing_open(const lie_backing_options *, lie_backing_result *);

lie_backing_status __wrap_lie_backing_open(const lie_backing_options *options,
                                          lie_backing_result *result) {
    lie_backing_options reuse = *options;
    reuse.allow_create = false;
    return __real_lie_backing_open(&reuse, result);
}
