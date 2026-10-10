/* SPDX-License-Identifier: MIT */
/* Metadata-only submission trace. Never reads/writes numerical operands. */
#include "lie/cuda_gdn_cycle.h"
#include "lie/cuda_window_shift.h"
#include <assert.h>
#include <limits.h>
unsigned state_cycle_numerical,state_cycle_windows,state_cycle_fail;
static lie_status prepare(lie_cuda_gdn_tree_launch *out) {
    *out=(lie_cuda_gdn_tree_launch){1,sizeof(*out),0,INT_MAX,65535,65535,65536};return LIE_OK;
}
lie_status lie_cuda_gdn_io_prepare(lie_cuda_gdn_tree_launch *out,lie_error *e){(void)e;return prepare(out);}
lie_status lie_cuda_gdn_tree_prepare(lie_cuda_gdn_tree_launch *out,lie_error *e){(void)e;return prepare(out);}
lie_status lie_cuda_window_shift_prepare(lie_cuda_window_shift_launch *out,lie_error *e) {
    (void)e;*out=(lie_cuda_window_shift_launch){1,sizeof(*out),0,INT_MAX,65535,65535,128};return LIE_OK;
}
static lie_status submitted(void){++state_cycle_numerical;return state_cycle_fail==state_cycle_numerical?LIE_BACKEND_FAILED:LIE_OK;}
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *a,lie_error *e){lie_cuda_gdn_io_sizes z;assert(lie_cuda_gdn_io_validate(a,&z,e)==LIE_OK);return submitted();}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a,lie_cuda_span g,lie_error *e){assert(lie_cuda_gdn_io_guard_validate(a,g,e)==LIE_OK);return submitted();}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *a,lie_error *e){lie_cuda_gdn_tree_sizes z;assert(lie_cuda_gdn_tree_validate(a,&z,e)==LIE_OK);return submitted();}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *a,lie_cuda_span g,lie_error *e){assert(lie_cuda_gdn_tree_guard_validate(a,g,e)==LIE_OK);return submitted();}
lie_status lie_cuda_window_shift_enqueue(const lie_cuda_window_shift_args *a,lie_error *e){lie_cuda_window_shift_sizes z;assert(lie_cuda_window_shift_validate(a,&z,e)==LIE_OK);++state_cycle_windows;return LIE_OK;}
