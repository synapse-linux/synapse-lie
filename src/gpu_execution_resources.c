/* SPDX-License-Identifier: MIT */
#include "lie/gpu_execution_resources.h"
lie_status lie_gpu_execution_resources_close(lie_gpu_resources **resources,
    lie_matrix_runtime **matrix,lie_gpu_scratch **scratch,lie_error *e) {
    lie_status rc=LIE_OK;
    if(resources&&*resources) {
        lie_gpu_resource_info info;
        rc=lie_gpu_resources_inspect(*resources,&info,e);if(rc)return rc;
    }
    if(matrix&&*matrix) {
        lie_matrix_runtime_info info;
        rc=lie_matrix_runtime_inspect(*matrix,&info,e);if(rc)return rc;
    }
    if(scratch&&*scratch) {
        lie_gpu_scratch_info info;
        rc=lie_gpu_scratch_inspect(*scratch,&info,e);if(rc)return rc;
    }
    if(resources&&*resources) {
        rc=lie_gpu_resources_prepare_close(*resources,e);if(rc)return rc;
    }
    if(matrix&&*matrix){rc=lie_matrix_runtime_close(matrix,e);if(rc)return rc;}
    if(scratch&&*scratch){rc=lie_gpu_scratch_close(scratch,e);if(rc)return rc;}
    if(resources&&*resources)rc=lie_gpu_resources_close(resources,e);
    return rc;
}
