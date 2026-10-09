/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_EMBEDDING_H
#define LIE_CUDA_MODELOPT_EMBEDDING_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Pinned exl3_mm.py::_embed selected by forward._embed for one BF16 table.
 * IDs are device I32 [rows], table BF16 [vocab,dims], output BF16
 * [rows,copies,dims]. The creator zeroes status before enqueue and checks
 * it after completion; invalid IDs never read past the table. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,vocab,dims,copies;
    void *stream;
    lie_cuda_span ids,table,output,status;
} lie_cuda_modelopt_embedding_args;
typedef struct {uint64_t ids,table,output,status;} lie_cuda_modelopt_embedding_sizes;
lie_status lie_cuda_modelopt_embedding_plan(const lie_cuda_modelopt_embedding_args *,lie_cuda_modelopt_embedding_sizes *,lie_error *);
lie_status lie_cuda_modelopt_embedding_validate(const lie_cuda_modelopt_embedding_args *,lie_cuda_modelopt_embedding_sizes *,lie_error *);
lie_status lie_cuda_modelopt_embedding_enqueue(const lie_cuda_modelopt_embedding_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
