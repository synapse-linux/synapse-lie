/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_FACTORY_INTERNAL_H
#define LIE_CUDA_GDN_FACTORY_INTERNAL_H
#include "lie/cuda_gdn_round.h"
/* Only a genuinely absent Y is allowed before its original tree factory.
 * Existing validators use mode zero and retain their full-loan requirements. */
lie_status lie_cuda_gdn_io_validate_mode(const lie_cuda_gdn_io_args *,lie_cuda_gdn_io_sizes *,unsigned,lie_error *);
lie_status lie_cuda_gdn_tree_validate_mode(const lie_cuda_gdn_tree_args *,lie_cuda_gdn_tree_sizes *,unsigned,lie_error *);
lie_status lie_cuda_gdn_io_guard_validate_mode(const lie_cuda_gdn_io_args *,lie_cuda_span,unsigned,lie_error *);
lie_status lie_cuda_gdn_tree_guard_validate_mode(const lie_cuda_gdn_tree_args *,lie_cuda_span,unsigned,lie_error *);
#endif
