/* SPDX-License-Identifier: MIT */
/* Private compiled ABI inventory only; no CUDA or numerical execution. */
#include "lie/cuda_attn_multi.h"
#include "cuda_attn_multi_diag.h"
#include <stddef.h>
uint64_t lie_test_attn_multi_abi(uint32_t type,uint32_t slot) {
    switch(type) {
        case 0: {
            static const uint64_t fields[]={sizeof(lie_cuda_span),offsetof(lie_cuda_span,data),offsetof(lie_cuda_span,bytes)};
            if(slot==UINT32_MAX)return 2;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 1: {
            static const uint64_t fields[]={sizeof(lie_row_pointer_loan),offsetof(lie_row_pointer_loan,address),offsetof(lie_row_pointer_loan,bytes)};
            if(slot==UINT32_MAX)return 2;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 2: {
            static const uint64_t fields[]={sizeof(lie_row_tables_segment),offsetof(lie_row_tables_segment,first),offsetof(lie_row_tables_segment,rows),offsetof(lie_row_tables_segment,pointers),offsetof(lie_row_tables_segment,auxiliary)};
            if(slot==UINT32_MAX)return 4;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 3: {
            static const uint64_t fields[]={sizeof(lie_row_tables_args),offsetof(lie_row_tables_args,abi_version),offsetof(lie_row_tables_args,struct_bytes),offsetof(lie_row_tables_args,streams),offsetof(lie_row_tables_args,layers),offsetof(lie_row_tables_args,pointer_fields),offsetof(lie_row_tables_args,auxiliary_fields),offsetof(lie_row_tables_args,pointer_alignment),offsetof(lie_row_tables_args,segments)};
            if(slot==UINT32_MAX)return 8;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 4: {
            static const uint64_t fields[]={sizeof(lie_row_tables_info),offsetof(lie_row_tables_info,rows),offsetof(lie_row_tables_info,streams),offsetof(lie_row_tables_info,layers),offsetof(lie_row_tables_info,pointer_fields),offsetof(lie_row_tables_info,auxiliary_fields),offsetof(lie_row_tables_info,max_rows),offsetof(lie_row_tables_info,max_end),offsetof(lie_row_tables_info,pointer_alignment),offsetof(lie_row_tables_info,i32_bytes),offsetof(lie_row_tables_info,i64_bytes),offsetof(lie_row_tables_info,auxiliary_bytes),offsetof(lie_row_tables_info,positions),offsetof(lie_row_tables_info,stream_ids),offsetof(lie_row_tables_info,first),offsetof(lie_row_tables_info,counts)};
            if(slot==UINT32_MAX)return 15;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 5: {
            static const uint64_t fields[]={sizeof(lie_cuda_attn_prep_args),offsetof(lie_cuda_attn_prep_args,abi_version),offsetof(lie_cuda_attn_prep_args,struct_bytes),offsetof(lie_cuda_attn_prep_args,rows),offsetof(lie_cuda_attn_prep_args,capacity),offsetof(lie_cuda_attn_prep_args,context),offsetof(lie_cuda_attn_prep_args,bits),offsetof(lie_cuda_attn_prep_args,rope_mode),offsetof(lie_cuda_attn_prep_args,section_h),offsetof(lie_cuda_attn_prep_args,section_w),offsetof(lie_cuda_attn_prep_args,epsilon),offsetof(lie_cuda_attn_prep_args,stream),offsetof(lie_cuda_attn_prep_args,position),offsetof(lie_cuda_attn_prep_args,projected),offsetof(lie_cuda_attn_prep_args,q_scale),offsetof(lie_cuda_attn_prep_args,k_scale),offsetof(lie_cuda_attn_prep_args,i_scale),offsetof(lie_cuda_attn_prep_args,inv_freq),offsetof(lie_cuda_attn_prep_args,rope),offsetof(lie_cuda_attn_prep_args,delta),offsetof(lie_cuda_attn_prep_args,q),offsetof(lie_cuda_attn_prep_args,k),offsetof(lie_cuda_attn_prep_args,v),offsetof(lie_cuda_attn_prep_args,k_scales),offsetof(lie_cuda_attn_prep_args,v_scales),offsetof(lie_cuda_attn_prep_args,iq),offsetof(lie_cuda_attn_prep_args,index_keys),offsetof(lie_cuda_attn_prep_args,status)};
            if(slot==UINT32_MAX)return 27;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 6: {
            static const uint64_t fields[]={sizeof(lie_cuda_qsa_score_args),offsetof(lie_cuda_qsa_score_args,abi_version),offsetof(lie_cuda_qsa_score_args,struct_bytes),offsetof(lie_cuda_qsa_score_args,rows),offsetof(lie_cuda_qsa_score_args,capacity),offsetof(lie_cuda_qsa_score_args,context),offsetof(lie_cuda_qsa_score_args,budget),offsetof(lie_cuda_qsa_score_args,rope_mode),offsetof(lie_cuda_qsa_score_args,section_h),offsetof(lie_cuda_qsa_score_args,section_w),offsetof(lie_cuda_qsa_score_args,epsilon),offsetof(lie_cuda_qsa_score_args,stream),offsetof(lie_cuda_qsa_score_args,position),offsetof(lie_cuda_qsa_score_args,keys),offsetof(lie_cuda_qsa_score_args,pooled),offsetof(lie_cuda_qsa_score_args,queries),offsetof(lie_cuda_qsa_score_args,scale),offsetof(lie_cuda_qsa_score_args,inv_freq),offsetof(lie_cuda_qsa_score_args,rope),offsetof(lie_cuda_qsa_score_args,delta),offsetof(lie_cuda_qsa_score_args,scores),offsetof(lie_cuda_qsa_score_args,pool_status),offsetof(lie_cuda_qsa_score_args,row_status)};
            if(slot==UINT32_MAX)return 22;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 7: {
            static const uint64_t fields[]={sizeof(lie_cuda_qsa_select_args),offsetof(lie_cuda_qsa_select_args,abi_version),offsetof(lie_cuda_qsa_select_args,struct_bytes),offsetof(lie_cuda_qsa_select_args,rows),offsetof(lie_cuda_qsa_select_args,capacity),offsetof(lie_cuda_qsa_select_args,context),offsetof(lie_cuda_qsa_select_args,budget),offsetof(lie_cuda_qsa_select_args,ratio),offsetof(lie_cuda_qsa_select_args,stream),offsetof(lie_cuda_qsa_select_args,position),offsetof(lie_cuda_qsa_select_args,scores),offsetof(lie_cuda_qsa_select_args,ids),offsetof(lie_cuda_qsa_select_args,counts),offsetof(lie_cuda_qsa_select_args,sparse),offsetof(lie_cuda_qsa_select_args,status)};
            if(slot==UINT32_MAX)return 14;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 8: {
            static const uint64_t fields[]={sizeof(lie_cuda_attention_args),offsetof(lie_cuda_attention_args,abi_version),offsetof(lie_cuda_attention_args,struct_bytes),offsetof(lie_cuda_attention_args,rows),offsetof(lie_cuda_attention_args,capacity),offsetof(lie_cuda_attention_args,context),offsetof(lie_cuda_attention_args,bits),offsetof(lie_cuda_attention_args,stream),offsetof(lie_cuda_attention_args,position),offsetof(lie_cuda_attention_args,q),offsetof(lie_cuda_attention_args,k),offsetof(lie_cuda_attention_args,v),offsetof(lie_cuda_attention_args,k_scales),offsetof(lie_cuda_attention_args,v_scales),offsetof(lie_cuda_attention_args,ids),offsetof(lie_cuda_attention_args,counts),offsetof(lie_cuda_attention_args,sparse),offsetof(lie_cuda_attention_args,prep_status),offsetof(lie_cuda_attention_args,selection_status),offsetof(lie_cuda_attention_args,partial_o),offsetof(lie_cuda_attention_args,partial_m),offsetof(lie_cuda_attention_args,partial_l),offsetof(lie_cuda_attention_args,out),offsetof(lie_cuda_attention_args,plan_status),offsetof(lie_cuda_attention_args,chunk_status),offsetof(lie_cuda_attention_args,status)};
            if(slot==UINT32_MAX)return 25;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 9: {
            static const uint64_t fields[]={sizeof(lie_cuda_attn_multi_args),offsetof(lie_cuda_attn_multi_args,abi_version),offsetof(lie_cuda_attn_multi_args,struct_bytes),offsetof(lie_cuda_attn_multi_args,layer),offsetof(lie_cuda_attn_multi_args,tables),offsetof(lie_cuda_attn_multi_args,device_ints),offsetof(lie_cuda_attn_multi_args,device_pointers),offsetof(lie_cuda_attn_multi_args,positions),offsetof(lie_cuda_attn_multi_args,prep),offsetof(lie_cuda_attn_multi_args,index),offsetof(lie_cuda_attn_multi_args,selection),offsetof(lie_cuda_attn_multi_args,attention)};
            if(slot==UINT32_MAX)return 11;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 10: {
            static const uint64_t fields[]={sizeof(lie_test_multi_node),offsetof(lie_test_multi_node,kind),offsetof(lie_test_multi_node,name),offsetof(lie_test_multi_node,grid_x),offsetof(lie_test_multi_node,grid_y),offsetof(lie_test_multi_node,grid_z),offsetof(lie_test_multi_node,block_x),offsetof(lie_test_multi_node,block_y),offsetof(lie_test_multi_node,block_z),offsetof(lie_test_multi_node,dynamic_shared_bytes)};
            if(slot==UINT32_MAX)return 9;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        case 11: {
            static const uint64_t fields[]={sizeof(lie_test_multi_trace),offsetof(lie_test_multi_trace,count),offsetof(lie_test_multi_trace,nodes)};
            if(slot==UINT32_MAX)return 2;
            return slot<sizeof(fields)/sizeof(*fields)?fields[slot]:UINT64_MAX;
        }
        default:return UINT64_MAX;
    }
}
