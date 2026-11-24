/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_model.h"
#include "deepseek41_engram_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>

struct lie_deepseek41_model_metadata {
    lie_gguf_file *file;
    lie_deepseek41_config config;
    lie_deepseek41_gguf_catalog catalog;
    lie_gguf_stats stats;
    lie_deepseek41_expert_sources *sources;
};

static lie_status fail(lie_error *error,lie_status status,const char *format,...){
    if(error){
        va_list args;va_start(args,format);
        vsnprintf(error->message,sizeof(error->message),format,args);va_end(args);
    }
    return status;
}

void lie_deepseek41_model_metadata_info_init(lie_deepseek41_model_metadata_info *out){
    if(out)*out=(lie_deepseek41_model_metadata_info){
        .abi_version=LIE_DEEPSEEK41_MODEL_METADATA_ABI,.struct_bytes=sizeof(*out)};
}

lie_status lie_deepseek41_model_metadata_open(const char *path,uint64_t model_domain,
        uint64_t descriptor_budget_bytes,lie_deepseek41_model_metadata **out,lie_error *error){
    if(error)error->message[0]=0;
    if(!path||!*path||!model_domain||!descriptor_budget_bytes||!out||*out)
        return fail(error,LIE_INVALID,"Invalid DeepSeek V4.1 metadata owner arguments");
    lie_deepseek41_model_metadata *owner=calloc(1,sizeof(*owner));
    if(!owner)return fail(error,LIE_RESOURCE_LIMIT,"Cannot allocate DeepSeek V4.1 metadata owner");
    lie_status status=lie_gguf_open(path,&owner->file,error);
    if(status==LIE_OK)status=lie_deepseek41_gguf_config_read(owner->file,&owner->config,error);
    if(status==LIE_OK)status=lie_deepseek41_gguf_catalog_read(owner->file,&owner->catalog,error);
    if(status==LIE_OK)status=lie_gguf_file_stats(owner->file,&owner->stats,error);
    if(status==LIE_OK)status=lie_deepseek41_expert_sources_open(owner->file,model_domain,
        descriptor_budget_bytes,&owner->sources,error);
    if(status==LIE_OK)status=lie_gguf_file_check(owner->file,error);
    if(status!=LIE_OK){
        lie_deepseek41_expert_sources_close(&owner->sources);
        lie_gguf_close(&owner->file);free(owner);return status;
    }
    *out=owner;
    return LIE_OK;
}

lie_status lie_deepseek41_model_metadata_snapshot(const lie_deepseek41_model_metadata *owner,
        lie_deepseek41_model_metadata_info *out,lie_error *error){
    if(error)error->message[0]=0;
    if(!owner||!owner->file||!owner->sources||!out||
       out->abi_version!=LIE_DEEPSEEK41_MODEL_METADATA_ABI||out->struct_bytes!=sizeof(*out))
        return fail(error,LIE_INVALID,"Invalid DeepSeek V4.1 metadata snapshot");
    lie_status status=lie_gguf_file_check(owner->file,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_expert_sources_info sources={0};
    status=lie_deepseek41_expert_sources_snapshot(owner->sources,&sources,error);
    if(status!=LIE_OK)return status;
    if(sources.model_domain==0||sources.file_bytes!=owner->stats.file_bytes||
       sources.layers!=owner->config.layers||sources.experts_per_layer!=owner->config.experts||
       sources.top_k!=owner->config.experts_per_token)
        return fail(error,LIE_INVALID,"DeepSeek V4.1 metadata and pinned expert source owner disagree");
    lie_deepseek41_model_metadata_info candidate={
        .abi_version=LIE_DEEPSEEK41_MODEL_METADATA_ABI,.struct_bytes=sizeof(candidate),
        .model_domain=sources.model_domain,.config=owner->config,.catalog=&owner->catalog,
        .gguf=owner->stats,.expert_sources=sources};
    *out=candidate;
    return LIE_OK;
}

lie_status lie_deepseek41_model_weight_layout(const lie_deepseek41_model_metadata *owner,
    lie_deepseek41_weight_layout *out, lie_error *error)
{
    if (!owner || !out)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 weight layout arguments");
    lie_status status = lie_gguf_file_check(owner->file, error);
    if (status != LIE_OK) return status;
    const lie_deepseek41_tensor *tables = owner->catalog.engram_embeddings;
    const lie_gguf_tensor_info *first = tables[0].info;
    const lie_gguf_tensor_info *second = tables[1].info;
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || first->data_offset % (uint64_t)page ||
        second->data_offset < first->data_offset ||
        first->data_bytes > second->data_offset - first->data_offset)
        return fail(error, LIE_INVALID, "DeepSeek V4.1 Engram tables are not in a page-aligned disk region");
    for (size_t index = 0; index < owner->stats.tensor_count; ++index) {
        if (index == tables[0].index || index == tables[1].index) continue;
        const lie_gguf_tensor_info *tensor = lie_gguf_file_tensor_at(owner->file, index);
        if (!tensor || tensor->data_offset > first->data_offset ||
            tensor->data_bytes > first->data_offset - tensor->data_offset)
            return fail(error, LIE_INVALID, "DeepSeek V4.1 model weight overlaps the disk-only Engram region");
    }
    const lie_deepseek41_weight_layout layout = {
        .resident_limit = first->data_offset,
        .engram = {
            {first->data_offset, first->data_bytes, first->dimensions[1]},
            {second->data_offset, second->data_bytes, second->dimensions[1]}
        }
    };
    *out = layout;
    return LIE_OK;
}

lie_status lie_deepseek41_model_tokenizer_open(const lie_deepseek41_model_metadata *owner,
        uint64_t memory_budget_bytes,lie_deepseek41_tokenizer **out,lie_error *error){
    if(error)error->message[0]=0;
    if(!owner||!owner->file||!out||*out||!memory_budget_bytes)
        return fail(error,LIE_INVALID,"Invalid DeepSeek V4.1 model tokenizer arguments");
    lie_status status=lie_gguf_file_check(owner->file,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_tokenizer *tokenizer=NULL;
    status=lie_deepseek41_tokenizer_open(owner->file,owner->config.vocabulary,
        memory_budget_bytes,&tokenizer,error);
    if(status!=LIE_OK)return status;
    status=lie_gguf_file_check(owner->file,error);
    if(status!=LIE_OK){lie_deepseek41_tokenizer_close(&tokenizer);return status;}
    *out=tokenizer;
    return LIE_OK;
}

lie_status lie_deepseek41_model_engram_open(const lie_deepseek41_model_metadata *owner,
    const lie_row_reader_options *options, lie_deepseek41_engram **out, lie_error *error) {
    if (error)
        error->message[0] = 0;
    if (!owner || !options || !out || *out ||
        options->abi_version != LIE_ROW_READER_ABI || options->struct_bytes != sizeof(*options))
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 Engram arguments");
    lie_deepseek41_weight_layout layout;
    lie_status status = lie_deepseek41_model_weight_layout(owner, &layout, error);
    if (status != LIE_OK)
        return status;
    return lie_deepseek41_engram_create(owner->file, &owner->config, &layout, options, out, error);
}

void lie_deepseek41_model_metadata_close(lie_deepseek41_model_metadata **ptr){
    if(!ptr||!*ptr)return;
    lie_deepseek41_model_metadata *owner=*ptr;*ptr=NULL;
    lie_deepseek41_expert_sources_close(&owner->sources);
    lie_gguf_close(&owner->file);
    free(owner);
}
