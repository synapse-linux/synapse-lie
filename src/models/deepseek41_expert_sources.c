/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_expert_sources.h"
#include "deepseek41_expert_sources_internal.h"
#include "lie/weights.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_deepseek41_expert_sources {
    lie_deepseek41_expert_sources_info info;
    lie_weight_file *file;
    lie_deepseek41_expert_source_format *formats;
    lie_expert_source *sources;
};
_Static_assert(_Alignof(lie_deepseek41_expert_sources)>=_Alignof(lie_expert_source),"Source tail alignment");
_Static_assert(_Alignof(lie_deepseek41_expert_sources)>=_Alignof(lie_deepseek41_expert_source_format),"Format tail alignment");
_Static_assert(sizeof(lie_expert_source)%_Alignof(lie_deepseek41_expert_source_format)==0,"Format array offset alignment");

static lie_status fail(lie_error *error,lie_status status,const char *message){
    if(error)snprintf(error->message,sizeof(error->message),"%s",message);
    return status;
}
static int add_u64(uint64_t *value,uint64_t addend){
    if(addend>UINT64_MAX-*value)return 0;
    *value+=addend;return 1;
}
static int multiply_u64(uint64_t a,uint64_t b,uint64_t *out){
    if(b&&a>UINT64_MAX/b)return 0;
    *out=a*b;return 1;
}
static lie_deepseek41_expert_source_format source_format(
        const lie_deepseek41_expert_operand_plan *plan){
    lie_deepseek41_expert_source_format result={0};
    for(uint32_t i=0;i<LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS;++i){
        const lie_deepseek41_expert_part_plan *part=&plan->part[i];
        result.part[i]=(lie_deepseek41_expert_source_part_format){
            .type=part->type,.block_elements=part->block_elements,.block_bytes=part->block_bytes,
            .rows=part->rows,.columns=part->columns,.bytes=part->bytes};
    }
    return result;
}
static int same_format(const lie_deepseek41_expert_source_format *a,
                       const lie_deepseek41_expert_source_format *b){
    for(uint32_t i=0;i<LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS;++i){
        const lie_deepseek41_expert_source_part_format *x=&a->part[i],*y=&b->part[i];
        if(x->type!=y->type||x->block_elements!=y->block_elements||x->block_bytes!=y->block_bytes||
           x->rows!=y->rows||x->columns!=y->columns||x->bytes!=y->bytes)return 0;
    }
    return 1;
}
static lie_status layer_formats(const lie_deepseek41_gguf_catalog *catalog,
        lie_deepseek41_expert_source_format formats[LIE_DEEPSEEK41_LAYERS],
        uint32_t ids[LIE_DEEPSEEK41_LAYERS],uint32_t *format_count,lie_error *error){
    const lie_deepseek41_config *config=&catalog->config;
    *format_count=0;
    if(config->layers!=LIE_DEEPSEEK41_LAYERS||!config->experts||
       config->experts>LIE_EXPERT_CACHE_MAX_SOURCES/config->layers)
        return fail(error,LIE_INVALID,"DeepSeek V4.1 expert source geometry exceeds cache bounds");
    for(uint32_t layer=0;layer<config->layers;++layer){
        const uint32_t key=layer*config->experts;
        lie_deepseek41_expert_operand_plan plan={0};
        lie_status status=lie_deepseek41_expert_plan(catalog,key,&plan,error);
        if(status!=LIE_OK)return status;
        if(plan.layer!=layer||plan.expert!=0||plan.part_count!=LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS)
            return fail(error,LIE_INVALID,"DeepSeek V4.1 expert source plan key changed");
        lie_deepseek41_expert_source_format candidate=source_format(&plan);
        uint32_t at=0;
        while(at<*format_count&&!same_format(&formats[at],&candidate))++at;
        if(at==*format_count){formats[at]=candidate;++*format_count;}
        ids[layer]=at+1;
    }
    return LIE_OK;
}

lie_status lie_deepseek41_expert_sources_build(
        const lie_deepseek41_gguf_catalog *catalog,const lie_gguf_stats *stats,int source_fd,
        uint64_t model_domain,uint64_t budget,lie_deepseek41_expert_sources **out,lie_error *error){
    if(error)error->message[0]=0;
    if(!catalog||!stats||source_fd<0||!model_domain||!budget||!out||*out||
       catalog->abi_version!=LIE_DEEPSEEK41_GGUF_ABI||catalog->struct_bytes!=sizeof(*catalog)||
       !stats->file_bytes)
        return fail(error,LIE_INVALID,"Invalid DeepSeek V4.1 expert source admission");
    lie_deepseek41_expert_source_format formats[LIE_DEEPSEEK41_LAYERS]={0};
    uint32_t layer_ids[LIE_DEEPSEEK41_LAYERS]={0},format_count=0;
    lie_status status=layer_formats(catalog,formats,layer_ids,&format_count,error);
    if(status!=LIE_OK)return status;
    const uint64_t layers=catalog->config.layers,experts=catalog->config.experts;
    uint64_t source_count=0,source_bytes=0,format_bytes=0,allocation=sizeof(lie_deepseek41_expert_sources);
    if(!multiply_u64(layers,experts,&source_count)||source_count>UINT32_MAX||
       source_count>LIE_EXPERT_CACHE_MAX_SOURCES||
       !multiply_u64(source_count,sizeof(lie_expert_source),&source_bytes)||
       !multiply_u64(format_count,sizeof(lie_deepseek41_expert_source_format),&format_bytes)||
       !add_u64(&allocation,source_bytes)||!add_u64(&allocation,format_bytes)||
       allocation>SIZE_MAX||allocation>budget)
        return fail(error,LIE_RESOURCE_LIMIT,"DeepSeek V4.1 source descriptors exceed the explicit metadata budget");
    uint64_t expected_routed_bytes=0;
    for(uint32_t layer=0;layer<(uint32_t)layers;++layer){
        const lie_deepseek41_expert_source_format *format=&formats[layer_ids[layer]-1];
        for(uint32_t part=0;part<LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS;++part){
            uint64_t layer_bytes=0;
            if(!multiply_u64(format->part[part].bytes,experts,&layer_bytes)||
               !add_u64(&expected_routed_bytes,layer_bytes))
                return fail(error,LIE_RESOURCE_LIMIT,"DeepSeek V4.1 routed source accounting overflow");
        }
    }
    if(!expected_routed_bytes||expected_routed_bytes>stats->encoded_tensor_bytes)
        return fail(error,LIE_INVALID,"DeepSeek V4.1 routed descriptors exceed GGUF encoded tensor extents");
    lie_deepseek41_expert_sources *owner=calloc(1,(size_t)allocation);
    if(!owner)return fail(error,LIE_RESOURCE_LIMIT,"Cannot allocate bounded DeepSeek V4.1 expert sources");
    owner->sources=(lie_expert_source *)(owner+1);
    owner->formats=(lie_deepseek41_expert_source_format *)((unsigned char *)owner->sources+(size_t)source_bytes);
    for(uint32_t i=0;i<format_count;++i)owner->formats[i]=formats[i];
    owner->info=(lie_deepseek41_expert_sources_info){
        .abi_version=LIE_DEEPSEEK41_EXPERT_SOURCES_ABI,.struct_bytes=sizeof(owner->info),
        .model_domain=model_domain,.file_bytes=stats->file_bytes,.layers=(uint32_t)layers,
        .experts_per_layer=(uint32_t)experts,.top_k=catalog->config.experts_per_token,
        .source_count=(uint32_t)source_count,.part_count=LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS,
        .representation_count=format_count,.sources=owner->sources,.representations=owner->formats,
        .descriptor_metadata_bytes=allocation};
    status=lie_weight_file_reference_fd(source_fd,&owner->file,error);
    if(status!=LIE_OK)goto failed;
    for(uint32_t layer=0;layer<(uint32_t)layers;++layer){
        for(uint32_t expert=0;expert<(uint32_t)experts;++expert){
            const uint32_t key=layer*(uint32_t)experts+expert;
            lie_deepseek41_expert_operand_plan plan={0};
            status=lie_deepseek41_expert_plan(catalog,key,&plan,error);
            if(status!=LIE_OK)goto failed;
            if(plan.layer!=layer||plan.expert!=expert||plan.part_count!=LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS){
                status=fail(error,LIE_INVALID,"DeepSeek V4.1 expert source order changed");goto failed;
            }
            const lie_deepseek41_expert_source_format candidate=source_format(&plan);
            if(!same_format(&owner->formats[layer_ids[layer]-1],&candidate)){
                status=fail(error,LIE_INVALID,"DeepSeek V4.1 expert format changes within a layer");goto failed;
            }
            lie_expert_source *source=owner->sources+(size_t)key;
            source->layer=layer;source->expert=expert;source->representation=layer_ids[layer];
            for(uint32_t part=0;part<LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS;++part){
                status=lie_weight_source_range(owner->file,plan.part[part].offset,
                    plan.part[part].bytes,&source->part[part],error);
                if(status!=LIE_OK)goto failed;
                if(!add_u64(&owner->info.routed_encoded_bytes,plan.part[part].bytes)){
                    status=fail(error,LIE_RESOURCE_LIMIT,"DeepSeek V4.1 routed source accounting overflow");goto failed;
                }
            }
        }
    }
    if(lie_weight_source_file_bytes(&owner->sources[0].part[0])!=stats->file_bytes||
       owner->info.routed_encoded_bytes!=expected_routed_bytes||
       owner->info.routed_encoded_bytes>stats->encoded_tensor_bytes){
        status=fail(error,LIE_INVALID,"DeepSeek V4.1 source owner disagrees with pinned GGUF extents");goto failed;
    }
    status=lie_weight_source_check(&owner->sources[0].part[0],error);
    if(status!=LIE_OK)goto failed;
    owner->info.other_encoded_bytes=stats->encoded_tensor_bytes-owner->info.routed_encoded_bytes;
    *out=owner;
    return LIE_OK;
failed:
    lie_deepseek41_expert_sources_close(&owner);
    return status;
}

lie_status lie_deepseek41_expert_sources_open(const lie_gguf_file *file,uint64_t domain,
        uint64_t budget,lie_deepseek41_expert_sources **out,lie_error *error){
    if(error)error->message[0]=0;
    if(!file||!domain||!budget||!out||*out)
        return fail(error,LIE_INVALID,"Invalid DeepSeek V4.1 expert source arguments");
    lie_status status=lie_gguf_file_check(file,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_gguf_catalog catalog={0};
    status=lie_deepseek41_gguf_catalog_read(file,&catalog,error);
    if(status!=LIE_OK)return status;
    lie_gguf_stats stats={0};
    status=lie_gguf_file_stats(file,&stats,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_expert_sources *owner=NULL;
    status=lie_deepseek41_expert_sources_build(&catalog,&stats,lie_gguf_file_fd(file),
        domain,budget,&owner,error);
    if(status!=LIE_OK)return status;
    status=lie_gguf_file_check(file,error);
    if(status!=LIE_OK){lie_deepseek41_expert_sources_close(&owner);return status;}
    *out=owner;
    return LIE_OK;
}

void lie_deepseek41_expert_sources_close(lie_deepseek41_expert_sources **ptr){
    if(!ptr||!*ptr)return;
    lie_deepseek41_expert_sources *owner=*ptr;*ptr=NULL;
    lie_weight_close(&owner->file);
    free(owner);
}

lie_status lie_deepseek41_expert_sources_snapshot(const lie_deepseek41_expert_sources *owner,
        lie_deepseek41_expert_sources_info *out,lie_error *error){
    if(error)error->message[0]=0;
    if(!owner||!out||!owner->sources||!owner->file||!owner->info.source_count)
        return fail(error,LIE_INVALID,"Missing DeepSeek V4.1 expert source snapshot");
    lie_status status=lie_weight_source_check(&owner->sources[0].part[0],error);
    if(status!=LIE_OK)return status;
    *out=owner->info;
    return LIE_OK;
}

lie_status lie_deepseek41_region_resources_bind(
        const lie_deepseek41_expert_sources_info *sources,
        const lie_region_resources *admission,lie_region_resources *out,lie_error *error){
    if(error)error->message[0]=0;
    if(!sources||!admission||!out||
       sources->abi_version!=LIE_DEEPSEEK41_EXPERT_SOURCES_ABI||
       sources->struct_bytes!=sizeof(*sources)||sources->layers!=LIE_DEEPSEEK41_LAYERS||
       sources->experts_per_layer!=384u||sources->top_k!=6u||
       sources->source_count!=sources->layers*sources->experts_per_layer||
       sources->source_count>LIE_EXPERT_CACHE_MAX_SOURCES||
       sources->part_count!=LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS||
       !sources->model_domain||!sources->file_bytes||!sources->routed_encoded_bytes||
       !sources->descriptor_metadata_bytes||!sources->representation_count||
       sources->representation_count>sources->layers||!sources->sources||!sources->representations)
        return fail(error,LIE_INVALID,"Invalid pinned DeepSeek V4.1 source metadata for common-core binding");
    if(admission->abi_version!=LIE_REGION_EXECUTION_ABI||
       admission->struct_bytes!=sizeof(*admission)||admission->catalogue||
       admission->source_count||admission->part_count||admission->model_domain||
       !admission->max_keys||admission->max_keys>LIE_EXPERT_CACHE_MAX_SOURCES||
       !admission->max_calls||!admission->minimum_live_bundles||
       admission->minimum_live_bundles>sources->source_count||
       (admission->topology!=LIE_EXPERT_TOPOLOGY_UNIFIED&&
        admission->topology!=LIE_EXPERT_TOPOLOGY_DISCRETE)||
       !admission->recommended_bytes||!admission->available_bytes||
       !admission->host_metadata_budget||!admission->host_staging_budget||
       admission->memory.abi_version!=LIE_EXPERT_CACHE_ABI||
       admission->memory.struct_bytes!=sizeof(admission->memory)||
       !admission->memory.allocate||!admission->memory.release||!admission->memory.copy||
       !admission->memory.record_consumer||!admission->memory.poll||
       !admission->memory.release_event||!admission->memory.drain||
       admission->seed_count>sources->source_count||
       (admission->seed_count&&!admission->seed_keys)||
       admission->resident_layer_count>sources->layers||
       (admission->resident_layer_count&&!admission->resident_layers)||
       admission->automatic_resident_layers>admission->resident_layer_count)
        return fail(error,LIE_INVALID,"Invalid unbound common-core resource envelope for DeepSeek V4.1");
    static const uint32_t expected_type[LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS]={
        LIE_GGUF_IQ2_XXS,LIE_GGUF_IQ2_XXS,LIE_GGUF_Q2_K};
    static const uint64_t expected_rows[LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS]={2304,2304,5120};
    static const uint64_t expected_columns[LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS]={5120,5120,2304};
    for(uint32_t representation=0;representation<sources->representation_count;++representation){
        const lie_deepseek41_expert_source_format *format=sources->representations+representation;
        for(uint32_t part=0;part<LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS;++part){
            const lie_deepseek41_expert_source_part_format *f=&format->part[part];
            uint32_t elements=0,bytes=0;
            lie_status status=lie_gguf_type_geometry(f->type,&elements,&bytes,error);
            if(status!=LIE_OK||f->type!=expected_type[part]||f->block_elements!=elements||
               f->block_bytes!=bytes||f->rows!=expected_rows[part]||
               f->columns!=expected_columns[part]||!f->bytes||
               (f->rows*f->columns)%elements||
               f->bytes!=(f->rows*f->columns/elements)*bytes)
                return fail(error,LIE_INVALID,"DeepSeek V4.1 source representation differs from the pinned routed geometry");
        }
    }
    const lie_weight_file *file=sources->sources[0].part[0].file;
    if(!file||lie_weight_source_file_bytes(&sources->sources[0].part[0])!=sources->file_bytes)
        return fail(error,LIE_INVALID,"DeepSeek V4.1 source file extent changed before common-core binding");
    for(uint32_t key=0;key<sources->source_count;++key){
        const lie_expert_source *source=sources->sources+key;
        if(source->layer!=key/sources->experts_per_layer||
           source->expert!=key%sources->experts_per_layer||!source->representation||
           source->representation>sources->representation_count)
            return fail(error,LIE_INVALID,"DeepSeek V4.1 source key order is invalid for common-core binding");
        const lie_deepseek41_expert_source_format *format=
            sources->representations+(source->representation-1u);
        for(uint32_t part=0;part<LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS;++part){
            const lie_weight_source *range=source->part+part;
            const lie_deepseek41_expert_source_part_format *f=format->part+part;
            if(range->file!=file||!range->bytes||range->bytes!=f->bytes||
               range->offset>sources->file_bytes||range->bytes>sources->file_bytes-range->offset)
                return fail(error,LIE_INVALID,"DeepSeek V4.1 source range is outside the pinned file or representation");
        }
    }
    for(uint32_t i=0;i<admission->seed_count;++i)
        if(admission->seed_keys[i]>=sources->source_count)
            return fail(error,LIE_INVALID,"DeepSeek V4.1 seed key is outside the source catalogue");
    for(uint32_t i=0;i<admission->resident_layer_count;++i)
        if(admission->resident_layers[i]>=sources->layers||
           (i&&admission->resident_layers[i]<=admission->resident_layers[i-1]))
            return fail(error,LIE_INVALID,"DeepSeek V4.1 resident-layer catalogue is invalid");
    lie_region_resources candidate=*admission;
    candidate.catalogue=sources->sources;
    candidate.source_count=sources->source_count;
    candidate.part_count=sources->part_count;
    candidate.model_domain=sources->model_domain;
    *out=candidate;
    return LIE_OK;
}
