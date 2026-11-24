/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_model.h"
#include "lie/deepseek41_resident.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static void json_string(const char *value){
    putchar('"');
    for(const unsigned char *p=(const unsigned char *)value;*p;++p){
        switch(*p){
        case '"':fputs("\\\"",stdout);break;
        case '\\':fputs("\\\\",stdout);break;
        case '\b':fputs("\\b",stdout);break;
        case '\f':fputs("\\f",stdout);break;
        case '\n':fputs("\\n",stdout);break;
        case '\r':fputs("\\r",stdout);break;
        case '\t':fputs("\\t",stdout);break;
        default:if(*p<0x20)printf("\\u%04x",(unsigned)*p);else putchar(*p);break;
        }
    }
    putchar('"');
}

static void print_expert_plan(const lie_deepseek41_expert_operand_plan *plan){
    printf("{\"layer\":%u,\"expert\":%u,\"parts\":[",plan->layer,plan->expert);
    for(uint32_t i=0;i<plan->part_count;++i){
        const lie_deepseek41_expert_part_plan *p=&plan->part[i];
        if(i)putchar(',');
        printf("{\"type\":%u,\"block_elements\":%u,\"block_bytes\":%u,"
               "\"rows\":%llu,\"columns\":%llu,\"offset\":%llu,\"bytes\":%llu}",
               p->type,p->block_elements,p->block_bytes,
               (unsigned long long)p->rows,(unsigned long long)p->columns,
               (unsigned long long)p->offset,(unsigned long long)p->bytes);
    }
    fputs("]}",stdout);
}

int main(int argc,char **argv){
    if(argc!=2){
        fputs("Usage: deepseek41-gguf-inspect MODEL.gguf\n",stderr);
        return 64;
    }
    lie_error error={{0}};
    lie_deepseek41_model_metadata *model = NULL;
    lie_deepseek41_model_metadata_info info;
    lie_deepseek41_model_metadata_info_init(&info);
    lie_deepseek41_expert_operand_plan first_expert, last_expert;
    lie_deepseek41_weight_layout layout;
    lie_deepseek41_resident_plan *resident = NULL;
    lie_deepseek41_tokenizer *tokenizer = NULL;
    const uint64_t budget = UINT64_C(64) * 1024 * 1024;
    lie_status status = lie_deepseek41_model_metadata_open(
        argv[1], UINT64_C(0x44533431), budget, &model, &error);
    if (status == LIE_OK)
        status = lie_deepseek41_model_metadata_snapshot(model, &info, &error);
    if (status == LIE_OK)
        status = lie_deepseek41_expert_plan(info.catalog, 0, &first_expert, &error);
    if (status == LIE_OK)
        status = lie_deepseek41_expert_plan(info.catalog, info.expert_sources.source_count - 1,
                                           &last_expert, &error);
    if (status == LIE_OK)
        status = lie_deepseek41_model_weight_layout(model, &layout, &error);
    if (status == LIE_OK)
        status = lie_deepseek41_resident_plan_open(model, &resident, &error);
    if (status == LIE_OK)
        status = lie_deepseek41_model_tokenizer_open(model, budget, &tokenizer, &error);
    if(status!=LIE_OK){
        fputs("{\"status\":\"rejected\",\"error\":",stdout);
        json_string(error.message[0]?error.message:"GGUF metadata admission failed");
        puts("}");
        lie_deepseek41_tokenizer_close(&tokenizer);
        lie_deepseek41_resident_plan_close(&resident);
        lie_deepseek41_model_metadata_close(&model);
        return 2;
    }
    const lie_deepseek41_config *c = &info.config;
    const lie_gguf_stats stats = info.gguf;
    const lie_deepseek41_expert_sources_info source_info = info.expert_sources;
    const lie_deepseek41_resident_sizes fixed = lie_deepseek41_resident_plan_sizes(resident);
    printf("{\"status\":\"accepted\",\"architecture\":\"deepseek4.1flash\","
           "\"version\":%u,\"file_bytes\":%llu,\"header_bytes\":%llu,"
           "\"tensor_count\":%llu,\"metadata_count\":%llu,"
           "\"layers\":%u,\"hidden\":%u,\"vocabulary\":%u,"
           "\"expert_width\":%u,\"experts\":%u,\"experts_per_token\":%u,"
           "\"shared_experts\":%u,\"context\":%u,\"catalog_abi\":%u,"
           "\"source_count\":%u,\"representation_count\":%u,"
           "\"routed_encoded_bytes\":%llu,\"other_encoded_bytes\":%llu,"
           "\"descriptor_metadata_bytes\":%llu,\"expert_plans\":[",
           stats.version,(unsigned long long)stats.file_bytes,
           (unsigned long long)stats.header_bytes,
           (unsigned long long)stats.tensor_count,
           (unsigned long long)stats.metadata_count,c->layers,c->hidden,
           lie_deepseek41_tokenizer_vocab_size(tokenizer),c->expert_width,c->experts,c->experts_per_token,
           c->shared_experts,c->context,info.catalog->abi_version,source_info.source_count,
           source_info.representation_count,(unsigned long long)source_info.routed_encoded_bytes,
           (unsigned long long)source_info.other_encoded_bytes,
           (unsigned long long)source_info.descriptor_metadata_bytes);
    print_expert_plan(&first_expert);
    putchar(',');
    print_expert_plan(&last_expert);
    printf("],\"resident_limit\":%llu,\"disk_engram_bytes\":%llu,"
           "\"fixed_tensors\":%zu,\"fixed_payload_bytes\":%zu,\"fixed_arena_bytes\":%zu}\n",
           (unsigned long long)layout.resident_limit,
           (unsigned long long)(layout.engram[0].bytes + layout.engram[1].bytes),
           fixed.tensors, fixed.payload_bytes, fixed.arena_bytes);
    lie_deepseek41_tokenizer_close(&tokenizer);
    lie_deepseek41_resident_plan_close(&resident);
    lie_deepseek41_model_metadata_close(&model);
    return 0;
}
