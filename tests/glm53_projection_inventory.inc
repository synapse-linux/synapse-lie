/* SPDX-License-Identifier: MIT */
/* Host-only projection binding oracle. Names resolve against the captured GGUF
 * catalog, independently of the production role enum/binder and GPU view order.
 * The fixture reads no tensor payload and evaluates no model arithmetic. */
static const lie_gguf_catalog *inventory_catalog;
static const lie_gguf_tensor *projection_expected[809];
static unsigned projection_count,projection_cursor,projection_blocks;
static unsigned projection_planned,projection_invocations,projection_heads;
static unsigned projection_failures,embedding_lookups;
static unsigned projection_types[31],planned_types[31];
static int inventory_prefill,inventory_mha;

static int weight_matches(const lie_glm53_gpu *g,
    const lie_glm53_gpu_buffer *w,const lie_gguf_tensor *t,
    uint32_t type,uint32_t k,uint32_t m,uint32_t banks) {
    const lie_gguf_info *info=lie_gguf_catalog_info(inventory_catalog);
    return info && t && w && g->mapped_host &&
        w->mapped_host==g->mapped_host &&
        w->mapped_offset==info->data_offset+t->offset && w->bytes==t->bytes &&
        t->type==type && t->ne[0]==k && t->ne[1]==m &&
        t->rank==(banks==1?2u:3u) && (banks==1 || t->ne[2]==banks);
}
static void inventory_append(unsigned layer,const char *suffix) {
    char name[256];
    int length=snprintf(name,sizeof(name),"blk.%u.%s",layer,suffix);
    CHECK(length>0 && (size_t)length<sizeof(name));
    CHECK(projection_count<sizeof(projection_expected)/sizeof(projection_expected[0]));
    const lie_gguf_tensor *t=lie_gguf_tensor_find(inventory_catalog,name);
    CHECK(t && t->rank>=2);
    projection_expected[projection_count++]=t;
    CHECK(t->type<31);++planned_types[t->type];
}
static void inventory_begin(lie_glm53_gpu *g,
    const lie_glm53_gpu_buffer *embedding,uint32_t visible,int prefill) {
    if(projection_blocks)CHECK(projection_cursor==projection_count);
    CHECK(weight_matches(g,embedding,
        lie_gguf_tensor_find(inventory_catalog,"token_embd.weight"),8,4096,154880,1));
    ++embedding_lookups;projection_count=projection_cursor=0;
    inventory_prefill=prefill;
    inventory_mha=prefill && block_tokens>16 && visible<=2048;
    /* Semantic projection order, independent of launch grouping. Commuting
     * query/key and gate/up pairs retain descriptor order in this C17 contract.
     * KDA convolutions and pool APE are operators/lookups, not projections.
     * Layer45 belongs to deferred MTP, not the greedy trunk. */
    static const char *const kda[]={
        "kda_q.weight","kda_k.weight","kda_v.weight","kda_f_a.weight",
        "kda_f_b.weight","kda_beta.weight","kda_g_a.weight","kda_g_b.weight",
        "kda_output.weight"
    };
    static const char *const dense[]={
        "ffn_gate.weight","ffn_up.weight","ffn_down.weight"
    };
    static const char *const moe[]={
        "ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight",
        "ffn_gate_inp.weight","ffn_gate_exps.weight","ffn_up_exps.weight",
        "ffn_down_exps.weight"
    };
    for(unsigned layer=0;layer<45;++layer) {
        inventory_append(layer,"hc_attn_fn.weight");
        if(layer%4!=3) {
            for(unsigned i=0;i<sizeof(kda)/sizeof(kda[0]);++i)
                inventory_append(layer,kda[i]);
        } else {
            inventory_append(layer,"attn_q_a.weight");
            inventory_append(layer,"attn_q_b.weight");
            inventory_append(layer,"attn_kv_a_mqa.weight");
            inventory_append(layer,"indexer.attn_k.weight");
            inventory_append(layer,"indexer.pool_gate.weight");
            if(visible>2048) {
                inventory_append(layer,"indexer.attn_q_b.weight");
                inventory_append(layer,"indexer.proj.weight");
            }
            inventory_append(layer,"attn_k_b.weight");
            inventory_append(layer,"attn_v_b.weight");
            inventory_append(layer,"attn_output.weight");
        }
        inventory_append(layer,"hc_ffn_fn.weight");
        const char *const *ff=layer<3?dense:moe;
        unsigned n=layer<3?sizeof(dense)/sizeof(dense[0]):sizeof(moe)/sizeof(moe[0]);
        for(unsigned i=0;i<n;++i)inventory_append(layer,ff[i]);
    }
    CHECK(projection_count==(visible>2048?809u:787u));
    projection_planned+=projection_count;++projection_blocks;
}
static const char *inventory_path(const lie_gguf_tensor *t,int head) {
    if(head)return "lie_glm53_gpu_qwen_matvec";
    if(t->rank==3 && t->ne[2]==64)return inventory_mha?
        "lie_glm53_gpu_dsa_mha_batch":inventory_prefill?
        "lie_glm53_gpu_qwen_heads":"lie_glm53_gpu_qwen_decode_heads";
    int routed=t->rank==3 && t->ne[2]==288;
    int paired=strstr(t->name,".kda_q.weight") || strstr(t->name,".kda_k.weight") ||
        strstr(t->name,".ffn_gate.weight") || strstr(t->name,".ffn_up.weight") ||
        strstr(t->name,".ffn_gate_shexp.weight") || strstr(t->name,".ffn_up_shexp.weight");
    if(inventory_prefill) {
        if(routed)return "lie_glm53_gpu_qwen_routed";
        if(t->type==8)return "lie_glm53_gpu_qwen_dense";
        if(t->type==30)return "lie_glm53_gpu_bf16_batch";
        if(t->type==0 || t->ne[0]==128)return "lie_glm53_gpu_direct_batch";
        return paired?"lie_glm53_gpu_qwen_mmq_group":"lie_glm53_gpu_qwen_mmq";
    }
    if(routed)return "lie_glm53_gpu_qwen_decode_experts";
#if LIE_GLM53_KDA_QKV_DECODE_GROUP
    if(strstr(t->name,".kda_v.weight"))return "lie_glm53_gpu_qwen_matvecs";
#endif
    if(paired)return "lie_glm53_gpu_qwen_matvecs";
    if(strstr(t->name,".hc_attn_fn.weight") || strstr(t->name,".hc_ffn_fn.weight"))
        return "lie_glm53_gpu_hc_decode";
    return t->type==0 || t->type==30?"lie_glm53_gpu_matvec":"lie_glm53_gpu_qwen_matvec";
}
static lie_status inventory_record(lie_glm53_gpu *g,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t banks,
    const char *path,lie_error *e) {
    CHECK(projection_blocks);
    int head=projection_cursor==projection_count;
    const lie_gguf_tensor *t=head?
        lie_gguf_tensor_find(inventory_catalog,"output.weight"):
        projection_expected[projection_cursor];
    if(!weight_matches(g,w,t,type,k,m,banks) || (head && projection_heads) ||
       strcmp(path,inventory_path(t,head))) {
        ++projection_failures;
        const char *actual_name="unmapped tensor";
        if(g && w && g->mapped_host && w->mapped_host==g->mapped_host) {
            const lie_gguf_info *info=lie_gguf_catalog_info(inventory_catalog);
            uint64_t offset=w->mapped_offset>=info->data_offset?
                w->mapped_offset-info->data_offset:UINT64_MAX;
            for(uint32_t i=0;i<info->tensor_count;++i) {
                const lie_gguf_tensor *candidate=lie_gguf_tensor_at(inventory_catalog,i);
                if(candidate->offset==offset) {actual_name=candidate->name;break;}
            }
        }
        if(e)snprintf(e->message,sizeof(e->message),
            "Unexpected mock projection binding at %u/%u: got %.55s via %.30s; expected %.55s via %.30s",
            projection_cursor,projection_count,actual_name,
            path,t?t->name:"missing",t?inventory_path(t,head):"missing");
        return LIE_BACKEND_FAILED;
    }
    if(head)++projection_heads;else ++projection_cursor;
    CHECK(type<31);++projection_types[type];
    ++projection_invocations;return LIE_OK;
}
#define WEIGHT(w,type,k,m,banks) do { \
    lie_status st=inventory_record(g,(w),(type),(k),(m),(banks),__func__,e); \
    if(st!=LIE_OK)return st; \
} while(0)
static void inventory_complete(unsigned blocks,unsigned heads) {
    CHECK(projection_blocks==blocks && embedding_lookups==blocks);
    CHECK(projection_cursor==projection_count && projection_heads==heads);
    CHECK(!projection_failures && projection_invocations==projection_planned+heads);
    for(unsigned i=0;i<31;++i)CHECK(projection_types[i]==planned_types[i]+(i==8?heads:0));
    fprintf(stderr,"Projection catalog bindings: %u blocks, %u exact tensors, %u final head; no arithmetic\n",
        blocks,projection_invocations,heads);
}
static void inventory_reset(void) {
    projection_count=projection_cursor=projection_blocks=projection_planned=0;
    projection_invocations=projection_heads=projection_failures=embedding_lookups=0;
    memset(projection_types,0,sizeof(projection_types));
    memset(planned_types,0,sizeof(planned_types));inventory_prefill=0;
}
static lie_glm53_gpu_buffer *fixture_weight(const char *name) {
    const lie_gguf_tensor *t=lie_gguf_tensor_find(inventory_catalog,name);
    CHECK(t && fixture_gpu);
    for(lie_glm53_gpu_buffer *b=fixture_gpu->buffers;b;b=b->next)
        if(weight_matches(fixture_gpu,b,t,t->type,(uint32_t)t->ne[0],
            (uint32_t)t->ne[1],t->rank==3?(uint32_t)t->ne[2]:1))return b;
    CHECK(0);return NULL;
}
