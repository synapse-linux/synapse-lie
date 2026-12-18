/* SPDX-License-Identifier: MIT */
#include "lie/qwen_matrix.h"
#include "lie/qwen_hc_up_tile12.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Qwen output binding failed at %d: %s\n", __LINE__, #x); return 1; } } while (0)
typedef struct { unsigned char bytes[512]; size_t count; } buffer;
static void number(buffer *b, uint64_t value, size_t width) {
    for (size_t i=0; i<width; ++i) b->bytes[b->count++] = (unsigned char)(value >> (8*i));
}
static void string(buffer *b, const char *value) {
    size_t n = strlen(value); number(b,n,8);
    memcpy(b->bytes+b->count,value,n); b->count+=n;
}
static void tensor(buffer *b, const char *name, uint64_t k, uint64_t m,
                   uint32_t type, uint64_t offset) {
    string(b,name); number(b,2,4); number(b,k,8); number(b,m,8);
    number(b,type,4); number(b,offset,8);
}
static int check(uint32_t type, uint64_t k, uint64_t m, int separate,
                 lie_status expected) {
    buffer b={0}; memcpy(b.bytes,"GGUF",4); b.count=4;
    number(&b,3,4); number(&b,separate?2:1,8); number(&b,0,8);
    tensor(&b,"token_embd.weight",256,256,0,0);
    if (separate) tensor(&b,"output.weight",k,m,type,262144);
    lie_gguf_catalog *catalog=NULL; lie_error error={{0}};
    lie_status parsed=lie_gguf_catalog_parse(b.bytes,b.count,400000,&catalog,&error);
    if (parsed!=LIE_OK) fprintf(stderr,"GGUF fixture: %s\n",error.message);
    CHECK(parsed==LIE_OK);
    lie_qwen_output_binding output={0};
    CHECK(lie_qwen_bind_output(catalog,&output,&error)==expected);
    if (expected==LIE_OK) {
        CHECK(output.k==256 && output.m==256 && output.storage_type==type);
        CHECK(output.tied_embedding==!separate);
        lie_qwen_output_route route=LIE_QWEN_OUTPUT_Q8_VEC;
        lie_status routed=lie_qwen_output_c1_route(&output,&route,&error);
        if (type==14) CHECK(routed==LIE_UNSUPPORTED && route==0);
        else CHECK(routed==LIE_OK && route==
                   (type==8?LIE_QWEN_OUTPUT_Q8_VEC:LIE_QWEN_OUTPUT_SMALL_GEMM));
    } else CHECK(output.k==0 && output.m==0);
    lie_gguf_catalog_close(&catalog);
    return 0;
}
static int split_output(void) {
    buffer a={0}, b={0};
    buffer *parts[]={&a,&b};
    for (unsigned i=0;i<2;++i) {
        memcpy(parts[i]->bytes,"GGUF",4); parts[i]->count=4;
        number(parts[i],3,4); number(parts[i],1,8); number(parts[i],0,8);
    }
    tensor(&a,"token_embd.weight",256,256,LIE_GGUF_F32,0);
    tensor(&b,"output.weight",256,256,LIE_GGUF_Q8_0,0);
    lie_gguf_catalog *embedding=NULL,*head=NULL;
    lie_error error={{0}}; lie_qwen_output_binding out={0};
    CHECK(lie_gguf_catalog_parse(a.bytes,a.count,400000,&embedding,&error)==LIE_OK);
    CHECK(lie_gguf_catalog_parse(b.bytes,b.count,400000,&head,&error)==LIE_OK);
    const lie_gguf_tensor *input=lie_gguf_tensor_find(embedding,"token_embd.weight");
    const lie_gguf_tensor *output=lie_gguf_tensor_find(head,"output.weight");
    CHECK(lie_qwen_bind_output_tensors(input,output,&out,&error)==LIE_OK);
    CHECK(out.k==256 && out.m==256 && out.storage_type==LIE_GGUF_Q8_0 && !out.tied_embedding);
    lie_gguf_tensor bad=*output; bad.ne[1]=128;
    CHECK(lie_qwen_bind_output_tensors(input,&bad,&out,&error)==LIE_INVALID);
    CHECK(!out.k && !out.m);
    bad=*output; bad.type=LIE_GGUF_Q4_K;
    CHECK(lie_qwen_bind_output_tensors(input,&bad,&out,&error)==LIE_INVALID);
    CHECK(lie_qwen_bind_output_tensors(NULL,output,&out,&error)==LIE_INVALID);
    CHECK(!out.k && !out.m);
    CHECK(lie_qwen_bind_output_tensors(input,output,NULL,&error)==LIE_INVALID);
    CHECK(lie_qwen_bind_output_tensors(input,NULL,&out,&error)==LIE_OK && out.tied_embedding);
    CHECK(lie_qwen_bind_output_tensors(input,output,&out,&error)==LIE_OK);
    lie_gguf_catalog_close(&embedding); lie_gguf_catalog_close(&head);
    lie_qwen_output_route route=0;
    CHECK(lie_qwen_output_c1_route(&out,&route,&error)==LIE_OK && route==LIE_QWEN_OUTPUT_Q8_VEC);
    return 0;
}
static int f16_stack_ar(void) {
    lie_qwen_dense_request r={LIE_GGUF_F16,2560,96,1,false,4096};
    const lie_qwen_dense_route small=LIE_QWEN_DENSE_SMALL;
    CHECK(lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2000));
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,false,0x1000,0x2000));
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1002,0x2000));
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2004));
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0,0x2000));
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,LIE_QWEN_DENSE_F16_BLASLT,true,0x1000,0x2000));
    r.m=513;
    CHECK(lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2000));
    r.prefill=true;
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2000));
    r.prefill=false;
    r.rows=2;
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2000));
    r.rows=1;
    r.storage_type=LIE_GGUF_F32;
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2000));
    r.storage_type=LIE_GGUF_F16;
    r.k=3072;
    CHECK(!lie_qwen_f16_stack_ar_eligible(&r,small,true,0x1000,0x2000));
    return 0;
}
static int dense_routes(void) {
    CHECK(!lie_qwen_matrix_rows(false,8)&&lie_qwen_matrix_rows(false,9));
    CHECK(lie_qwen_matrix_rows(true,1));
    CHECK(!lie_qwen_expert_matrix_rows(false,32)&&lie_qwen_expert_matrix_rows(false,33));
    CHECK(lie_qwen_expert_matrix_rows(true,1));
    const uint32_t types[]={LIE_GGUF_F32,LIE_GGUF_F16,LIE_GGUF_BF16,LIE_GGUF_Q8_0};
    const uint32_t widths[]={32,2560,2592,4096};
    const uint32_t outputs[]={2047,2048,248320};
    const uint32_t rows[]={1,8,9,2048};
    /* Preserve every boundary of the original Dense/MatrixRows policy,
     * including a short prefill tail versus the same-width decode batch. */
    for(size_t a=0;a<sizeof(types)/sizeof(*types);++a)
    for(size_t b=0;b<sizeof(widths)/sizeof(*widths);++b)
    for(size_t c=0;c<sizeof(outputs)/sizeof(*outputs);++c)
    for(size_t d=0;d<sizeof(rows)/sizeof(*rows);++d)
    for(unsigned phase=0;phase<2;++phase)
    for(unsigned half=0;half<2;++half){
        lie_qwen_dense_request r={types[a],widths[b],outputs[c],rows[d],phase!=0,half?4096:128};
        lie_qwen_dense_route route=0;lie_error error={0};
        CHECK(lie_qwen_dense_route_make(&r,&route,&error)==LIE_OK);
        bool matrix=phase||r.rows>8;
        lie_qwen_dense_route expected;
        if(r.storage_type==LIE_GGUF_Q8_0)
            expected=!matrix?LIE_QWEN_DENSE_Q8_VEC:
                r.m>=2048&&r.k<=2560&&r.k<=r.max_half_cols?LIE_QWEN_DENSE_Q8_F16:LIE_QWEN_DENSE_Q8_I8;
        else if(!matrix)expected=LIE_QWEN_DENSE_SMALL;
        else expected=r.storage_type==LIE_GGUF_F32?LIE_QWEN_DENSE_F32_BLAS:
            r.storage_type==LIE_GGUF_BF16?LIE_QWEN_DENSE_BF16_BLASLT:LIE_QWEN_DENSE_F16_BLASLT;
        CHECK(route==expected);
    }
    lie_qwen_dense_request r={LIE_GGUF_Q8_0,31,2048,1,false,2560};
    lie_qwen_dense_route route=LIE_QWEN_DENSE_F32_BLAS;lie_error error={0};
    CHECK(lie_qwen_dense_route_make(&r,&route,&error)==LIE_INVALID&&route==LIE_QWEN_DENSE_F32_BLAS);
    r.k=2560;r.storage_type=LIE_GGUF_Q6_K;
    CHECK(lie_qwen_dense_route_make(&r,&route,&error)==LIE_UNSUPPORTED&&route==LIE_QWEN_DENSE_F32_BLAS);
    r.storage_type=LIE_GGUF_F32;r.rows=0;
    CHECK(lie_qwen_dense_route_make(&r,&route,&error)==LIE_INVALID&&route==LIE_QWEN_DENSE_F32_BLAS);
    return 0;
}
static int observed_routes(void) {
    lie_qwen_matrix_observer o;lie_qwen_matrix_observer_init(&o,4096);
    lie_kernel_plan_info snapshot;lie_kernel_plan_info_init(&snapshot);lie_error error={0};
    CHECK(lie_qwen_matrix_observer_snapshot(&o,&snapshot,&error)==LIE_OK&&!snapshot.supported);
    uint16_t first[2],again[2],router[2];
    CHECK(lie_qwen_matrix_observer_bind(&o,"output",8,8,2560,248320,first,&error)==LIE_OK);
    CHECK(lie_qwen_matrix_observer_bind(&o,"output",8,8,2560,248320,again,&error)==LIE_OK);
    CHECK(first[0]==again[0]&&first[1]==again[1]&&o.plan.count==2);
    CHECK(lie_qwen_matrix_observer_bind(&o,"router.stack",0,1,2560,257,router,&error)==LIE_OK);
    CHECK(o.plan.entries[router[0]].storage_type==0&&o.device_type[router[0]]==1);
    CHECK(o.plan.entries[router[0]].selected_variant==LIE_QWEN_POLICY_F16);
    const uint64_t fingerprint=o.plan.fingerprint;
    lie_qwen_dense_request r={8,2560,248320,1,false,4096};
    lie_qwen_matrix_observer_record(&o,first[0],&r,LIE_QWEN_DENSE_Q8_VEC);
    CHECK(lie_qwen_matrix_observer_snapshot(&o,&snapshot,&error)==LIE_OK);
    CHECK(snapshot.entries[first[0]].dispatch_count==1&&snapshot.entries[first[1]].dispatch_count==0);
    CHECK(snapshot.entries[first[0]].observed_route_mask==(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_VEC));
    r.rows=9;
    lie_qwen_matrix_observer_record(&o,first[1],&r,LIE_QWEN_DENSE_Q8_F16);
    CHECK(lie_qwen_matrix_observer_snapshot(&o,&snapshot,&error)==LIE_OK&&snapshot.fingerprint==fingerprint);
    CHECK(snapshot.entries[first[1]].dispatch_count==1);
    lie_kernel_plan_info before=snapshot;
    lie_qwen_matrix_observer_record(&o,first[1],&r,LIE_QWEN_DENSE_F32_BLAS);
    CHECK(lie_qwen_matrix_observer_snapshot(&o,&snapshot,&error)==LIE_BACKEND_FAILED);
    CHECK(!memcmp(&before,&snapshot,sizeof(snapshot))); /* Refusal never publishes partial data. */
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind(&o,"output",8,8,2560,248320,first,&error)==LIE_OK);
    o.plan.entries[first[0]].dispatch_count=UINT64_MAX;r.rows=1;
    lie_qwen_matrix_observer_record(&o,first[0],&r,LIE_QWEN_DENSE_Q8_VEC);
    CHECK(o.failed&&o.plan.entries[first[0]].dispatch_count==UINT64_MAX);
    return 0;
}
static int planar_observation(void) {
    lie_qwen_matrix_observer o;lie_error error={0};uint16_t output[2];
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind(&o,"output",8,8,2560,248320,output,&error)==LIE_OK);
    const uint64_t original=o.plan.fingerprint;
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_OK);
    CHECK(o.plan.fingerprint!=original);
    const lie_qwen_matrix_observer prepared=o;
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_OK);
    CHECK(!memcmp(&o,&prepared,sizeof o));
    lie_qwen_dense_request r={8,2560,248320,1,false,4096};
    /* Same singleton shape, distinct semantic phases and actual launchers. */
    CHECK(o.plan.entries[output[0]].selected_variant==LIE_QWEN_POLICY_Q8);
    CHECK(o.plan.entries[output[1]].selected_variant==LIE_QWEN_POLICY_Q8_PLANAR);
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_VEC);
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_PLANAR);
    CHECK(!o.failed&&o.plan.entries[0].dispatch_count==1&&o.plan.entries[1].dispatch_count==1);
    CHECK(o.plan.entries[1].observed_route_mask==(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_PLANAR));
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_BACKEND_FAILED);
    r.rows=9;r.prefill=true;
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_F16);
    CHECK(!o.failed&&o.plan.entries[0].dispatch_count==2);
    o=prepared;
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_PLANAR);
    CHECK(o.failed&&o.plan.entries[0].dispatch_count==0);
    o=prepared;r.rows=1;r.prefill=false;
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_VEC);
    CHECK(o.failed); /* A selected mirror cannot silently fall back here. */
    /* A shrinking AR cohort keeps the regular route until the last row.
     * Refill must not leak the singleton choice into the next batch. */
    o=prepared;
    for(r.rows=8;r.rows>1;--r.rows)
        lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_VEC);
    CHECK(!o.failed&&o.plan.entries[output[1]].dispatch_count==7);
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_PLANAR);
    r.rows=2;
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_VEC);
    CHECK(!o.failed&&o.plan.entries[output[1]].dispatch_count==9);
    CHECK(o.plan.entries[output[1]].observed_route_mask==
          ((UINT64_C(1)<<LIE_QWEN_DENSE_Q8_PLANAR)|(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_VEC)));
    r.rows=1;
    o=prepared;
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_PLANAR);
    CHECK(o.failed); /* A singleton prefill head must keep the native route. */
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind(&o,"output",8,8,2560,248320,output,&error)==LIE_OK);
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_PLANAR);
    CHECK(o.failed); /* Present kernel without prepared binding is not admitted. */
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind(&o,"ssm.input",8,8,2560,16384,output,&error)==LIE_OK);
    const lie_qwen_matrix_observer before=o;
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_BACKEND_FAILED);
    CHECK(!memcmp(&before,&o,sizeof o));
    return 0;
}
static int greedy_vocabulary_observation(void) {
    lie_qwen_matrix_observer o;lie_error error={0};uint16_t output[2];
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind(&o,"output",8,8,2560,248320,output,&error)==LIE_OK);
    const lie_qwen_matrix_observer native=o;
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[0],&error)==LIE_BACKEND_FAILED);
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[1],&error)==LIE_OK);
    const lie_qwen_matrix_observer raw=o;
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_BACKEND_FAILED);
    CHECK(!memcmp(&raw,&o,sizeof o));
    lie_qwen_dense_request native_req={8,2560,248320,1,false,4096};
    lie_qwen_matrix_observer_record(&o,output[1],&native_req,LIE_QWEN_DENSE_Q8_VEC);
    lie_qwen_matrix_observer_record(&o,output[1],&native_req,LIE_QWEN_DENSE_Q8_GREEDY);
    CHECK(!o.failed && o.plan.entries[output[1]].dispatch_count==2);
    o=raw;
    lie_qwen_matrix_observer_record(&o,output[1],&native_req,LIE_QWEN_DENSE_Q8_PLANAR);
    CHECK(o.failed);
    o=raw;native_req.prefill=true;
    lie_qwen_matrix_observer_record(&o,output[1],&native_req,LIE_QWEN_DENSE_Q8_GREEDY);
    CHECK(o.failed);
    o=native;o.plan.entries[output[1]].storage_type=LIE_GGUF_F16;
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[1],&error)==LIE_BACKEND_FAILED);
    o=native;o.device_type[output[1]]=LIE_GGUF_F16;
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[1],&error)==LIE_BACKEND_FAILED);
    o=native;o.plan.entries[output[1]].k=2528;
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[1],&error)==LIE_BACKEND_FAILED);
    o=native;
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_OK);
    const lie_qwen_matrix_observer planar=o;
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[0],&error)==LIE_BACKEND_FAILED);
    CHECK(lie_qwen_matrix_observer_bind_greedy(&o,output[1],&error)==LIE_OK);
    CHECK(o.plan.fingerprint!=planar.plan.fingerprint);
    CHECK(o.plan.entries[output[0]].selected_variant==LIE_QWEN_POLICY_Q8);
    CHECK(o.plan.entries[output[1]].selected_variant==LIE_QWEN_POLICY_Q8_GREEDY);
    const lie_qwen_matrix_observer greedy=o;
    CHECK(lie_qwen_matrix_observer_bind_planar(&o,output,&error)==LIE_OK);
    CHECK(!memcmp(&greedy,&o,sizeof o));

    lie_qwen_dense_request r={8,2560,248320,1,false,4096};
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_VEC);
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_GREEDY);
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_PLANAR);
    CHECK(!o.failed&&o.plan.entries[output[0]].dispatch_count==1);
    CHECK(o.plan.entries[output[1]].dispatch_count==2);
    CHECK(o.plan.entries[output[1]].observed_route_mask==
          ((UINT64_C(1)<<LIE_QWEN_DENSE_Q8_GREEDY)|(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_PLANAR)));

    o=planar;
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_GREEDY);
    CHECK(o.failed);
    o=greedy;r.rows=2;
    lie_qwen_matrix_observer_record(&o,output[1],&r,LIE_QWEN_DENSE_Q8_GREEDY);
    CHECK(o.failed);
    o=greedy;r.rows=1;r.prefill=true;
    lie_qwen_matrix_observer_record(&o,output[0],&r,LIE_QWEN_DENSE_Q8_GREEDY);
    CHECK(o.failed);
    return 0;
}
static int fused_router_observation(void) {
    lie_qwen_matrix_observer o;lie_error error={0};uint16_t router[2],other[2];
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind_fused_router(&o,&error)==LIE_BACKEND_FAILED);
    CHECK(lie_qwen_matrix_observer_bind(&o,"router.stack",0,1,2560,513,router,&error)==LIE_OK);
    CHECK(lie_qwen_matrix_observer_bind(&o,"other",1,1,2560,513,other,&error)==LIE_OK);
    const lie_qwen_matrix_observer native=o;
    CHECK(lie_qwen_matrix_observer_bind_fused_router(&o,&error)==LIE_OK);
    CHECK(o.plan.fingerprint!=native.plan.fingerprint);
    CHECK(o.plan.entries[router[0]].selected_variant==LIE_QWEN_POLICY_F16);
    CHECK(o.plan.entries[other[1]].selected_variant==LIE_QWEN_POLICY_F16);
    CHECK(o.plan.entries[router[1]].selected_variant==LIE_QWEN_POLICY_F16_ROUTER_FUSED);
    const lie_qwen_matrix_observer fused=o;
    CHECK(lie_qwen_matrix_observer_bind_fused_router(&o,&error)==LIE_OK);
    CHECK(!memcmp(&fused,&o,sizeof o));
    lie_qwen_dense_request r={1,2560,513,1,false,4096};
    lie_qwen_matrix_observer_record(&o,router[1],&r,LIE_QWEN_DENSE_F16_ROUTER_FUSED);
    lie_qwen_matrix_observer_record(&o,router[1],&r,LIE_QWEN_DENSE_SMALL);
    CHECK(!o.failed&&o.plan.entries[router[1]].dispatch_count==2);
    CHECK(o.plan.entries[router[1]].observed_route_mask==
          ((UINT64_C(1)<<LIE_QWEN_DENSE_F16_ROUTER_FUSED)|(UINT64_C(1)<<LIE_QWEN_DENSE_SMALL)));
    CHECK(lie_qwen_matrix_observer_bind_fused_router(&o,&error)==LIE_BACKEND_FAILED);
    o=native;
    lie_qwen_matrix_observer_record(&o,router[1],&r,LIE_QWEN_DENSE_F16_ROUTER_FUSED);
    CHECK(o.failed);
    o=fused;r.rows=2;
    lie_qwen_matrix_observer_record(&o,router[1],&r,LIE_QWEN_DENSE_F16_ROUTER_FUSED);
    CHECK(o.failed);
    o=fused;r.rows=1;r.prefill=true;
    lie_qwen_matrix_observer_record(&o,router[1],&r,LIE_QWEN_DENSE_F16_ROUTER_FUSED);
    CHECK(o.failed);
    return 0;
}
static int moe_q8_reuse_observation(void) {
    lie_qwen_matrix_observer o;lie_error error={0};uint16_t up[2],other[2];
    lie_qwen_matrix_observer_init(&o,4096);
    CHECK(lie_qwen_matrix_observer_bind_moe_q8_reuse(&o,&error)==LIE_BACKEND_FAILED);
    CHECK(lie_qwen_matrix_observer_bind(&o,"shared.gate",8,8,2560,640,other,&error)==LIE_OK);
    CHECK(lie_qwen_matrix_observer_bind_moe_q8_reuse(&o,&error)==LIE_BACKEND_FAILED);
    CHECK(lie_qwen_matrix_observer_bind(&o,"shared.up",8,8,2560,640,up,&error)==LIE_OK);
    const lie_qwen_matrix_observer native=o;
    CHECK(lie_qwen_matrix_observer_bind_moe_q8_reuse(&o,&error)==LIE_OK);
    CHECK(o.plan.fingerprint!=native.plan.fingerprint);
    CHECK(o.plan.entries[up[0]].selected_variant==LIE_QWEN_POLICY_Q8);
    CHECK(o.plan.entries[other[1]].selected_variant==LIE_QWEN_POLICY_Q8);
    CHECK(o.plan.entries[up[1]].selected_variant==LIE_QWEN_POLICY_Q8_MOE_REUSE);
    const lie_qwen_matrix_observer prepared=o;
    CHECK(lie_qwen_matrix_observer_bind_moe_q8_reuse(&o,&error)==LIE_OK);
    CHECK(!memcmp(&prepared,&o,sizeof o));
    lie_qwen_dense_request r={8,2560,640,1,false,4096};
    lie_qwen_matrix_observer_record(&o,up[1],&r,LIE_QWEN_DENSE_Q8_VEC);
    lie_qwen_matrix_observer_record(&o,up[1],&r,LIE_QWEN_DENSE_Q8_MOE_REUSE);
    CHECK(!o.failed&&o.plan.entries[up[1]].dispatch_count==2);
    CHECK(o.plan.entries[up[1]].observed_route_mask==
          ((UINT64_C(1)<<LIE_QWEN_DENSE_Q8_MOE_REUSE)|(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_VEC)));
    CHECK(lie_qwen_matrix_observer_bind_moe_q8_reuse(&o,&error)==LIE_BACKEND_FAILED);
    o=native;
    lie_qwen_matrix_observer_record(&o,up[1],&r,LIE_QWEN_DENSE_Q8_MOE_REUSE);
    CHECK(o.failed);
    o=prepared;r.rows=2;
    lie_qwen_matrix_observer_record(&o,up[1],&r,LIE_QWEN_DENSE_Q8_MOE_REUSE);
    CHECK(o.failed);
    o=prepared;r.rows=1;r.prefill=true;
    lie_qwen_matrix_observer_record(&o,up[1],&r,LIE_QWEN_DENSE_Q8_MOE_REUSE);
    CHECK(o.failed);
    return 0;
}
static int hc_up_pack_routes(void) {
    lie_qwen_dense_request request = {LIE_GGUF_Q8_0, 2560, 16384, 1, false, 10240};
    CHECK(lie_qwen_hc_up_tile12_pack_q8_select(&request, true, true));
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, false, true));
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, true, false));
    request.m = 13312;
    CHECK(lie_qwen_hc_up_tile12_pack_q8_select(&request, true, false));
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, true, true));
    request.rows = 2;
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, true, false));
    request.rows = 1;
    request.prefill = true;
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, true, false));
    request.prefill = false;
    request.storage_type = LIE_GGUF_F16;
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, true, false));
    request.storage_type = LIE_GGUF_Q8_0;
    request.k = 6144;
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(&request, true, false));
    CHECK(!lie_qwen_hc_up_tile12_pack_q8_select(NULL, true, false));
    CHECK(lie_qwen_hc_up_pack_mode_make(NULL) == LIE_QWEN_HC_UP_PACK_OFF);
    CHECK(lie_qwen_hc_up_pack_mode_make("0") == LIE_QWEN_HC_UP_PACK_OFF);
    CHECK(lie_qwen_hc_up_pack_mode_make("10") == LIE_QWEN_HC_UP_PACK_OFF);
    CHECK(lie_qwen_hc_up_pack_mode_make("1") == LIE_QWEN_HC_UP_PACK_ALL);
    CHECK(lie_qwen_hc_up_pack_mode_make("q4-6k") == LIE_QWEN_HC_UP_PACK_Q4_6K);
    for (uint32_t pos = 6142; pos <= 6274; ++pos) {
        const bool active = pos >= 6144 && pos < 6272;
        const uint64_t key = UINT64_C(1) | (UINT64_C(1) << 16) | (UINT64_C(1) << 33);
        const uint64_t prefix = key | (UINT64_C(1) << 35);
        const bool selected = lie_qwen_hc_up_pack_decode_select(LIE_QWEN_HC_UP_PACK_Q4_6K, true, true, pos);
        CHECK(selected == active);
        CHECK(!lie_qwen_hc_up_pack_decode_select(LIE_QWEN_HC_UP_PACK_Q4_6K, true, false, pos));
        CHECK(!lie_qwen_hc_up_pack_decode_select(LIE_QWEN_HC_UP_PACK_Q4_6K, false, true, pos));
        CHECK(lie_qwen_hc_up_pack_graph_key(key, selected) == key + ((uint64_t)active << 38));
        CHECK(lie_qwen_hc_up_pack_graph_key(prefix, selected) == prefix + ((uint64_t)active << 38));
        CHECK(lie_qwen_hc_up_pack_graph_key(lie_qwen_hc_up_pack_graph_key(prefix, true), false) == prefix);
    }
    CHECK(lie_qwen_hc_up_pack_decode_select(LIE_QWEN_HC_UP_PACK_ALL, true, false, 131072));
    CHECK(!lie_qwen_hc_up_pack_decode_select(LIE_QWEN_HC_UP_PACK_ALL, false, true, 6144));
    return 0;
}
static int hc_down_observation(void) {
    lie_qwen_matrix_observer o;lie_error error={0};uint16_t index[2];
    lie_qwen_matrix_observer_init(&o,10240);
    CHECK(lie_qwen_matrix_observer_bind(&o,"hc.attn.down",1,1,10240,320,index,&error)==LIE_OK);
    const lie_qwen_matrix_observer prepared=o;
    lie_qwen_dense_request r={1,10240,320,2048,true,10240};
    lie_qwen_matrix_observer_record(&o,index[0],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(!o.failed&&o.plan.entries[index[0]].dispatch_count==1);
    CHECK(o.plan.entries[index[0]].selected_variant==LIE_QWEN_POLICY_F16);
    CHECK(o.plan.entries[index[0]].observed_route_mask==
          (UINT64_C(1)<<LIE_QWEN_DENSE_HC_DOWN_SILU_HALF));
    o=prepared;r.rows=1;
    lie_qwen_matrix_observer_record(&o,index[0],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(o.failed&&!o.plan.entries[index[0]].dispatch_count);
    o=prepared;r.rows=2048;r.prefill=false;
    lie_qwen_matrix_observer_record(&o,index[0],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(o.failed);
    o=prepared;r.prefill=true;
    lie_qwen_matrix_observer_record(&o,index[1],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(o.failed); /* No fused route in the semantic decode catalog. */
    lie_qwen_matrix_observer_init(&o,10240);
    CHECK(lie_qwen_matrix_observer_bind(&o,"hc.ffn.down",1,1,10240,320,index,&error)==LIE_OK);
    lie_qwen_matrix_observer_record(&o,index[0],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(!o.failed&&o.plan.entries[index[0]].dispatch_count==1);
    lie_qwen_matrix_observer_init(&o,10240);
    CHECK(lie_qwen_matrix_observer_bind(&o,"head.down",1,1,10240,320,index,&error)==LIE_OK);
    lie_qwen_matrix_observer_record(&o,index[0],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(o.failed); /* The same shape alone does not identify an HC layer. */
    lie_qwen_matrix_observer_init(&o,10239);r.max_half_cols=10239;
    CHECK(lie_qwen_matrix_observer_bind(&o,"hc.attn.down",1,1,10240,320,index,&error)==LIE_OK);
    lie_qwen_matrix_observer_record(&o,index[0],&r,LIE_QWEN_DENSE_HC_DOWN_SILU_HALF);
    CHECK(o.failed); /* Scratch admission must agree with the actual route. */
    return 0;
}
static int q8_input_observation(void) {
    for(unsigned i=0;i<2;++i)for(unsigned variant=0;variant<2;++variant){
      const lie_qwen_dense_route route=variant?LIE_QWEN_DENSE_Q8_K_CU_MODE:LIE_QWEN_DENSE_Q8_K_COOPERATIVE;
      lie_qwen_matrix_observer o;lie_error error={0};uint16_t index[2];
      const char *role=i?"attn.qkv.stack":"ssm.input.stack";
      uint32_t m=i?13312:16384;
      lie_qwen_matrix_observer_init(&o,4096);
      CHECK(lie_qwen_matrix_observer_bind(&o,role,8,8,2560,m,index,&error)==LIE_OK);
      const lie_qwen_matrix_observer prepared=o;
      lie_qwen_dense_request r={8,2560,m,1,false,4096};
      lie_qwen_matrix_observer_record(&o,index[1],&r,route);
      CHECK(!o.failed&&o.plan.entries[index[1]].dispatch_count==1);
      CHECK(o.plan.entries[index[1]].observed_route_mask==
            (UINT64_C(1)<<route));
      o=prepared;
      lie_qwen_matrix_observer_record(&o,index[0],&r,route);
      CHECK(o.failed); /* Semantic prefill catalog must reject it. */
      o=prepared;r.prefill=true;
      lie_qwen_matrix_observer_record(&o,index[1],&r,route);
      CHECK(o.failed);
      o=prepared;r.prefill=false;r.rows=2;
      lie_qwen_matrix_observer_record(&o,index[1],&r,route);
      CHECK(o.failed);
      lie_qwen_matrix_observer_init(&o,4096);r.rows=1;
      CHECK(lie_qwen_matrix_observer_bind(&o,"wrong.role",8,8,2560,m,index,&error)==LIE_OK);
      lie_qwen_matrix_observer_record(&o,index[1],&r,route);
      CHECK(o.failed); /* A matching shape alone is insufficient. */
    }
    return 0;
}
int main(void) {
    CHECK(!split_output());
    CHECK(!dense_routes());
    CHECK(!f16_stack_ar());
    CHECK(!observed_routes());
    CHECK(!planar_observation());
    CHECK(!greedy_vocabulary_observation());
    CHECK(!fused_router_observation());
    CHECK(!moe_q8_reuse_observation());
    CHECK(!hc_up_pack_routes());
    CHECK(!hc_down_observation());
    CHECK(!q8_input_observation());
    CHECK(!check(0,256,256,0,LIE_OK));
    CHECK(!check(8,256,256,1,LIE_OK));
    CHECK(!check(14,256,256,1,LIE_OK));
    CHECK(!check(1,256,256,1,LIE_OK));
    CHECK(!check(30,256,256,1,LIE_OK));
    CHECK(!check(8,224,256,1,LIE_INVALID));
    CHECK(!check(8,256,128,1,LIE_INVALID));
    CHECK(!check(10,256,256,1,LIE_INVALID)); /* Parseable Q2_K, invalid for output. */
    puts("Qwen output binding: actual storage, tied fallback, shape and format pass");
    return 0;
}
