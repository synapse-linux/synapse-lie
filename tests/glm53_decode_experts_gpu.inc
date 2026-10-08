/* SPDX-License-Identifier: MIT */
/* Existing numerical GPU fixture only. Prepared operator checks, not GPU
 * admission, original-model inference, a benchmark or quality acceptance. */
enum {
    DX_OUT,DX_PACK,DX_SAFE,DX_FAULT,DX_GATE,DX_UP,DX_MID,DX_EXPERT,
    DX_INPUT,DX_SHARED,DX_IDS,DX_RW,DX_WG,DX_WU,DX_WD,DX_FIELDS
};
static mmq_guard dx_weight_buffer(size_t bytes) {
    /* Full actual bank extent on device, bounded host staging per bank. */
    mmq_guard b={alloc(bytes+2*MMQ_GUARD,NULL),NULL,bytes};
    unsigned char guard[MMQ_GUARD];memset(guard,0xa5,sizeof(guard));
    lie_glm53_gpu_buffer *end=NULL;
    CHECK(lie_glm53_gpu_view(gpu,b.root,MMQ_GUARD,bytes,&b.body,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,b.root,guard,sizeof(guard),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,b.root,MMQ_GUARD+bytes,MMQ_GUARD,&end,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,end,guard,sizeof(guard),&error)==LIE_OK);
    return b;
}
static void dx_weight_row(unsigned char *dst,unsigned role,unsigned bank,unsigned row) {
    unsigned type=role==2?10:16,k=role==2?2048:4096,block_size=role==2?84:66;
    for(unsigned block=0;block<k/256;++block) {
        unsigned state=531u+role*1000003u+bank*9176u+row*131u+block*37u;
        unsigned char *p=dst+(size_t)block*block_size;
        for(unsigned j=0;j<block_size;++j) {
            state^=state<<13;state^=state>>17;state^=state<<5;p[j]=(unsigned char)state;
        }
        unsigned at=type==10?80:0;
        p[at]=(unsigned char)((bank+row+block)%2);p[at+1]=0x1c;
        if(type==10){p[82]=1;p[83]=0x14;}
    }
}
static void dx_load_banks(mmq_guard weights,unsigned role) {
    const unsigned banks[]={0,287,143,1,286,44,3,89};
    unsigned k=role==2?2048:4096,m=role==2?4096:2048,type=role==2?10:16;
    size_t row_bytes=stride(type,k),bank_bytes=row_bytes*m;
    unsigned char *host=malloc(bank_bytes);CHECK(host);
    for(unsigned i=0;i<8;++i) {
        for(unsigned row=0;row<m;++row)dx_weight_row(host+row*row_bytes,role,banks[i],row);
        lie_glm53_gpu_buffer *view=NULL;
        CHECK(lie_glm53_gpu_view(gpu,weights.body,(size_t)banks[i]*bank_bytes,
            bank_bytes,&view,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,view,host,bank_bytes,&error)==LIE_OK);
    }
    free(host);mmq_guards(weights);
}
static lie_status dx_call(mmq_guard *f) {
    lie_glm53_gpu_buffer *b[GB_BUFFERS]={0};
    const unsigned fields[]={DX_PACK,DX_SAFE,DX_FAULT,DX_GATE,DX_UP,DX_MID,DX_EXPERT};
    const unsigned indices[]={GB_SCRATCH,GB_MAPS,GB_FAULT,GB_FF_GATE,GB_FF_UP,GB_FF_MID,GB_EXPERT};
    for(unsigned i=0;i<7;++i)b[indices[i]]=f[fields[i]].body;
    const lie_glm53_gpu_buffer *w[]={f[DX_WG].body,f[DX_WU].body,f[DX_WD].body};
    return lie_glm53_gpu_qwen_decode_experts(gpu,b,f[DX_OUT].body,f[DX_SHARED].body,
        f[DX_INPUT].body,f[DX_IDS].body,f[DX_RW].body,w,&error);
}
static void dx_mutable_sentinels(mmq_guard *f) {
    for(unsigned i=0;i<8;++i)mmq_sentinel(f[i]);
}
static void dx_refusals(mmq_guard *f) {
    CHECK(dx_call(f)==LIE_INVALID);dx_mutable_sentinels(f);
    mmq_guard bad[DX_FIELDS];memcpy(bad,f,sizeof(bad));
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    for(unsigned field=0;field<DX_FIELDS;++field) {
        lie_glm53_gpu_buffer *unaligned=NULL,*short_view=NULL;
        CHECK(lie_glm53_gpu_view(gpu,f[field].root,MMQ_GUARD+1,f[field].bytes,
            &unaligned,&error)==LIE_OK);
        bad[field].body=unaligned;CHECK(dx_call(bad)==LIE_INVALID);
        dx_mutable_sentinels(f);
        /* Decode needs only eight IDs, not the larger prepared-map extent. */
        size_t required=field==DX_SAFE?sizeof(int32_t)*8:f[field].bytes;
        CHECK(lie_glm53_gpu_view(gpu,f[field].root,MMQ_GUARD,required-1,
            &short_view,&error)==LIE_OK);
        bad[field].body=short_view;CHECK(dx_call(bad)==LIE_INVALID);
        dx_mutable_sentinels(f);bad[field]=f[field];
    }
    /* Full-size aliases are rejected before the first safe-ID/fault write. */
    bad[DX_UP]=f[DX_GATE];CHECK(dx_call(bad)==LIE_INVALID);dx_mutable_sentinels(f);
    bad[DX_UP]=f[DX_UP];bad[DX_INPUT]=f[DX_OUT];
    CHECK(dx_call(bad)==LIE_INVALID);dx_mutable_sentinels(f);
    bad[DX_INPUT]=f[DX_INPUT];bad[DX_SHARED]=f[DX_OUT];
    CHECK(dx_call(bad)==LIE_INVALID);dx_mutable_sentinels(f);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
}
static double dx_packed_dot(const unsigned char *row,unsigned type,unsigned k,
    const unsigned char *packed) {
    /* MMVQ IQ2/Q2 consume low-half scales and signed codes. Q2's minimum
     * uses those same codes, unlike the separate MMQ affine reference. */
    double expected=0;
    for(unsigned i=0;i<k;++i) {
        const unsigned char *block=packed+(size_t)(i/32)*36;
        int q=block[4+i%32];if(q>127)q-=256;
        expected+=decode(row,type,i)*mmq_test_half(word16(block))*q;
    }
    return expected;
}
static void dx_projection_samples(const float *actual,unsigned role,unsigned bank,
    const unsigned char *packed) {
    unsigned type=role==2?10:16,k=role==2?2048:4096,m=role==2?4096:2048;
    const unsigned rows[]={0,m/2,m-1};
    unsigned char row[1056];
    for(unsigned i=0;i<3;++i) {
        dx_weight_row(row,role,bank,rows[i]);
        close_value(actual[rows[i]],dx_packed_dot(row,type,k,packed),
            "Decode vector sampled dot conditional on packed activation");
    }
}
static void dx_case(unsigned pattern,float amplitude,uint32_t initial_fault) {
    mmq_new_context();
    fprintf(stderr,"Decode experts: case%u amplitude%.9g initial-fault%u\n",
        pattern,amplitude,initial_fault);
    const int32_t base_ids[]={0,287,143,1,286,44,3,89};
    const int32_t repeated[]={287,287,0,0,143,143,287,0};
    const int32_t invalid[]={-1,288,INT32_MIN,INT32_MAX,287,0,143,1};
    int32_t ids[8],safe[8];float rw[8],input[4096],shared[4096];
    memcpy(ids,pattern==1?repeated:pattern==5?invalid:base_ids,sizeof(ids));
    uint32_t expected_fault=initial_fault;
    int finite_weights=1;
    for(unsigned slot=0;slot<8;++slot)rw[slot]=(float)(slot+1)/36;
    if(pattern==6){rw[1]=NAN;rw[3]=INFINITY;rw[5]=-INFINITY;finite_weights=0;}
    for(unsigned slot=0;slot<8;++slot) {
        int valid=ids[slot]>=0 && ids[slot]<288 && isfinite(rw[slot]);
        safe[slot]=valid?ids[slot]:-1;if(!valid)expected_fault|=1;
    }
    for(unsigned i=0;i<4096;++i) {
        input[i]=pattern==2?(i%2?-0.0f:0.0f):value(i+23)*amplitude/64;
        shared[i]=value(i+79)/97;
    }
    lie_glm53_mmq_routes routes;
    CHECK(lie_glm53_mmq_routes_make(1,288,8,&routes,&error)==LIE_OK);
    const size_t bytes[]={16384,18432,routes.bytes,4,65536,65536,65536,131072,
        16384,16384,32,32,stride(16,4096)*2048*288,
        stride(16,4096)*2048*288,stride(10,2048)*4096*288};
    mmq_guard f[DX_FIELDS];
    for(unsigned i=0;i<8;++i)f[i]=mmq_buffer(bytes[i],NULL);
    f[DX_INPUT]=mmq_buffer(bytes[DX_INPUT],input);
    f[DX_SHARED]=mmq_buffer(bytes[DX_SHARED],shared);
    f[DX_IDS]=mmq_buffer(bytes[DX_IDS],ids);f[DX_RW]=mmq_buffer(bytes[DX_RW],rw);
    for(unsigned role=0;role<3;++role) {
        f[DX_WG+role]=dx_weight_buffer(bytes[DX_WG+role]);dx_load_banks(f[DX_WG+role],role);
    }
    if(pattern==0) {
        dx_refusals(f);
        /* An active prepared map cannot be overwritten by decode scratch. */
        CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
        lie_glm53_gpu_routes_ticket ticket={0};
        CHECK(lie_glm53_gpu_routes_begin(gpu,f[DX_SAFE].body,f[DX_IDS].body,
            1,288,8,&ticket,&error)==LIE_OK);
        unsigned char *mapped=mmq_read(f[DX_SAFE]);
        CHECK(dx_call(f)==LIE_INVALID);mmq_unchanged(f[DX_SAFE],mapped);
        for(unsigned i=0;i<8;++i)if(i!=DX_SAFE)mmq_sentinel(f[i]);
        CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);free(mapped);
        unsigned char *reset=malloc(bytes[DX_SAFE]);CHECK(reset);memset(reset,0xa5,bytes[DX_SAFE]);
        CHECK(lie_glm53_gpu_write(gpu,f[DX_SAFE].body,reset,bytes[DX_SAFE],&error)==LIE_OK);free(reset);
    }
    CHECK(lie_glm53_gpu_write(gpu,f[DX_FAULT].body,&initial_fault,4,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(dx_call(f)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    uint32_t fault=0;
    CHECK(lie_glm53_gpu_read(gpu,f[DX_FAULT].body,&fault,4,&error)==LIE_OK);
    CHECK(fault==expected_fault);
    unsigned char *mapped=mmq_read(f[DX_SAFE]);
    CHECK(!memcmp(mapped,safe,sizeof(safe)));
    for(size_t i=sizeof(safe);i<bytes[DX_SAFE];++i)CHECK(mapped[i]==0xa5);
    free(mapped);
    unsigned char *actual[5];
    const unsigned fields[]={DX_GATE,DX_UP,DX_MID,DX_EXPERT,DX_OUT};
    for(unsigned i=0;i<5;++i)actual[i]=mmq_read(f[fields[i]]);
    unsigned char *packed=mmq_read(f[DX_PACK]);
    mmq_guard control[5],scratch=mmq_buffer(4096/32*36+4,NULL);
    for(unsigned i=0;i<5;++i)control[i]=mmq_buffer(i==3?16384:i==4?16384:8192,NULL);
    mmq_guard zero=mmq_buffer(16384,(float[4096]){0});
    unsigned clipped=0;
    for(unsigned slot=0;slot<8;++slot) {
        if(safe[slot]<0) {
            for(unsigned i=0;i<3;++i)
                CHECK(!memcmp(actual[i]+(size_t)slot*8192,(float[2048]){0},8192));
            CHECK(!memcmp(actual[3]+(size_t)slot*16384,(float[4096]){0},16384));
            for(unsigned i=0;i<2304;++i)CHECK(packed[slot*2304+i]==0);
            CHECK(lie_glm53_gpu_copy(gpu,control[3].body,zero.body,16384,&error)==LIE_OK);
        } else {
            lie_glm53_qwen_projection p[]={
                {control[0].body,f[DX_WG].body,16,2048,288,(unsigned)safe[slot],1},
                {control[1].body,f[DX_WU].body,16,2048,288,(unsigned)safe[slot],1}};
            CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch.body,f[DX_INPUT].body,4096,p,2,&error)==LIE_OK);
            unsigned char *gate_pack=malloc(4608);CHECK(gate_pack);
            CHECK(lie_glm53_gpu_read(gpu,scratch.body,gate_pack,4608,&error)==LIE_OK);
            for(unsigned role=0;role<2;++role) {
                unsigned char *data=mmq_read(control[role]);
                CHECK(!memcmp(data,actual[role]+(size_t)slot*8192,8192));
                dx_projection_samples((const float *)data,role,(unsigned)safe[slot],gate_pack);
                for(unsigned d=0;d<2048;++d) {
                    float v=((const float *)data)[d];
                    if(role==0?v>10:fabsf(v)>10)++clipped;
                }
                free(data);
            }
            free(gate_pack);
            CHECK(lie_glm53_gpu_swiglu(gpu,control[2].body,control[0].body,
                control[1].body,2048,10,&error)==LIE_OK);
            unsigned char *mid=mmq_read(control[2]);
            CHECK(!memcmp(mid,actual[2]+(size_t)slot*8192,8192));free(mid);
            CHECK(lie_glm53_gpu_qwen_matvec(gpu,control[3].body,scratch.body,
                f[DX_WD].body,10,2048,4096,288,(unsigned)safe[slot],control[2].body,4,&error)==LIE_OK);
            unsigned char *down=mmq_read(control[3]),*down_pack=malloc(2304);CHECK(down_pack);
            CHECK(lie_glm53_gpu_read(gpu,scratch.body,down_pack,2304,&error)==LIE_OK);
            CHECK(!memcmp(down_pack,packed+(size_t)slot*2304,2304));
            CHECK(!memcmp(down,actual[3]+(size_t)slot*16384,16384));
            dx_projection_samples((const float *)down,2,(unsigned)safe[slot],down_pack);
            free(down);free(down_pack);
        }
        if(finite_weights)
            CHECK(lie_glm53_gpu_add(gpu,control[4].body,slot?control[4].body:zero.body,
                control[3].body,4096,rw[slot],&error)==LIE_OK);
    }
    if(pattern==4)CHECK(clipped>0);
    if(finite_weights) {
        CHECK(lie_glm53_gpu_add(gpu,control[4].body,control[4].body,f[DX_SHARED].body,
            4096,1,&error)==LIE_OK);
        unsigned char *out=mmq_read(control[4]);CHECK(!memcmp(out,actual[4],16384));free(out);
        for(unsigned d=0;d<4096;++d)CHECK(isfinite(((const float *)actual[4])[d]));
    } else for(unsigned d=0;d<4096;++d)CHECK(!isfinite(((const float *)actual[4])[d]));
    mmq_unchanged(f[DX_INPUT],input);mmq_unchanged(f[DX_SHARED],shared);
    mmq_unchanged(f[DX_IDS],ids);mmq_unchanged(f[DX_RW],rw);
    for(unsigned i=0;i<DX_FIELDS;++i)mmq_guards(f[i]);
    for(unsigned i=0;i<5;++i)free(actual[i]);
    free(packed);
    printf("{\"decode_case\":%u,\"amplitude\":%.9g,\"expected_fault\":%u,"
        "\"full_original_vector_intermediates\":true,\"down_packing_bytes\":true,"
        "\"finite_weight_ordered_output_bytes\":%s,\"clipped_components\":%u,"
        "\"original_weights\":false,\"model_forward\":false,\"bench\":false,\"pass\":true}\n",
        pattern,amplitude,expected_fault,finite_weights?"true":"false",clipped);
}
static void decode_experts_comparisons(void) {
    dx_case(0,1,0);dx_case(1,1,0);dx_case(2,0,0);
    dx_case(3,0x1p-21f,0);dx_case(4,256,0);
    dx_case(5,1,2);dx_case(6,1,0);
}
