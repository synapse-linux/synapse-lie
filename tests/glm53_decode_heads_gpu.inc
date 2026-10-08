/* SPDX-License-Identifier: MIT */
/* Prepared actual-shape operator comparisons in the existing GPU fixture.
 * No admission, model weights/forward, quality result or performance claim. */
enum { DH_OUT,DH_PACK,DH_WEIGHT,DH_INPUT,DH_FIELDS };
static lie_status dh_call(mmq_guard *f,unsigned k,unsigned m) {
    return lie_glm53_gpu_qwen_decode_heads(gpu,f[DH_OUT].body,f[DH_PACK].body,
        f[DH_WEIGHT].body,f[DH_INPUT].body,k,m,&error);
}
static void dh_sentinels(mmq_guard *f) {
    mmq_sentinel(f[DH_OUT]);mmq_sentinel(f[DH_PACK]);
}
static void dh_refusals(mmq_guard *f,unsigned k,unsigned m) {
    CHECK(dh_call(f,k,m)==LIE_INVALID);dh_sentinels(f);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    mmq_guard bad[DH_FIELDS];memcpy(bad,f,sizeof(bad));
    for(unsigned i=0;i<DH_FIELDS;++i) {
        lie_glm53_gpu_buffer *view=NULL;
        CHECK(lie_glm53_gpu_view(gpu,f[i].root,MMQ_GUARD+1,f[i].bytes,&view,&error)==LIE_OK);
        bad[i].body=view;CHECK(dh_call(bad,k,m)==LIE_INVALID);dh_sentinels(f);
        CHECK(lie_glm53_gpu_view(gpu,f[i].root,MMQ_GUARD,f[i].bytes-1,&view,&error)==LIE_OK);
        bad[i].body=view;CHECK(dh_call(bad,k,m)==LIE_INVALID);dh_sentinels(f);bad[i]=f[i];
    }
    bad[DH_OUT]=f[DH_WEIGHT];CHECK(dh_call(bad,k,m)==LIE_INVALID);dh_sentinels(f);
    bad[DH_OUT]=f[DH_OUT];bad[DH_INPUT]=f[DH_OUT];
    /* K512 input would exceed the ordinary output. Use the input allocation
     * as both input and output in that shape, so alias rejection is exercised. */
    if(k==512){bad[DH_INPUT]=f[DH_INPUT];bad[DH_OUT]=f[DH_INPUT];}
    CHECK(dh_call(bad,k,m)==LIE_INVALID);dh_sentinels(f);
    bad[DH_OUT]=f[DH_OUT];bad[DH_INPUT]=f[DH_INPUT];bad[DH_PACK]=f[DH_INPUT];
    CHECK(dh_call(bad,k,m)==LIE_INVALID);dh_sentinels(f);
    CHECK(dh_call(f,k,m+1)==LIE_INVALID && dh_call(f,128,m)==LIE_INVALID);dh_sentinels(f);
    /* Actual MMQ candidate build only: a live prepared-map lifetime refuses
     * this scratch consumer before IDs/activations/output mutate. */
    lie_glm53_mmq_routes map;int32_t ids[8]={0};
    CHECK(lie_glm53_mmq_routes_make(1,288,8,&map,&error)==LIE_OK);
    mmq_guard routes=mmq_buffer(map.bytes,NULL),route_ids=mmq_buffer(sizeof(ids),ids);
    lie_glm53_gpu_routes_ticket ticket;
    CHECK(lie_glm53_gpu_routes_begin(gpu,routes.body,route_ids.body,1,288,8,&ticket,&error)==LIE_OK);
    CHECK(dh_call(f,k,m)==LIE_INVALID);dh_sentinels(f);
    CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
}
static void dh_case(unsigned k,unsigned m,unsigned pattern) {
    mmq_new_context();
    fprintf(stderr,"Decode heads: K%u M%u heads64 case%u\n",k,m,pattern);
    size_t row=stride(8,k),weight_bytes=row*m*64u,packed_row=(size_t)(k/32)*36;
    unsigned char *weights=mmq_weights(8,k,m,64);
    float *x=malloc((size_t)64*k*4),*control=malloc((size_t)64*m*4);
    CHECK(x && control);
    for(unsigned h=0;h<64;++h)for(unsigned i=0;i<k;++i) {
        float v=value(i+173*h+23)/64;
        x[(size_t)h*k+i]=pattern==1?(i%2?-0.0f:0.0f):
            pattern==2?ldexpf(v,-21):pattern==3?v*256:v;
    }
    mmq_guard f[]={mmq_buffer((size_t)64*m*4,NULL),
        mmq_buffer(64*packed_row+256,NULL),mmq_buffer(weight_bytes,weights),
        mmq_buffer((size_t)64*k*4,x)};
    if(!pattern)dh_refusals(f,k,m);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(dh_call(f,k,m)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    unsigned char *packed=mmq_read(f[DH_PACK]);
    float *actual=(float *)mmq_read(f[DH_OUT]);
    lie_glm53_gpu_buffer *scratch=alloc(packed_row+4,NULL),*output=alloc(m*4,NULL);
    unsigned char *one_packed=malloc(packed_row+4);CHECK(one_packed);
    for(unsigned h=0;h<64;++h) {
        int32_t id=-1;memcpy(&id,packed+64*packed_row+h*4,4);CHECK(id==(int32_t)h);
        lie_glm53_gpu_buffer *input=NULL;
        CHECK(lie_glm53_gpu_view(gpu,f[DH_INPUT].body,(size_t)h*k*4,k*4,&input,&error)==LIE_OK);
        /* Separate original selected projection and quantizer launches for
         * each head, rather than the new combined grid/addressing wrapper. */
        CHECK(lie_glm53_gpu_qwen_matvec(gpu,output,scratch,f[DH_WEIGHT].body,
            8,k,m,64,h,input,1,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,output,control+(size_t)h*m,m*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,scratch,one_packed,packed_row+4,&error)==LIE_OK);
        CHECK(!memcmp(one_packed,packed+h*packed_row,packed_row));
        if(pattern==1)for(unsigned b=0;b<k/32;++b) {
            CHECK(word16(packed+h*packed_row+b*36)==0);
            for(unsigned i=0;i<32;++i)CHECK(packed[h*packed_row+b*36+4+i]==0);
        }
    }
    CHECK(!memcmp(actual,control,(size_t)64*m*4));
    const unsigned heads[]={0,31,63},rows[]={0,m/2,m-1};
    for(unsigned h=0;h<3;++h)for(unsigned r=0;r<3;++r)
        close_value(actual[(size_t)heads[h]*m+rows[r]],
            dx_packed_dot(weights+((size_t)heads[h]*m+rows[r])*row,8,k,
                packed+heads[h]*packed_row),"Decode head dot conditional on packed activation");
    mmq_unchanged(f[DH_WEIGHT],weights);mmq_unchanged(f[DH_INPUT],x);
    free(one_packed);free(packed);free(actual);free(control);free(x);free(weights);
}
static void decode_heads_comparisons(void) {
    for(unsigned pattern=0;pattern<4;++pattern) {
        dh_case(256,512,pattern);dh_case(512,256,pattern);
    }
}
