/* SPDX-License-Identifier: MIT */
/* New composed decode entry only; original score/selection remains the GPU
 * control. Synthetic pools are not model weights or context-fit evidence. */
static void decode_index_save(unsigned visible,unsigned pattern,const char *name,
    const void *data,size_t bytes) {
    const char *directory=getenv("LIE_GLM53_FIXTURE_EVIDENCE");
    if(!directory)return;
    char path[1024];
    int n=snprintf(path,sizeof(path),"%s/decode-index-%u-%u-%s.bin",
        directory,visible,pattern,name);
    CHECK(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wbx");CHECK(f);
    CHECK(fwrite(data,1,bytes,f)==bytes);CHECK(!fclose(f));
}
static void decode_index_case(unsigned visible,unsigned pattern) {
    const unsigned cap=visible==1048576?visible:visible+13;
    const size_t rows=cap/4?cap/4:1;
    uint16_t *pool=malloc(rows*256),*pool_after=malloc(rows*256);
    float query[4096]={0},weights[32]={0},query_after[4096],weights_after[32];
    float *seed=malloc(rows*4),*control_scores=malloc(rows*4),*actual_scores=malloc(rows*4);
    int32_t sentinel[2051],control[2051],actual[2051];
    CHECK(pool && pool_after && seed && control_scores && actual_scores);
    memset(seed,0xa5,rows*4);memset(sentinel,0xa5,sizeof(sentinel));
    for(size_t r=0;r<rows;++r)for(unsigned k=0;k<128;++k)
        pool[r*128+k]=half_encode(pattern?(float)((int)(r%19)-3):value((unsigned)(r*128+k+31)));
    if(pattern) {query[0]=64;weights[0]=pattern==1?-1.0f:pattern==2?0.0f:
        pattern==3?NAN:pattern==4?INFINITY:-INFINITY;}
    else {
        for(unsigned k=0;k<4096;++k)query[k]=value(k+53);
        for(unsigned h=0;h<32;++h)weights[h]=value(h+97);
    }
    dsa_guard pb=dsa_buffer(rows*256,pool),qb=dsa_buffer(sizeof(query),query);
    dsa_guard wb=dsa_buffer(sizeof(weights),weights);
    dsa_guard cs=dsa_buffer(rows*4,seed),as=dsa_buffer(rows*4,seed);
    dsa_guard ci=dsa_buffer(sizeof(sentinel),sentinel),ai=dsa_buffer(sizeof(sentinel),sentinel);
    CHECK(lie_glm53_gpu_index(gpu,ci.body,cs.body,pb.body,qb.body,wb.body,visible,cap,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_index_decode(gpu,ai.body,as.body,pb.body,qb.body,wb.body,visible,cap,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,ci.body,control,sizeof(control),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,ai.body,actual,sizeof(actual),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,cs.body,control_scores,rows*4,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,as.body,actual_scores,rows*4,&error)==LIE_OK);
    CHECK(!memcmp(control,actual,sizeof(control)));
    CHECK(!memcmp(control_scores,actual_scores,rows*4));
    if(visible<=2048) {
        for(unsigned i=0;i<visible;++i)CHECK(actual[i]==(int32_t)i);
        CHECK(!memcmp(actual+visible,sentinel+visible,(2051-visible)*4));
        CHECK(!memcmp(actual_scores,seed,rows*4));
    } else {
        CHECK(!memcmp(actual_scores+visible/4,seed+visible/4,(rows-visible/4)*4));
        for(unsigned i=0;i<3;++i)CHECK(actual[2048+i]==
            (i<visible%4?(int32_t)(visible-visible%4+i):-1));
        if(pattern==1 || pattern==2) {
            /* Independent exact one-coordinate scores and stable CPU order. */
            uint32_t *order=malloc((visible/4)*4);float *rank=malloc((visible/4)*4);
            CHECK(order && rank);
            for(unsigned r=0;r<visible/4;++r) {
                order[r]=r;rank[r]=pattern==2?0.0f:-fmaxf((float)half_decode(pool[r*128]),0.0f);
            }
            selector_order_scores=rank;qsort(order,visible/4,sizeof(*order),selector_compare);
            for(unsigned i=0;i<2048;++i)CHECK(actual[i]==(int32_t)(order[i/4]*4+i%4));
            free(order);free(rank);
        }
    }
    /* Late invalid buffers and geometry must not mutate either output. */
    lie_glm53_gpu_buffer *short_weights=NULL,*unaligned_query=NULL;
    CHECK(lie_glm53_gpu_view(gpu,wb.body,0,4,&short_weights,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,qb.root,DS_GUARD+1,sizeof(query),&unaligned_query,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_index_decode(gpu,ai.body,as.body,pb.body,qb.body,short_weights,visible,cap,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_index_decode(gpu,ai.body,as.body,pb.body,unaligned_query,wb.body,visible,cap,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_index_decode(gpu,qb.body,as.body,pb.body,qb.body,wb.body,visible,cap,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_index_decode(gpu,ai.body,as.body,pb.body,qb.body,wb.body,0,cap,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_index_decode(gpu,ai.body,as.body,pb.body,qb.body,wb.body,cap+1,cap,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_index_decode(gpu,ai.body,as.body,pb.body,qb.body,wb.body,visible,1048577,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_read(gpu,ai.body,actual,sizeof(actual),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,as.body,actual_scores,rows*4,&error)==LIE_OK);
    CHECK(!memcmp(control,actual,sizeof(control)) && !memcmp(control_scores,actual_scores,rows*4));
    CHECK(lie_glm53_gpu_read(gpu,pb.body,pool_after,rows*256,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,qb.body,query_after,sizeof(query),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,wb.body,weights_after,sizeof(weights),&error)==LIE_OK);
    CHECK(!memcmp(pool,pool_after,rows*256) && !memcmp(query,query_after,sizeof(query)) &&
        !memcmp(weights,weights_after,sizeof(weights)));
    dsa_guards(pb);dsa_guards(qb);dsa_guards(wb);dsa_guards(cs);dsa_guards(as);dsa_guards(ci);dsa_guards(ai);
    decode_index_save(visible,pattern,"reference-ids",control,sizeof(control));
    decode_index_save(visible,pattern,"candidate-ids",actual,sizeof(actual));
    decode_index_save(visible,pattern,"reference-scores",control_scores,rows*4);
    decode_index_save(visible,pattern,"candidate-scores",actual_scores,rows*4);
    printf("{\"event\":\"decode_index_case\",\"visible\":%u,\"capacity\":%u,\"pattern\":%u,"
        "\"selected_bytes\":%zu,\"score_bytes\":%zu,\"full_bytes_equal\":true,\"guards_and_inputs_unchanged\":true}\n",
        visible,cap,pattern,sizeof(actual),rows*4);
    free(pool);free(pool_after);free(seed);free(control_scores);free(actual_scores);
}
static void decode_index_only(void) {
    const unsigned frontier[]={1,2048,2049,2051,2052,32772,65540,131076,1048576};
    for(unsigned i=0;i<sizeof(frontier)/sizeof(frontier[0]);++i)decode_index_case(frontier[i],0);
    for(unsigned pattern=1;pattern<=5;++pattern)decode_index_case(2052,pattern);
}
