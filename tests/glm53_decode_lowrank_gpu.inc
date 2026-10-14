/* SPDX-License-Identifier: MIT */
/* Prepared Q8 K128 operator/reference cases in the existing numerical fixture.
 * No GPU admission, model forward, benchmark or model-quality acceptance. */
enum { DL_OUT,DL_PACK,DL_WEIGHT,DL_INPUT,DL_FIELDS };
static lie_status dl_call(mmq_guard *f,unsigned type,unsigned k,unsigned row_group) {
    return lie_glm53_gpu_qwen_matvec(gpu,f[DL_OUT].body,f[DL_PACK].body,
        f[DL_WEIGHT].body,type,k,8192,1,0,f[DL_INPUT].body,row_group,&error);
}
static void dl_sentinels(mmq_guard *f) {
    mmq_sentinel(f[DL_OUT]);mmq_sentinel(f[DL_PACK]);
}
static void dl_refusals(mmq_guard *f,mmq_guard other) {
    const unsigned types[]={10,12,16};
    for(unsigned i=0;i<3;++i) {
        CHECK(dl_call(f,types[i],128,1)==LIE_INVALID);dl_sentinels(f);
    }
    CHECK(dl_call(f,8,127,1)==LIE_INVALID && dl_call(f,8,32,1)==LIE_INVALID);dl_sentinels(f);
    CHECK(dl_call(f,8,128,2)==LIE_INVALID);dl_sentinels(f);
    lie_glm53_qwen_projection group[]={
        {f[DL_OUT].body,f[DL_WEIGHT].body,8,8192,1,0,1},
        {other.body,f[DL_WEIGHT].body,10,8192,1,0,1}};
    /* The first descriptor is valid, but the late K256-format descriptor must
     * refuse the entire K128 group before zero IDs, packing or either output. */
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,f[DL_PACK].body,f[DL_INPUT].body,128,
        group,2,&error)==LIE_INVALID);dl_sentinels(f);mmq_sentinel(other);
    mmq_guard bad[DL_FIELDS];memcpy(bad,f,sizeof(bad));
    for(unsigned field=0;field<DL_FIELDS;++field) {
        lie_glm53_gpu_buffer *view=NULL;
        CHECK(lie_glm53_gpu_view(gpu,f[field].root,MMQ_GUARD+1,f[field].bytes,&view,&error)==LIE_OK);
        bad[field].body=view;CHECK(dl_call(bad,8,128,1)==LIE_INVALID);dl_sentinels(f);
        CHECK(lie_glm53_gpu_view(gpu,f[field].root,MMQ_GUARD,f[field].bytes-1,&view,&error)==LIE_OK);
        bad[field].body=view;CHECK(dl_call(bad,8,128,1)==LIE_INVALID);dl_sentinels(f);bad[field]=f[field];
    }
    bad[DL_INPUT]=f[DL_OUT];CHECK(dl_call(bad,8,128,1)==LIE_INVALID);dl_sentinels(f);
    bad[DL_INPUT]=f[DL_INPUT];bad[DL_PACK]=f[DL_INPUT];
    CHECK(dl_call(bad,8,128,1)==LIE_INVALID);dl_sentinels(f);
    bad[DL_PACK]=f[DL_PACK];bad[DL_OUT]=f[DL_WEIGHT];
    CHECK(dl_call(bad,8,128,1)==LIE_INVALID);dl_sentinels(f);
}
static void dl_case(unsigned pattern) {
    mmq_new_context();
    fprintf(stderr,"Decode low-rank: Q8 K128 M8192 banks1 case%u\n",pattern);
    unsigned char *weights=mmq_weights(8,128,8192,1);
    float x[128];double prepared[128];
    for(unsigned i=0;i<128;++i) {
        float v=value(i+37*pattern)/64;
        x[i]=pattern==1?(i%2?-0.0f:0.0f):pattern==2?ldexpf(v,-21):pattern==3?v*256:v;
    }
    mmq_guard f[]={mmq_buffer(8192*4,NULL),mmq_buffer(4*36+4,NULL),
        mmq_buffer(1114112,weights),mmq_buffer(sizeof(x),x)};
    mmq_guard four=mmq_buffer(8192*4,NULL);
    if(!pattern)dl_refusals(f,four);
    CHECK(dl_call(f,8,128,1)==LIE_OK);
    unsigned char *packed=mmq_read(f[DL_PACK]);
    float *control=(float *)mmq_read(f[DL_OUT]);
    /* Independent low-half scale/code preparation. Finite amax, F32 division
     * and roundf use host inputs; binary16 RNE is evaluated independently.
     * Q8 vector dots do not consume the upper half's sum. Model quality and
     * the complete activation quantizer remain separate acceptance gates. */
    for(unsigned block=0;block<4;++block) {
        float maximum=0;
        for(unsigned i=0;i<32;++i)maximum=fmaxf(maximum,fabsf(x[block*32+i]));
        float scale=maximum/127.0f;double rounded=mmq_test_half_round(scale);
        CHECK(mmq_test_half(word16(packed+block*36))==rounded);
        for(unsigned i=0;i<32;++i) {
            int code=maximum?(int)roundf(x[block*32+i]/scale):0;
            int actual=packed[block*36+4+i];if(actual>127)actual-=256;
            CHECK(actual==code);prepared[block*32+i]=rounded*code;
        }
    }
    int32_t id=-1;memcpy(&id,packed+144,4);CHECK(!id);
    for(unsigned row=0;row<8192;++row) {
        double expected=0;
        for(unsigned i=0;i<128;++i)expected+=decode(weights+(size_t)row*136,8,i)*prepared[i];
        close_value(control[row],expected,"Independent Q8 K128 low-rank operator dot");
    }
    mmq_guard alt[DL_FIELDS];memcpy(alt,f,sizeof(alt));alt[DL_OUT]=four;
    CHECK(dl_call(alt,8,128,4)==LIE_OK);
    float *actual=(float *)mmq_read(four);unsigned char *packed_four=mmq_read(f[DL_PACK]);
    CHECK(!memcmp(control,actual,8192*4) && !memcmp(packed,packed_four,148));
    mmq_unchanged(f[DL_WEIGHT],weights);mmq_unchanged(f[DL_INPUT],x);
    free(weights);free(control);free(actual);free(packed);free(packed_four);
}
static void decode_lowrank_comparisons(void) {
    for(unsigned pattern=0;pattern<4;++pattern)dl_case(pattern);
}
