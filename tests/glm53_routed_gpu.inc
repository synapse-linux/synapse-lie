/* SPDX-License-Identifier: MIT */
/* Compact-route operator fixtures only. Original-format synthetic weights;
 * independent software binary16 and FP64 dot references, never a CPU forward. */
static size_t routed_fp64_outside;
static int routed_fast_exp_diagnostic;
static size_t routed_fusion_differences,routed_fusion_outside;
static double routed_fusion_max_abs;
static void routed_fp64_observe(float actual,double expected,const char *stage) {
    const double delta=fabs(actual-expected);
    CHECK(isfinite(actual) && isfinite(expected));
    if(delta>peak)peak=delta;
    if(delta>8e-5+5e-5*fabs(expected)) {
        if(routed_fp64_outside<4)fprintf(stderr,
            "%s legacy FP64 threshold: actual %.9g expected %.17g delta %.9g\n",
            stage,actual,expected,delta);
        ++routed_fp64_outside;
    }
}
static double routed_weight(const unsigned char *row,unsigned type,unsigned i) {
    double v=decode(row,type,i);
    if(type==16) {
        const unsigned char *block=row+(i/256)*66;
        const uint32_t bits=word32(block+2+((i%256)/32)*8+4);
        const double scale=half(word16(block))*(2*(bits>>28)+1)*0.125;
        v=scale?mmq_test_half_round(scale)*(v/scale):0;
    }
    return mmq_test_half_round(v);
}
static double routed_dot(const unsigned char *w,const float *decoded,const float *x,
    unsigned type,unsigned k,size_t row) {
    double v=0;
    if(decoded)for(unsigned i=0;i<k;++i)v+=(double)decoded[row*k+i]*x[i];
    else for(unsigned i=0;i<k;++i)v+=routed_weight(w+row*stride(type,k),type,i)*x[i];
    return v;
}
static void routed_case(unsigned t,unsigned h,unsigned f,unsigned e,unsigned s,unsigned pattern) {
    lie_glm53_routed_plan p;lie_glm53_mmq_routes maps;
    CHECK(lie_glm53_routed_plan_make(t,h,f,e,s,&p,&error)==LIE_OK);
    CHECK(lie_glm53_mmq_routes_make(t,e,s,&maps,&error)==LIE_OK);
    unsigned char *wg=mmq_weights(16,h,f,e),*wu=mmq_weights(16,h,f,e),*wd=mmq_weights(10,f,h,e);
    float *x=malloc(p.input_bytes),*narrowed=malloc(p.input_bytes);
    int32_t *ids=malloc(p.assignments*4ull);CHECK(x && narrowed && ids);
    for(size_t i=0;i<p.input_bytes/4;++i) {
        x[i]=value((unsigned)i*17+3)*(pattern==1?32.0f:0.03125f);
        narrowed[i]=(float)mmq_test_half_round(x[i]);
    }
    for(unsigned i=0;i<p.assignments;++i) {
        ids[i]=(int32_t)(pattern==1?(i%7==0?e-1:0):(i*13+i/s)%e);
        if(pattern==2 && i%11==0)ids[i]=-1;
        if(pattern==2 && i%13==0)ids[i]=(int32_t)e;
    }
    mmq_guard g=mmq_buffer(p.gate_bytes,wg),u=mmq_buffer(p.gate_bytes,wu),d=mmq_buffer(p.down_bytes,wd);
    mmq_guard dx=mmq_buffer(p.input_bytes,x),di=mmq_buffer(p.assignments*4ull,ids);
    mmq_guard dm=mmq_buffer(maps.bytes,NULL),scratch=mmq_buffer(p.scratch_bytes,NULL);
    mmq_guard mid=mmq_buffer(p.mid_bytes,NULL),out=mmq_buffer(p.output_bytes,NULL);
    lie_glm53_gpu_buffer *short_down=NULL,*short_scratch=NULL,*unaligned=NULL;
    CHECK(lie_glm53_gpu_view(gpu,d.body,0,p.down_bytes-1,&short_down,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,scratch.body,0,p.scratch_bytes-1,&short_scratch,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,dx.root,MMQ_GUARD+1,p.input_bytes,&unaligned,&error)==LIE_OK);
    mmq_guard rg=mmq_buffer(p.mid_bytes,NULL),ru=mmq_buffer(p.mid_bytes,NULL);
    mmq_guard reference=mmq_buffer(p.mid_bytes,NULL);
    lie_glm53_gpu_routes_ticket ticket,stale={0};
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_routes_begin(gpu,dm.body,di.body,t,e,s,&ticket,&error)==LIE_OK);
    unsigned char *original_maps=mmq_read(dm);
    CHECK(lie_glm53_gpu_qwen_routed(gpu,&p,out.body,mid.body,scratch.body,dx.body,
        g.body,u.body,short_down,&ticket,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_routed(gpu,&p,out.body,mid.body,short_scratch,dx.body,
        g.body,u.body,d.body,&ticket,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_routed(gpu,&p,out.body,mid.body,scratch.body,unaligned,
        g.body,u.body,d.body,&ticket,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_routed(gpu,&p,out.body,mid.body,scratch.body,dx.body,
        g.body,u.body,d.body,&stale,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_routed(gpu,&p,out.body,out.body,scratch.body,dx.body,
        g.body,u.body,d.body,&ticket,&error)==LIE_INVALID);
    mmq_sentinel(mid);mmq_sentinel(out);mmq_sentinel(scratch);mmq_unchanged(dm,original_maps);
    CHECK(lie_glm53_gpu_qwen_routed(gpu,&p,out.body,mid.body,scratch.body,dx.body,
        g.body,u.body,d.body,&ticket,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_routed_projections(gpu,&p,rg.body,ru.body,scratch.body,dx.body,
        g.body,u.body,&ticket,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_swiglu_batch(gpu,reference.body,rg.body,ru.body,p.assignments*f,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    float *middle=(float *)mmq_read(mid),*actual=(float *)mmq_read(out);
    unsigned char *packed=mmq_read(scratch);
    float *separate=(float *)mmq_read(reference);
    const size_t earlier_fp64_outside=routed_fp64_outside;
    size_t case_fusion_differences=0,case_fusion_outside=0;
    double case_fusion_max_abs=0;
    mmq_unchanged(dm,original_maps);mmq_unchanged(dx,x);mmq_unchanged(di,ids);
    mmq_unchanged(g,wg);mmq_unchanged(u,wu);mmq_unchanged(d,wd);
    /* Full encoded-weight/activation references for small matrices. The actual
     * 4096/2048 case uses sampled dots, plus full finite/guard/map checks. */
    const int full=t<=65 && h==256 && f==256;
    float *fg=NULL,*fu=NULL,*fd=NULL;
    if(full) {
        fg=malloc((size_t)e*f*h*4);fu=malloc((size_t)e*f*h*4);fd=malloc((size_t)e*h*f*4);
        CHECK(fg && fu && fd);
        for(size_t row=0;row<(size_t)e*f;++row)for(unsigned i=0;i<h;++i) {
            fg[row*h+i]=(float)routed_weight(wg+row*stride(16,h),16,i);
            fu[row*h+i]=(float)routed_weight(wu+row*stride(16,h),16,i);
        }
        for(size_t row=0;row<(size_t)e*h;++row)for(unsigned i=0;i<f;++i)
            fd[row*f+i]=(float)routed_weight(wd+row*stride(10,f),10,i);
    }
    float *scaled=malloc((size_t)f*4);CHECK(scaled);
    size_t mid_dots=0,down_dots=0;
    for(unsigned slot=0;slot<p.assignments;++slot) {
        if(ids[slot]<0 || ids[slot]>=(int)e) {
            for(unsigned i=0;i<f*4;++i)CHECK(((unsigned char *)middle)[(size_t)slot*f*4+i]==0xa5);
            for(unsigned i=0;i<h*4;++i)CHECK(((unsigned char *)actual)[(size_t)slot*h*4+i]==0xa5);
            continue;
        }
        if(routed_fast_exp_diagnostic) {
            for(unsigned i=0;i<f;++i) {
                const float actual_mid=middle[(size_t)slot*f+i];
                const float reference_mid=separate[(size_t)slot*f+i];
                CHECK(isfinite(actual_mid) && isfinite(reference_mid));
                if(memcmp(&actual_mid,&reference_mid,sizeof(actual_mid))) {
                    const double delta=fabs((double)actual_mid-reference_mid);
                    ++routed_fusion_differences;
                    ++case_fusion_differences;
                    if(delta>routed_fusion_max_abs)routed_fusion_max_abs=delta;
                    if(delta>case_fusion_max_abs)case_fusion_max_abs=delta;
                    if(delta>8e-5+5e-5*fabs((double)reference_mid)) {
                        ++routed_fusion_outside;
                        ++case_fusion_outside;
                    }
                }
            }
        } else CHECK(!memcmp(middle+(size_t)slot*f,separate+(size_t)slot*f,f*4));
        for(unsigned i=0;i<f;++i)CHECK(isfinite(middle[(size_t)slot*f+i]) && fabsf(middle[(size_t)slot*f+i])<=100.0001f);
        for(unsigned i=0;i<h;++i)CHECK(isfinite(actual[(size_t)slot*h+i]));
        const int sample=full || slot==p.assignments-1 || slot%(p.assignments/16+1)==0;
        if(!sample)continue;
        float peak_value=0;for(unsigned i=0;i<f;++i)peak_value=fmaxf(peak_value,fabsf(middle[(size_t)slot*f+i]));
        int exponent=0;if(peak_value)frexpf(peak_value,&exponent);
        int shift=peak_value?14-exponent:0;if(shift< -120)shift=-120;if(shift>120)shift=120;
        const float inverse=ldexpf(1,-shift);float got_inverse;
        memcpy(&got_inverse,packed+p.inverse_offset+slot*4,4);CHECK(got_inverse==inverse);
        for(unsigned i=0;i<f;++i) {
            scaled[i]=(float)mmq_test_half_round(ldexpf(middle[(size_t)slot*f+i],shift));
            CHECK(mmq_test_half(word16(packed+p.scaled_offset+((size_t)slot*f+i)*2))==scaled[i]);
        }
        for(unsigned j=0;j<(full?f:4u);++j) {
            const unsigned i=full?j:(j*683u+slot*37u)%f;
            const size_t row=(size_t)ids[slot]*f+i;
            float a=(float)routed_dot(wg,fg,narrowed+(size_t)(slot/s)*h,16,h,row);
            float b=(float)routed_dot(wu,fu,narrowed+(size_t)(slot/s)*h,16,h,row);
            a=fminf(a,10);b=fmaxf(-10,fminf(b,10));
            routed_fp64_observe(middle[(size_t)slot*f+i],(a/(1+expf(-a)))*b,"compact paired IQ2/clamp dot");++mid_dots;
        }
        for(unsigned j=0;j<(full?h:4u);++j) {
            const unsigned i=full?j:(j*683u+slot*29u)%h;
            const size_t row=(size_t)ids[slot]*h+i;
            routed_fp64_observe(actual[(size_t)slot*h+i],routed_dot(wd,fd,scaled,10,f,row)*inverse,
                "compact Q2 dot conditional on independently checked scaled middle");++down_dots;
        }
    }
    printf("{\"event\":\"compact_expert_case\",\"tokens\":%u,\"hidden\":%u,\"ff\":%u,"
        "\"experts\":%u,\"slots\":%u,\"pattern\":%u,\"pair_tile\":%u,\"down_tile\":%u,"
        "\"full_small_dots\":%s,\"mid_dots\":%zu,\"down_dots\":%zu,"
        "\"fusion_exact\":%s,\"fast_exp_diagnostic\":%s,"
        "\"fusion_differences\":%zu,\"fusion_outside\":%zu,"
        "\"fusion_max_abs\":%.17g,\"legacy_FP64_outside\":%zu}\n",
        t,h,f,e,s,pattern,p.pair_tile,p.down_tile,full?"true":"false",mid_dots,down_dots,
        case_fusion_differences?"false":"true",routed_fast_exp_diagnostic?"true":"false",
        case_fusion_differences,case_fusion_outside,case_fusion_max_abs,
        routed_fp64_outside-earlier_fp64_outside);
    free(wg);free(wu);free(wd);free(x);free(narrowed);free(ids);free(original_maps);
    free(middle);free(actual);free(packed);free(separate);free(scaled);free(fg);free(fu);free(fd);
    mmq_new_context();
}
static void routed_comparisons(int remaining) {
    if(remaining) {
        /* Preserve the original synthetic bytes while skipping unchanged GPU
         * cases. The wide-only mode skips experts 3+8+8+8 at K/M256; it tests
         * only the paired BN64 dispatch affected by the wave pipeline. */
        const unsigned skipped_experts=remaining==4?27u:remaining==2?11u:3u;
        for(size_t i=0;i<skipped_experts*256u*(66u+66u+84u);++i)(void)random_byte();
    } else routed_case(1,256,256,3,2,0);
    if(remaining<2)routed_case(8,256,256,8,8,1);
    if(remaining<3)routed_case(33,256,256,8,8,2);
    if(remaining<4)routed_case(65,256,256,8,8,1);
    routed_case(1024,256,256,8,8,0);
    routed_case(2048,4096,2048,288,8,0);
}
