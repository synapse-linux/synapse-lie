/* SPDX-License-Identifier: MIT */
/* Direct old/new original-format DSA index-score comparison. Synthetic inputs
 * reveal score error, sampled top-k changes and kernel+packing time; they do
 * not qualify original model quality or whole-request performance. */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>
#include "../src/models/glm53/index_scores_prefill.hip.inc"
#include "../src/models/glm53/index_scores_wmma.hip.inc"

static void check(hipError_t err,const char *where) {
    if(err==hipSuccess)return;
    std::fprintf(stderr,"%s: %s\n",where,hipGetErrorString(err));std::exit(2);
}
template<class T> static T *device(const std::vector<T> &host) {
    T *p=nullptr;check(hipMalloc(&p,host.size()*sizeof(T)),"allocate");
    check(hipMemcpy(p,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice),"upload");
    return p;
}
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
static void run_candidate_count_cases() {
    unsigned checked=0;
    for(const auto &shape: {std::pair<unsigned,unsigned>{2044,9},
                            std::pair<unsigned,unsigned>{131055,17}}) {
        const unsigned position=shape.first,tokens=shape.second;
        const unsigned stride=(position+tokens)/4;
        std::vector<float> scores((size_t)tokens*stride,0.0f),cuts(tokens);
        for(unsigned t=0;t<tokens;++t) {
            cuts[t]=t%4==0?-INFINITY:t%4==1?0.0f:t%4==2?INFINITY:NAN;
            for(unsigned row=0;row<(position+t+1)/4;++row)
                scores[(size_t)t*stride+row]=float(int((row*37+t*13)%101)-50);
            if((position+t+1)/4>3) {
                scores[(size_t)t*stride]=NAN;
                scores[(size_t)t*stride+1]=INFINITY;
                scores[(size_t)t*stride+2]=-INFINITY;
                scores[(size_t)t*stride+3]=-0.0f;
            }
        }
        constexpr unsigned sentinel=0xdeadbeefu;
        std::vector<unsigned> output(tokens+6,sentinel);
        float *ds=device(scores),*dt=device(cuts);
        unsigned *dc=device(output);
        hipLaunchKernelGGL(index_count_candidates,dim3(tokens),dim3(256),0,0,
            dc+3,ds,dt,position,stride);
        check(hipDeviceSynchronize(),"candidate count wait");
        check(hipMemcpy(output.data(),dc,output.size()*sizeof(unsigned),
            hipMemcpyDeviceToHost),"candidate count download");
        for(unsigned i=0;i<3;++i)
            if(output[i]!=sentinel || output[tokens+3+i]!=sentinel) {
                std::fprintf(stderr,"Candidate count output overrun\n");std::exit(3);
            }
        for(unsigned t=0;t<tokens;++t) {
            unsigned expected=0,rows=position+t+1>2048?(position+t+1)/4:0;
            for(unsigned row=0;row<rows;++row) {
                float score=scores[(size_t)t*stride+row];
                expected+=!(score<cuts[t] && std::isfinite(score));
            }
            expected|=rows && cuts[t]==-INFINITY?0x80000000u:0u;
            if(output[t+3]!=expected) {
                std::fprintf(stderr,"Candidate count mismatch: position=%u token=%u got=%u expected=%u\n",
                    position,t,output[t+3],expected);
                std::exit(3);
            }
            ++checked;
        }
        check(hipFree(ds),"free candidate scores");
        check(hipFree(dt),"free candidate thresholds");
        check(hipFree(dc),"free candidate counts");
    }
    std::printf("{\"candidate_count_queries\":%u,\"original_weights\":false}\n",checked);
}
#endif
#if LIE_GLM53_INDEX_WMMA_BOUND
/* Compare two launch grids on one untouched 128K-shaped score snapshot.
 * This is a component fixture, not an original-weight quality witness. */
enum class RefinePattern { Mixed, Fallback, Floor };
static void run_refine_cap_128k(unsigned position,unsigned tokens,RefinePattern pattern,
    const char *dump_path=nullptr,unsigned capacity=131200,
    unsigned first_cap=1024,unsigned second_cap=256) {
    const bool fallback=pattern==RefinePattern::Fallback;
    const bool floor=pattern==RefinePattern::Floor;
    /* Production score stride is context/4, not the last visible row count. */
    const unsigned stride=capacity/4,key_rows=(position+tokens)/4;
    if((capacity!=131200 && capacity!=262272) ||
       (first_cap!=1024 && first_cap!=256 && first_cap!=128) ||
       (second_cap!=256 && second_cap!=128 && second_cap!=64) ||
       first_cap<=second_cap || key_rows%32768)std::exit(3);
    const size_t cells=(size_t)tokens*stride;
    std::vector<__half> keys((size_t)key_rows*128);
    std::vector<float> query((size_t)tokens*4096),weights((size_t)tokens*32);
    std::vector<float> scores(cells),cuts(tokens);
    for(size_t i=0;i<keys.size();++i)
        keys[i]=__float2half_rn(float(int((i*43+i/128)%509)-254)*0.002f);
    for(size_t i=0;i<query.size();++i)
        query[i]=float(int((i*37+i/128)%1021)-510)*0.0013f;
    for(size_t i=0;i<weights.size();++i)
        weights[i]=float(int((i*17+i/32)%211)-105)*0.004f;
    uint64_t passing=0,live=0;
    for(unsigned t=0;t<tokens;++t) {
        cuts[t]=fallback?-INFINITY:floor?0.0f:(t%4==0?0.33f:0.49f);
        unsigned rows=(position+t+1)/4;
        live+=rows;
        for(unsigned row=0;row<stride;++row) {
            /* Odd multiply permutes the 32,768 row IDs. Its first 512 ranks
             * avoid the final four rows, keeping 512 visible candidates in
             * every query of this 17-token 128K boundary case. */
            bool chosen=((row*0x9e3779b1u)&32767u)<512u;
            float score=floor?(chosen?1.0f:-1.0f):
                float(int((row*37+t*13)%101)-50)*0.01f;
            if(floor) {
                if(row==0)score=NAN;
                if(row==20)score=INFINITY;
                if(row==81)score=-INFINITY;
            } else {
                if(row==0)score=NAN;
                if(row==1)score=INFINITY;
                if(row==2)score=-INFINITY;
            }
            scores[(size_t)t*stride+row]=score;
            if(row<rows)passing+=!(score<cuts[t] && std::isfinite(score));
        }
    }
    if(floor && passing!=(uint64_t)tokens*(key_rows/32768)*512) {
        std::fprintf(stderr,"Invalid refinement floor fixture\n");
        std::exit(3);
    }
    __half *dk=device(keys);
    float *dq=device(query),*dw=device(weights),*dt=device(cuts);
    float *da=device(scores),*db=device(scores);
    std::vector<float> a(cells),b(cells);
    hipEvent_t start,stop;
    check(hipEventCreate(&start),"refine cap start event");
    check(hipEventCreate(&stop),"refine cap stop event");
    for(unsigned arm=0;arm<2;++arm) {
        unsigned cap=arm?second_cap:first_cap;
        float *out=arm?db:da;
        hipLaunchKernelGGL(index_refine_scores,
            dim3(std::min((key_rows+7)/8,cap),tokens),dim3(256),0,0,
            out,dk,dq,dw,dt,position,stride);
        check(hipGetLastError(),"refine cap warmup launch");
    }
    check(hipDeviceSynchronize(),"refine cap warmup wait");
    float times[2][3]={};
    for(unsigned rep=0;rep<3;++rep)for(unsigned order=0;order<2;++order) {
        unsigned arm=(rep+order)&1;
        unsigned cap=arm?second_cap:first_cap;
        float *out=arm?db:da;
        check(hipMemcpy(out,scores.data(),cells*sizeof(float),hipMemcpyHostToDevice),
            "restore approximate scores");
        check(hipEventRecord(start),"refine cap record start");
        hipLaunchKernelGGL(index_refine_scores,
            dim3(std::min((key_rows+7)/8,cap),tokens),dim3(256),0,0,
            out,dk,dq,dw,dt,position,stride);
        check(hipGetLastError(),"refine cap launch");
        check(hipEventRecord(stop),"refine cap record stop");
        check(hipEventSynchronize(stop),"refine cap wait");
        check(hipEventElapsedTime(&times[arm][rep],start,stop),"refine cap time");
        if(rep==0)check(hipMemcpy((arm?b:a).data(),out,cells*sizeof(float),
            hipMemcpyDeviceToHost),"download refined scores");
    }
    if(std::memcmp(a.data(),b.data(),cells*sizeof(float))) {
        std::fprintf(stderr,"Refinement cap outputs differ: position=%u tokens=%u\n",
            position,tokens);
        std::exit(3);
    }
    if(dump_path) {
        FILE *file=std::fopen(dump_path,"wb");
        if(!file) {
            std::fprintf(stderr,"Cannot open refinement output: %s\n",dump_path);
            std::exit(2);
        }
        size_t written=std::fwrite(a.data(),sizeof(float),cells,file);
        int close_status=std::fclose(file);
        if(written!=cells || close_status) {
            std::fprintf(stderr,"Cannot write complete refinement output: %s\n",dump_path);
            std::exit(2);
        }
    }
    float raw_times[2][3];
    std::memcpy(raw_times,times,sizeof(times));
    std::sort(times[0],times[0]+3);
    std::sort(times[1],times[1]+3);
    std::printf("{\"position\":%u,\"tokens\":%u,\"score_stride\":%u,\"fallback\":%s,\"floor\":%s,"
        "\"passing_rows\":%llu,\"live_rows\":%llu,"
        "\"equal_f32_bytes\":true,\"cap%u_ms_median\":%.9g,"
        "\"cap%u_ms_median\":%.9g,"
        "\"cap%u_ms_raw\":[%.9g,%.9g,%.9g],"
        "\"cap%u_ms_raw\":[%.9g,%.9g,%.9g],"
        "\"original_weights\":false}\n",
        position,tokens,stride,fallback?"true":"false",floor?"true":"false",
        (unsigned long long)passing,(unsigned long long)live,
        first_cap,times[0][1],second_cap,times[1][1],
        first_cap,raw_times[0][0],raw_times[0][1],raw_times[0][2],
        second_cap,raw_times[1][0],raw_times[1][1],raw_times[1][2]);
    check(hipEventDestroy(start),"destroy refine cap start");
    check(hipEventDestroy(stop),"destroy refine cap stop");
    check(hipFree(dk),"free refine cap keys");
    check(hipFree(dq),"free refine cap query");
    check(hipFree(dw),"free refine cap weights");
    check(hipFree(dt),"free refine cap cuts");
    check(hipFree(da),"free cap1024 scores");
    check(hipFree(db),"free cap256 scores");
}
#endif
#if LIE_GLM53_INDEX_KEYMAX_PARALLEL
static void run_keymax_parity() {
    unsigned checked=0;
    for(unsigned rows: {8192u,32768u,65536u}) {
        std::vector<__half> keys((size_t)rows*128);
        for(size_t i=0;i<keys.size();++i)
            keys[i]=__float2half_rn(float(int((i*43)%509)-254)*0.002f);
        __half *pool=device(keys);
        float *original=nullptr,*candidate=nullptr;
        const unsigned ctas=std::min((rows*128u+4095u)/4096u,1024u);
        check(hipMalloc(&original,sizeof(float)),"allocate original maximum");
        check(hipMalloc(&candidate,(ctas+1)*sizeof(float)),"allocate parallel maximum");
        for(unsigned special=0;special<4;++special) {
            keys[17]=__float2half_rn(special==1?INFINITY:
                special==2?-INFINITY:special==3?NAN:-0.0f);
            check(hipMemcpy(pool+17,keys.data()+17,sizeof(__half),hipMemcpyHostToDevice),
                "upload maximum special case");
            hipLaunchKernelGGL(index_refine_key_max,dim3(1),dim3(256),0,0,
                original,pool,rows);
            hipLaunchKernelGGL(index_refine_key_max_parts,dim3(ctas),dim3(256),0,0,
                candidate+1,pool,rows);
            hipLaunchKernelGGL(index_refine_key_max_merge,dim3(1),dim3(256),0,0,
                candidate,candidate+1,ctas);
            check(hipDeviceSynchronize(),"maximum comparison wait");
            float a=0,b=0;
            check(hipMemcpy(&a,original,sizeof(float),hipMemcpyDeviceToHost),
                "download original maximum");
            check(hipMemcpy(&b,candidate,sizeof(float),hipMemcpyDeviceToHost),
                "download parallel maximum");
            if(std::memcmp(&a,&b,sizeof(float))) {
                std::fprintf(stderr,"Key maximum mismatch: rows=%u special=%u\n",rows,special);
                std::exit(3);
            }
            ++checked;
        }
        check(hipFree(pool),"free maximum pool");
        check(hipFree(original),"free original maximum");
        check(hipFree(candidate),"free parallel maximum");
    }
    std::printf("{\"keymax_parallel_equal_cases\":%u,\"original_weights\":false}\n",checked);
}
#endif
static void run(unsigned position,unsigned tokens,bool subnormal_edge=false) {
    const unsigned pools=(position+tokens)/4,stride=pools;
    const size_t count=(size_t)tokens*stride,qcount=(size_t)tokens*4096;
    std::vector<__half> keys((size_t)pools*128);
    std::vector<float> query(qcount),weights((size_t)tokens*32);
    std::vector<float> old(count,0),candidate(count,0);
    for(size_t i=0;i<keys.size();++i)
        keys[i]=__float2half_rn(float(int((i*43+i/128)%509)-254)*0.002f);
    for(size_t i=0;i<query.size();++i)
        query[i]=float(int((i*37+i/128)%1021)-510)*0.0013f;
    for(size_t i=0;i<weights.size();++i)
        weights[i]=float(int((i*17+i/32)%211)-105)*0.004f;
    if(subnormal_edge) {
        /* A normal-key rank-512 row can lose to a row whose extra F16
         * subnormal terms are material in the scalar F32 score. If WMMA
         * discards those terms, the bounded refinement must still recover
         * the exact top-512; this is deliberately not original model data. */
        std::fill(query.begin(),query.end(),0.0f);
        std::fill(weights.begin(),weights.end(),0.0f);
        for(unsigned d=0;d<128;++d)query[d]=1.0f;
        weights[0]=32.0f;
        for(unsigned row=0;row<pools;++row)for(unsigned d=0;d<128;++d) {
            float value=d<64?(row<512?0.0001f:0.00009f):
                (row<512?0.0f:0.00005f);
            keys[(size_t)row*128+d]=__float2half_rn(value);
        }
        if(!(__half2float(keys[(size_t)512*128+64])<0x1p-14f)) {
            std::fprintf(stderr,"Subnormal fixture input rounded to normal\n");
            std::exit(3);
        }
        double winner=32.0*__half2float(keys[0]);
        double challenger_normal=32.0*__half2float(keys[(size_t)512*128]);
        double challenger_exact=challenger_normal+
            32.0*__half2float(keys[(size_t)512*128+64]);
        double error=2.0e-4*1.002*__half2float(keys[0])*32.0+1.0e-6;
        if(!(challenger_exact>winner && challenger_normal<winner-2.0*error)) {
            std::fprintf(stderr,"Subnormal fixture does not cross the bound\n");
            std::exit(3);
        }
    }
    __half *dk=device(keys),*packed=nullptr;
    float *dq=device(query),*dw=device(weights),*da=device(old),*db=device(candidate);
    check(hipMalloc(&packed,qcount*2*sizeof(__half)),"allocate packed query");
    hipEvent_t start,stop;check(hipEventCreate(&start),"start event");
    check(hipEventCreate(&stop),"stop event");
    auto old_launch=[&]() {
        hipLaunchKernelGGL(index_scores_prefill,dim3(pools,tokens),dim3(256),0,0,
            da,dk,dq,dw,position,stride);
    };
    auto new_launch=[&]() {
        hipLaunchKernelGGL(index_pack_query_halves,dim3((qcount+255)/256),dim3(256),
            0,0,dq,packed,qcount);
        hipLaunchKernelGGL(index_scores_wmma16,
            dim3((pools+15)/16,(tokens+15)/16),dim3(32),0,0,
            db,dk,packed,dw,position,stride,tokens);
    };
    old_launch();new_launch();check(hipDeviceSynchronize(),"warmup");
    float old_ms[3],new_ms[3];
    for(unsigned rep=0;rep<3;++rep) {
        check(hipEventRecord(start),"old start");old_launch();
        check(hipEventRecord(stop),"old stop");check(hipEventSynchronize(stop),"old wait");
        check(hipEventElapsedTime(&old_ms[rep],start,stop),"old time");
        check(hipEventRecord(start),"new start");new_launch();
        check(hipEventRecord(stop),"new stop");check(hipEventSynchronize(stop),"new wait");
        check(hipEventElapsedTime(&new_ms[rep],start,stop),"new time");
    }
    check(hipMemcpy(old.data(),da,count*4,hipMemcpyDeviceToHost),"old download");
    check(hipMemcpy(candidate.data(),db,count*4,hipMemcpyDeviceToHost),"new download");
    size_t unequal=0,nonfinite=0,live=0;double max_abs=0,max_rel=0;
    for(unsigned t=0;t<tokens;++t) {
        unsigned n=(position+t+1)/4;
        if(position+t+1<=2048)continue;
        for(unsigned row=0;row<n;++row) {
            size_t at=(size_t)t*stride+row;
            float x=old[at],y=candidate[at];
            ++live;unequal+=std::memcmp(&x,&y,4)!=0;
            nonfinite+=!std::isfinite(x)||!std::isfinite(y);
            double delta=std::fabs(double(x)-y);
            max_abs=std::max(max_abs,delta);
            max_rel=std::max(max_rel,delta/std::max(1.0e-5,std::fabs(double(x))));
        }
    }
    unsigned sampled=0,topk_changed_rows=0,topk_set_changed_rows=0;
    size_t topk_differences=0,topk_set_differences=0;
    const float epsilon[3]={1.0e-6f,1.0e-5f,1.0e-4f};
    unsigned refined_changed_rows[3]={};
    size_t refined_scores[3]={};
    std::vector<int32_t> preview((size_t)tokens*2051);
    for(unsigned t=0;t<tokens;++t) {
        if(position+t+1<=2048)continue;
        unsigned n=(position+t+1)/4;
        std::vector<unsigned> a(n),b(n);
        std::iota(a.begin(),a.end(),0);std::iota(b.begin(),b.end(),0);
        auto greater=[&](unsigned x,unsigned y,const std::vector<float>& scores) {
            float vx=scores[(size_t)t*stride+x],vy=scores[(size_t)t*stride+y];
            return vx>vy || (vx==vy && x<y);
        };
        std::sort(a.begin(),a.end(),[&](unsigned x,unsigned y){return greater(x,y,old);});
        std::sort(b.begin(),b.end(),[&](unsigned x,unsigned y){return greater(x,y,candidate);});
        preview[(size_t)t*2051+511*4]=static_cast<int32_t>(b[511]*4);
        float threshold=candidate[(size_t)t*stride+b[511]];
        for(unsigned e=0;e<3;++e) {
            std::vector<float> fixed(candidate.begin()+(size_t)t*stride,
                                     candidate.begin()+(size_t)t*stride+n);
            for(unsigned row=0;row<n;++row)if(fixed[row]>=threshold-epsilon[e]) {
                fixed[row]=old[(size_t)t*stride+row];++refined_scores[e];
            }
            std::vector<unsigned> c(n);std::iota(c.begin(),c.end(),0);
            std::sort(c.begin(),c.end(),[&](unsigned x,unsigned y) {
                return fixed[x]>fixed[y] || (fixed[x]==fixed[y] && x<y);
            });
            unsigned changed=0;
            for(unsigned i=0;i<512;++i)changed+=a[i]!=c[i];
            refined_changed_rows[e]+=changed!=0;
        }
        unsigned changed=0;
        for(unsigned i=0;i<std::min(512u,n);++i)changed+=a[i]!=b[i];
        topk_differences+=changed;
        topk_changed_rows+=changed!=0;
        a.resize(std::min(512u,n));b.resize(std::min(512u,n));
        std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
        unsigned set_changed=0;
        for(size_t i=0;i<a.size();++i)set_changed+=a[i]!=b[i];
        topk_set_differences+=set_changed;
        topk_set_changed_rows+=set_changed!=0;
        ++sampled;
    }
    int32_t *dp=device(preview);
    float *dt=nullptr;check(hipMalloc(&dt,(tokens+1)*sizeof(float)),"threshold allocation");
#if LIE_GLM53_INDEX_WMMA_BOUND
    hipLaunchKernelGGL(index_refine_key_max,dim3(1),dim3(256),0,0,
        dt+tokens,dk,pools);
    hipLaunchKernelGGL(index_refine_threshold_bound,dim3(tokens),dim3(256),0,0,
        dt,db,dp,dq,dw,dt+tokens,position,stride);
#else
    hipLaunchKernelGGL(index_refine_threshold,dim3(tokens),dim3(1),0,0,
        dt,db,dp,position,stride);
#endif
    check(hipDeviceSynchronize(),"threshold wait");
    std::vector<float> cuts(tokens);
    check(hipMemcpy(cuts.data(),dt,tokens*sizeof(float),hipMemcpyDeviceToHost),
        "threshold download");
    hipLaunchKernelGGL(index_refine_scores,
        dim3(std::min((pools+7)/8,
            (unsigned)LIE_GLM53_INDEX_REFINE_CTA_CAP),tokens),dim3(256),0,0,
        db,dk,dq,dw,dt,position,stride);
    check(hipDeviceSynchronize(),"refine wait");
    std::vector<float> gpu_refined(count);
    check(hipMemcpy(gpu_refined.data(),db,count*4,hipMemcpyDeviceToHost),"refined download");
    unsigned gpu_refined_changed_rows=0;size_t gpu_refined_scores=0;
    for(unsigned t=0;t<tokens;++t) {
        if(position+t+1<=2048)continue;
        unsigned n=(position+t+1)/4;
#if !LIE_GLM53_INDEX_WMMA_BOUND
        float threshold=candidate[(size_t)t*stride+(unsigned)preview[(size_t)t*2051+511*4]/4];
#endif
        std::vector<unsigned> a(n),b(n);
        std::iota(a.begin(),a.end(),0);std::iota(b.begin(),b.end(),0);
        for(unsigned row=0;row<n;++row) {
        bool should_refine=
#if LIE_GLM53_INDEX_WMMA_BOUND
            candidate[(size_t)t*stride+row]>=cuts[t];
#else
            candidate[(size_t)t*stride+row]>=threshold-1.0e-4f;
#endif
            gpu_refined_scores+=should_refine;
            if(should_refine && std::memcmp(&gpu_refined[(size_t)t*stride+row],
                                             &old[(size_t)t*stride+row],4)!=0) {
                std::fprintf(stderr,"GPU F32 refinement differs at token %u pool %u\n",t,row);
                std::exit(3);
            }
        }
        auto ordered=[&](unsigned x,unsigned y,const std::vector<float>& values) {
            float vx=values[(size_t)t*stride+x],vy=values[(size_t)t*stride+y];
            return vx>vy || (vx==vy && x<y);
        };
        std::sort(a.begin(),a.end(),[&](unsigned x,unsigned y){return ordered(x,y,old);});
        std::sort(b.begin(),b.end(),[&](unsigned x,unsigned y){return ordered(x,y,gpu_refined);});
        gpu_refined_changed_rows+=!std::equal(a.begin(),a.begin()+512,b.begin());
    }
    std::sort(old_ms,old_ms+3);std::sort(new_ms,new_ms+3);
    std::printf("{\"position\":%u,\"tokens\":%u,\"pools\":%u,"
        "\"subnormal_edge\":%s,"
        "\"live_scores\":%zu,\"unequal_f32\":%zu,\"nonfinite\":%zu,"
        "\"max_abs\":%.9g,\"max_rel\":%.9g,\"checked_topk_rows\":%u,"
        "\"topk_changed_rows\":%u,\"topk_order_differences\":%zu,"
        "\"topk_set_changed_rows\":%u,\"topk_set_differences\":%zu,"
        "\"refined_topk_changed_rows\":[%u,%u,%u],"
        "\"refined_scores\":[%zu,%zu,%zu],\"refine_epsilon\":[1e-6,1e-5,1e-4],"
        "\"gpu_refined_topk_changed_rows\":%u,\"gpu_refined_scores\":%zu,"
        "\"input_scaled_bound\":%s,"
        "\"old_ms_median\":%.9g,"
        "\"wmma_with_pack_ms_median\":%.9g,\"original_weights\":false}\n",
        position,tokens,pools,subnormal_edge?"true":"false",
        live,unequal,nonfinite,max_abs,max_rel,
        sampled,topk_changed_rows,topk_differences,
        topk_set_changed_rows,topk_set_differences,
        refined_changed_rows[0],refined_changed_rows[1],refined_changed_rows[2],
        refined_scores[0],refined_scores[1],refined_scores[2],
        gpu_refined_changed_rows,gpu_refined_scores,
#if LIE_GLM53_INDEX_WMMA_BOUND
        "true",
#else
        "false",
#endif
        old_ms[1],new_ms[1]);
    if(nonfinite || gpu_refined_changed_rows)std::exit(1);
    check(hipEventDestroy(start),"destroy start");check(hipEventDestroy(stop),"destroy stop");
    check(hipFree(dk),"free keys");check(hipFree(dq),"free query");
    check(hipFree(dw),"free weights");check(hipFree(da),"free old");
    check(hipFree(db),"free new");check(hipFree(packed),"free pack");
    check(hipFree(dp),"free preview");check(hipFree(dt),"free threshold");
}
int main(int argc,char **argv) {
    (void)argv;
#if LIE_GLM53_INDEX_WMMA_BOUND
    if(argc==2 && !std::strcmp(argv[1],"--bound-subnormal-edge")) {
        run(4095,1,true);return 0;
    }
    if(argc==2 && !std::strcmp(argv[1],"--refine-cap-128k")) {
        run_refine_cap_128k(131055,17,RefinePattern::Mixed);
        run_refine_cap_128k(131071,1,RefinePattern::Fallback);
        return 0;
    }
    if(argc==5 && !std::strcmp(argv[1],"--refine-dpp-dump")) {
        run_refine_cap_128k(131055,17,RefinePattern::Mixed,argv[2]);
        run_refine_cap_128k(131071,1,RefinePattern::Fallback,argv[3]);
        run_refine_cap_128k(131055,17,RefinePattern::Floor,argv[4]);
        return 0;
    }
    if(argc==2 && !std::strcmp(argv[1],"--refine-cap-128-vs-256")) {
        for(unsigned capacity: {131200u,262272u}) {
            unsigned last=capacity-128;
            run_refine_cap_128k(last-17,17,RefinePattern::Mixed,
                nullptr,capacity,256,128);
            run_refine_cap_128k(last-1,1,RefinePattern::Fallback,
                nullptr,capacity,256,128);
            run_refine_cap_128k(last-17,17,RefinePattern::Floor,
                nullptr,capacity,256,128);
        }
        return 0;
    }
    if(argc==2 && !std::strcmp(argv[1],"--refine-cap-64-vs-128")) {
        for(unsigned capacity: {131200u,262272u}) {
            unsigned last=capacity-128;
            run_refine_cap_128k(last-17,17,RefinePattern::Mixed,
                nullptr,capacity,128,64);
            run_refine_cap_128k(last-1,1,RefinePattern::Fallback,
                nullptr,capacity,128,64);
            run_refine_cap_128k(last-17,17,RefinePattern::Floor,
                nullptr,capacity,128,64);
        }
        return 0;
    }
#endif
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
    if(argc==2 && !std::strcmp(argv[1],"--candidate-count-only")) {
        run_candidate_count_cases();return 0;
    }
#endif
    if(argc!=1)return 2;
    run(2044,9);run(14336,2048);
#if LIE_GLM53_INDEX_KEYMAX_PARALLEL
    run_keymax_parity();
#endif
    return 0;
}
