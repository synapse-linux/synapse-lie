/* SPDX-License-Identifier: MIT */
/* Existing synthetic numerical fixture only; compiled, not GPU-admitted.
 * Full output comparison tests reuse/mapping/channel changes against separate
 * original MMQ launches. Sampled FP64 dots decode supplied packed input bytes;
 * they do not independently qualify activation packing or model quality. */
#include "glm53_mmq_reference.h"
#include "glm53_full_shapes.h"
#include <limits.h>
enum { MMQ_GUARD=64 };
typedef struct mmq_guard {
    lie_glm53_gpu_buffer *root,*body;
    size_t bytes;
} mmq_guard;
static mmq_guard mmq_buffer(size_t bytes,const void *source) {
    mmq_guard b={alloc(bytes+2*MMQ_GUARD,NULL),NULL,bytes};
    lie_glm53_gpu_buffer *tail=NULL;
    unsigned char sentinel[MMQ_GUARD];memset(sentinel,0xa5,sizeof(sentinel));
    CHECK(lie_glm53_gpu_write(gpu,b.root,sentinel,MMQ_GUARD,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,b.root,MMQ_GUARD,bytes,&b.body,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,b.root,MMQ_GUARD+bytes,MMQ_GUARD,&tail,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,tail,sentinel,MMQ_GUARD,&error)==LIE_OK);
    unsigned char *initial=NULL;
    if(!source) {
        initial=malloc(bytes);CHECK(initial);memset(initial,0xa5,bytes);source=initial;
    }
    CHECK(lie_glm53_gpu_write(gpu,b.body,source,bytes,&error)==LIE_OK);
    free(initial);return b;
}
static void mmq_guards(mmq_guard b) {
    unsigned char actual[MMQ_GUARD],sentinel[MMQ_GUARD];
    lie_glm53_gpu_buffer *tail=NULL;
    memset(sentinel,0xa5,sizeof(sentinel));
    CHECK(lie_glm53_gpu_read(gpu,b.root,actual,MMQ_GUARD,&error)==LIE_OK);
    CHECK(!memcmp(actual,sentinel,sizeof(actual)));
    CHECK(lie_glm53_gpu_view(gpu,b.root,MMQ_GUARD+b.bytes,MMQ_GUARD,&tail,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,tail,actual,MMQ_GUARD,&error)==LIE_OK);
    CHECK(!memcmp(actual,sentinel,sizeof(actual)));
}
static unsigned char *mmq_read(mmq_guard b) {
    unsigned char *data=malloc(b.bytes);CHECK(data);
    CHECK(lie_glm53_gpu_read(gpu,b.body,data,b.bytes,&error)==LIE_OK);
    mmq_guards(b);return data;
}
static void mmq_unchanged(mmq_guard b,const void *expected) {
    unsigned char *data=mmq_read(b);
    CHECK(!memcmp(data,expected,b.bytes));free(data);
}
static void mmq_sentinel(mmq_guard b) {
    unsigned char *data=mmq_read(b);
    for(size_t i=0;i<b.bytes;++i)CHECK(data[i]==0xa5);
    free(data);
}
static void mmq_new_context(void) {
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
}
static unsigned char *mmq_weights(unsigned type,unsigned k,unsigned m,unsigned e) {
    size_t row=stride(type,k),bytes=row*m*e;
    unsigned char *weights=malloc(bytes);CHECK(weights);
    size_t block_bytes=type==8?34:type==10?84:type==12?144:66;
    for(size_t at=0;at<bytes;at+=block_bytes) {
        unsigned char *b=weights+at;
        for(size_t j=0;j<block_bytes;++j)b[j]=(unsigned char)random_byte();
        size_t d=type==10?80:0;
        /* Include non-power-of-two stored scales: affine loader products
         * require binary16 rounding, not naive FP64 dequantization. */
        b[d]=(unsigned char)((at/block_bytes)%2);b[d+1]=0x1c;
        if(type==10 || type==12){b[d+2]=1;b[d+3]=0x14;}
    }
    return weights;
}
static double mmq_d4_dot(const unsigned char *row,unsigned type,unsigned k,
    const unsigned char *packed,unsigned packed_row,unsigned rows) {
    double expected=0;
    for(unsigned i=0;i<k;++i) {
        const unsigned char *a=packed+((size_t)(i/128)*rows+packed_row)*144;
        float scale;memcpy(&scale,a+4*((i%128)/32),4);
        expected+=decode(row,type,i)*scale*mmq_test_code(a,i%128);
    }
    return expected;
}
static void mmq_samples(const lie_glm53_mmq_plan *p,const unsigned char *weights,
    const unsigned char *packed,const int32_t *ids,const int32_t *inverse,
    const float *actual) {
    unsigned assignments[]={0,p->assignments/2,p->assignments-1};
    unsigned rows[]={0,p->rows/2,p->rows-1};
    size_t row_bytes=stride(p->type,p->columns);
    for(unsigned ai=0;ai<3;++ai) {
        unsigned a=assignments[ai],e=ids?(unsigned)ids[a]:0;
        int32_t sorted=inverse?inverse[a]:(int32_t)a;
        for(unsigned ri=0;ri<3;++ri) {
            unsigned r=rows[ri];double expected=0;
            if(sorted>=0) {
                const unsigned char *w=weights+((size_t)e*p->rows+r)*row_bytes;
                expected=p->type==10 || p->type==12?
                    mmq_test_affine_dot(w,p->type,p->columns,packed,
                        (unsigned)sorted,p->assignments):
                    mmq_d4_dot(w,p->type,p->columns,packed,(unsigned)sorted,p->assignments);
            }
            close_value(actual[(size_t)a*p->rows+r],expected,
                "MMQ sampled dot conditional on packed activation");
        }
    }
}
static void mmq_group_case(unsigned k,unsigned m,unsigned t,unsigned experts,
    unsigned slots,unsigned unique,const unsigned *types,unsigned count,
    unsigned tile,unsigned pattern) {
    CHECK(count && count<=6);mmq_new_context();
    fprintf(stderr,"MMQ group: K%u M%u T%u E%u U%u unique%u tile%u pattern%u\n",
        k,m,t,experts,slots,unique,tile,pattern);
    lie_glm53_mmq_plan plans[6];
    lie_glm53_mmq_projection projection[6];
    mmq_guard weights[6],out[6],control[6],separate[6];
    unsigned char *host_w[6]={0},*host_control[6]={0};
    for(unsigned i=0;i<count;++i) {
        unsigned rows=m==37?m+i*9:m;
        CHECK(lie_glm53_mmq_plan_make(types[i],k,rows,t,experts,slots,
            unique,tile,&plans[i],&error)==LIE_OK);
    }
    lie_glm53_mmq_group group;
    CHECK(lie_glm53_mmq_group_make(plans,count,&group,&error)==LIE_OK);
    float *input=malloc(plans[0].input_bytes);CHECK(input);
    for(unsigned row=0;row<plans[0].input_rows;++row)for(unsigned i=0;i<k;++i)
        input[(size_t)row*k+i]=value(i+row*17)/31;
    mmq_guard dx=mmq_buffer(plans[0].input_bytes,input);
    mmq_guard scratch=mmq_buffer(group.scratch_bytes,NULL),maps={0},did={0};
    int32_t *ids=NULL,*inverse=NULL;
    unsigned char *expected_maps=NULL;
    lie_glm53_mmq_routes routes={0};
    if(experts>1) {
        CHECK(lie_glm53_mmq_routes_make(t,experts,slots,&routes,&error)==LIE_OK);
        ids=malloc(plans[0].assignments*4u);
        inverse=malloc(plans[0].assignments*4u);CHECK(ids && inverse);
        for(unsigned i=0;i<plans[0].assignments;++i) {
            unsigned token=i/slots,slot=i%slots;
            ids[i]=(int32_t)(pattern==1?slot%2:(token*19+slot*23)%experts);
            if(pattern>=2 && i%17==0)ids[i]=INT_MIN;
            else if(pattern>=2 && i%19==0)ids[i]=(int32_t)experts+7;
            if(pattern==3)ids[i]=i%2?-1:(int32_t)experts;
        }
        did=mmq_buffer(plans[0].assignments*4u,ids);
        maps=mmq_buffer(routes.bytes,NULL);
        expected_maps=malloc(routes.bytes);CHECK(expected_maps);
        CHECK(mmq_test_routes(&routes,ids,0,expected_maps,inverse));
    }
    for(unsigned i=0;i<count;++i) {
        const lie_glm53_mmq_plan *p=&plans[i];
        host_w[i]=mmq_weights(p->type,k,p->rows,experts);
        weights[i]=mmq_buffer(p->weight_bytes,host_w[i]);
        out[i]=mmq_buffer(p->output_bytes,NULL);control[i]=mmq_buffer(p->output_bytes,NULL);
        separate[i]=mmq_buffer(p->scratch_bytes,NULL);
        projection[i]=(lie_glm53_mmq_projection){*p,out[i].body,weights[i].body};
        /* Separate original MMQ builds its own source/destination maps. */
        CHECK(lie_glm53_gpu_qwen_mmq(gpu,p,control[i].body,separate[i].body,
            weights[i].body,dx.body,experts>1?did.body:NULL,&error)==LIE_OK);
        host_control[i]=mmq_read(control[i]);
        unsigned char *packed=mmq_read(separate[i]);
        mmq_samples(p,host_w[i],packed,ids,inverse,(const float *)host_control[i]);
        for(size_t f=0;f<p->output_bytes/4;++f)
            CHECK(isfinite(((float *)host_control[i])[f]));
        if(experts>1) {
            unsigned char *expected=malloc(routes.bytes);CHECK(expected);
            CHECK(mmq_test_routes(&routes,ids,(int)unique,expected,NULL));
            CHECK(!memcmp(packed+p->ids_src_offset,expected,routes.bytes));
            free(expected);
            for(unsigned a=0;a<p->assignments;++a)if(inverse[a]<0)
                for(unsigned r=0;r<p->rows;++r)
                    CHECK(((float *)host_control[i])[(size_t)a*p->rows+r]==0);
        }
        free(packed);
    }
    /* Actual gate/up→down map reuse crosses K4096→K2048 and shared→unique.
     * Distinct synthetic down rows are not gate/up outputs: this is operator
     * mapping qualification, not a fused MoE/model forward. */
    int chain=experts==288 && !unique && k==4096 && m==2048;
    lie_glm53_mmq_plan down_plan={0};
    lie_glm53_mmq_projection down_projection={0};
    mmq_guard down_w={0},down_x={0},down_out={0},down_control={0},down_scratch={0};
    unsigned char *host_down_w=NULL,*host_down_control=NULL;
    float *host_down_x=NULL;
    if(chain) {
        CHECK(lie_glm53_mmq_plan_make(10,2048,4096,t,experts,slots,1,tile,
            &down_plan,&error)==LIE_OK);
        host_down_w=mmq_weights(10,2048,4096,experts);
        host_down_x=malloc(down_plan.input_bytes);CHECK(host_down_x);
        for(unsigned a=0;a<down_plan.input_rows;++a)for(unsigned i=0;i<2048;++i)
            host_down_x[(size_t)a*2048+i]=value(i+a*29)/37;
        down_w=mmq_buffer(down_plan.weight_bytes,host_down_w);
        down_x=mmq_buffer(down_plan.input_bytes,host_down_x);
        down_out=mmq_buffer(down_plan.output_bytes,NULL);
        down_control=mmq_buffer(down_plan.output_bytes,NULL);
        down_scratch=mmq_buffer(down_plan.scratch_bytes,NULL);
        CHECK(lie_glm53_gpu_qwen_mmq(gpu,&down_plan,down_control.body,
            down_scratch.body,down_w.body,down_x.body,did.body,&error)==LIE_OK);
        host_down_control=mmq_read(down_control);
        unsigned char *packed=mmq_read(down_scratch);
        mmq_samples(&down_plan,host_down_w,packed,ids,inverse,
            (const float *)host_down_control);
        free(packed);
        down_projection=(lie_glm53_mmq_projection){down_plan,down_out.body,down_w.body};
    }
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    lie_glm53_gpu_routes_ticket ticket={0},fresh={0};
    if(experts>1)CHECK(lie_glm53_gpu_routes_begin(gpu,maps.body,did.body,t,
        experts,slots,&ticket,&error)==LIE_OK);
    const lie_glm53_gpu_routes_ticket *active=experts>1?&ticket:NULL;
    /* Every descriptor is validated before first packing or output mutation. */
    lie_glm53_mmq_projection bad[6];memcpy(bad,projection,count*sizeof(*bad));
    lie_glm53_gpu_buffer *short_weight=NULL,*unaligned_out=NULL;
    CHECK(lie_glm53_gpu_view(gpu,weights[count-1].body,0,
        plans[count-1].weight_bytes-4,&short_weight,&error)==LIE_OK);
    bad[count-1].weights=short_weight;
    CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,bad,count,
        active,&error)==LIE_INVALID);
    memcpy(bad,projection,count*sizeof(*bad));
    CHECK(lie_glm53_gpu_view(gpu,out[count-1].root,MMQ_GUARD+1,
        plans[count-1].output_bytes,&unaligned_out,&error)==LIE_OK);
    bad[count-1].out=unaligned_out;
    CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,bad,count,
        active,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_mmq(gpu,&plans[count-1],unaligned_out,
        separate[count-1].body,weights[count-1].body,dx.body,
        experts>1?did.body:NULL,&error)==LIE_INVALID);
    if(count>1 && weights[0].bytes>=plans[count-1].output_bytes) {
        memcpy(bad,projection,count*sizeof(*bad));bad[count-1].out=weights[0].body;
        CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,bad,count,
            active,&error)==LIE_INVALID); /* cross-projection alias */
    }
    lie_glm53_gpu_buffer *short_scratch=NULL;
    CHECK(lie_glm53_gpu_view(gpu,scratch.body,0,group.scratch_bytes-16,
        &short_scratch,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,short_scratch,dx.body,projection,count,
        active,&error)==LIE_INVALID);
    /* Reads complete admitted maps only; no matrix has yet been submitted. */
    mmq_sentinel(scratch);
    for(unsigned i=0;i<count;++i)mmq_sentinel(out[i]);
    if(experts>1)mmq_unchanged(maps,expected_maps);
    CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,projection,
        count,active,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,projection,
        count,active,&error)==LIE_OK); /* immutable maps reused */
    if(chain)CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,down_x.body,
        &down_projection,1,active,&error)==LIE_OK);
    if(experts>1) {
        CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,projection,
            count,&ticket,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_routes_begin(gpu,maps.body,did.body,t,
            experts,slots,&fresh,&error)==LIE_OK);
        CHECK(fresh.owner==ticket.owner && fresh.epoch>ticket.epoch);
        CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,projection,
            count,&ticket,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,projection,
            count,&fresh,&error)==LIE_OK);
        if(chain)CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,down_x.body,
            &down_projection,1,&fresh,&error)==LIE_OK);
        /* Active fresh ticket is retired by completed scope end. */
    }
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    if(experts>1)CHECK(lie_glm53_gpu_qwen_mmq_group(gpu,scratch.body,dx.body,
        projection,count,&fresh,&error)==LIE_INVALID);
    for(unsigned i=0;i<count;++i) {
        unsigned char *actual=mmq_read(out[i]);
        CHECK(!memcmp(actual,host_control[i],plans[i].output_bytes));
        mmq_unchanged(weights[i],host_w[i]);free(actual);
        free(host_w[i]);free(host_control[i]);
    }
    if(chain) {
        unsigned char *actual=mmq_read(down_out);
        CHECK(!memcmp(actual,host_down_control,down_plan.output_bytes));
        mmq_unchanged(down_w,host_down_w);mmq_unchanged(down_x,host_down_x);
        free(actual);free(host_down_w);free(host_down_control);free(host_down_x);
    }
    mmq_unchanged(dx,input);mmq_guards(scratch);
    if(experts>1){mmq_unchanged(maps,expected_maps);mmq_unchanged(did,ids);}
    free(input);free(ids);free(inverse);free(expected_maps);
}
/* New cap4 candidate only. Standalone controls still launch the complete
 * assignment grid; prepared groups use the C17 capped grid. Exercise repeated
 * tiles, partial rows/columns, invalid IDs and the actual IQ2->Q2 shapes. */
static void mmq_routed_grid_comparisons(void) {
    const unsigned mixed[]={8,10,12,16},iq2_pair[]={16,16};
    const unsigned tokens[]={65,257,257,2048},tiles[]={16,32,64,80},patterns[]={1,2,3,1};
    for(unsigned i=0;i<4;++i) {
        mmq_group_case(256,37,tokens[i],288,8,i&1,mixed,4,tiles[i],patterns[i]);
        printf("{\"event\":\"routed_grid_case\",\"case\":%u,\"tokens\":%u,"
            "\"tile_columns\":%u,\"pattern\":%u,\"full_output_equal\":true}\n",
            i,tokens[i],tiles[i],patterns[i]);
    }
    mmq_group_case(4096,2048,257,288,8,0,iq2_pair,2,64,1);
    printf("{\"event\":\"routed_grid_case\",\"case\":4,\"tokens\":257,"
        "\"actual_IQ2_gate_up_Q2_down_geometry\":true,\"skewed_repeated_IDs\":true,"
        "\"full_output_equal\":true}\n");
    mmq_group_case(4096,2048,2048,288,8,0,iq2_pair,2,64,0);
    printf("{\"event\":\"routed_grid_case\",\"case\":5,\"tokens\":2048,"
        "\"actual_IQ2_gate_up_Q2_down_geometry\":true,\"full_output_equal\":true}\n");
}
static void mmq_heads_case(unsigned k,unsigned m,unsigned t,unsigned tile) {
    enum { H=64 };
    mmq_new_context();
    fprintf(stderr,"MMQ heads: K%u M%u T%u H64 tile%u\n",k,m,t,tile);
    lie_glm53_mmq_heads_plan p;
    CHECK(lie_glm53_mmq_heads_make(8,k,m,H,t,tile,&p,&error)==LIE_OK);
    unsigned char *weights=mmq_weights(8,k,m,H);
    float *input=malloc(p.input_bytes),*gathered=malloc((size_t)t*k*4);
    float *actual=malloc(p.output_bytes),*control=malloc((size_t)t*m*4);
    CHECK(input && gathered && actual && control);
    for(unsigned token=0;token<t;++token)for(unsigned h=0;h<H;++h)
        for(unsigned i=0;i<k;++i)
            input[((size_t)token*H+h)*k+i]=value(i+h*13+token*17)/31;
    mmq_guard dw=mmq_buffer(p.weight_bytes,weights),dx=mmq_buffer(p.input_bytes,input);
    mmq_guard out=mmq_buffer(p.output_bytes,NULL),scratch=mmq_buffer(p.scratch_bytes,NULL);
    lie_glm53_gpu_buffer *unaligned_out=NULL;
    CHECK(lie_glm53_gpu_view(gpu,out.root,MMQ_GUARD+1,p.output_bytes,
        &unaligned_out,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_heads(gpu,&p,unaligned_out,scratch.body,dw.body,
        dx.body,&error)==LIE_INVALID);
    lie_glm53_gpu_buffer *short_input=NULL,*short_scratch=NULL;
    CHECK(lie_glm53_gpu_view(gpu,dx.body,0,p.input_bytes-4,&short_input,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_heads(gpu,&p,out.body,scratch.body,dw.body,
        short_input,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_view(gpu,scratch.body,0,p.scratch_bytes-16,
        &short_scratch,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_heads(gpu,&p,out.body,short_scratch,dw.body,
        dx.body,&error)==LIE_INVALID);
    lie_glm53_mmq_heads_plan invalid=p;invalid.heads=65;
    CHECK(lie_glm53_gpu_qwen_heads(gpu,&invalid,out.body,scratch.body,dw.body,
        dx.body,&error)==LIE_INVALID);
    mmq_sentinel(out);mmq_sentinel(scratch);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_heads(gpu,&p,out.body,scratch.body,dw.body,
        dx.body,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,out.body,actual,p.output_bytes,&error)==LIE_OK);
    unsigned char *head_packed=mmq_read(scratch);
    lie_glm53_mmq_plan dense;
    CHECK(lie_glm53_mmq_plan_make(8,k,m,t,1,1,0,p.tile_columns,&dense,&error)==LIE_OK);
    mmq_guard dense_scratch=mmq_buffer(dense.scratch_bytes,NULL);
    mmq_guard dense_out=mmq_buffer(dense.output_bytes,NULL);
    mmq_guard dense_input=mmq_buffer(dense.input_bytes,NULL);
    size_t row=stride(8,k);
    for(unsigned h=0;h<H;++h) {
        /* Host gather is a byte-copy control, never a production transpose. */
        for(unsigned token=0;token<t;++token)
            memcpy(gathered+(size_t)token*k,input+((size_t)token*H+h)*k,k*4u);
        CHECK(lie_glm53_gpu_write(gpu,dense_input.body,gathered,dense.input_bytes,
            &error)==LIE_OK);
        lie_glm53_gpu_buffer *head_weight=NULL;
        CHECK(lie_glm53_gpu_view(gpu,dw.body,(size_t)h*m*row,
            (size_t)m*row,&head_weight,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_qwen_mmq(gpu,&dense,dense_out.body,dense_scratch.body,
            head_weight,dense_input.body,NULL,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,dense_out.body,control,dense.output_bytes,
            &error)==LIE_OK);
        for(unsigned token=0;token<t;++token) {
            CHECK(!memcmp(actual+((size_t)token*H+h)*m,control+(size_t)token*m,m*4u));
            for(unsigned r=0;r<m;++r)
                CHECK(isfinite(actual[((size_t)token*H+h)*m+r]));
        }
        unsigned char *packed=mmq_read(dense_scratch);
        const unsigned char *channel=head_packed+(size_t)h*p.packed_head_words*4;
        /* Logical blocks must have identical original quantizer bytes.
         * Padded zero-input blocks are scale0; their NaN-to-int8 conversion
         * bytes are not assumed to have a portable value. */
        CHECK(!memcmp(channel,packed,(size_t)(k/128)*t*144));
        for(unsigned block=k/128;block<p.padded_columns/128;++block)
            for(unsigned token=0;token<t;++token)for(unsigned g=0;g<4;++g) {
                float scale;memcpy(&scale,channel+((size_t)block*t+token)*144+g*4,4);
                CHECK(scale==0);
            }
        mmq_samples(&dense,weights+(size_t)h*m*row,packed,NULL,NULL,control);
        free(packed);
    }
    mmq_guards(out);mmq_guards(dense_input);mmq_guards(dense_out);
    mmq_unchanged(dw,weights);mmq_unchanged(dx,input);
    free(head_packed);free(weights);free(input);free(gathered);free(actual);free(control);
}
static void mmq_vector_map_refusals(void) {
    mmq_new_context();
    const unsigned k=128,m=8192;
    unsigned char *weights=mmq_weights(8,k,m,1);
    float x[128];for(unsigned i=0;i<k;++i)x[i]=value(i)/64;
    mmq_guard out=mmq_buffer(m*4,NULL),other=mmq_buffer(m*4,NULL);
    mmq_guard scratch=mmq_buffer(k/32*36+4,NULL),input=mmq_buffer(sizeof(x),x);
    mmq_guard weight=mmq_buffer(1114112,weights),maps=mmq_buffer(1114112,NULL);
    const int32_t ids[]={0,1,2,3,4,5,6,287};
    mmq_guard did=mmq_buffer(sizeof(ids),ids);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    lie_glm53_gpu_routes_ticket ticket;
    CHECK(lie_glm53_gpu_routes_begin(gpu,maps.body,did.body,1,288,8,&ticket,&error)==LIE_OK);
    unsigned char *before=mmq_read(maps);
    const size_t extents[]={scratch.bytes,input.bytes,out.bytes,weight.bytes};
    for(unsigned field=0;field<4;++field) {
        lie_glm53_gpu_buffer *alias=NULL;
        CHECK(lie_glm53_gpu_view(gpu,maps.body,0,extents[field],&alias,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_qwen_matvec(gpu,field==2?alias:out.body,
            field==0?alias:scratch.body,field==3?alias:weight.body,8,k,m,1,0,
            field==1?alias:input.body,1,&error)==LIE_INVALID);
        mmq_sentinel(out);mmq_sentinel(other);mmq_sentinel(scratch);mmq_unchanged(maps,before);
    }
    for(unsigned field=2;field<4;++field) {
        lie_glm53_gpu_buffer *alias=NULL;
        CHECK(lie_glm53_gpu_view(gpu,maps.body,0,extents[field],&alias,&error)==LIE_OK);
        const lie_glm53_qwen_projection d[]={
            {out.body,weight.body,8,m,1,0,1},
            {field==2?alias:other.body,field==3?alias:weight.body,8,m,1,0,1}};
        CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch.body,input.body,k,d,2,&error)==LIE_INVALID);
        mmq_sentinel(out);mmq_sentinel(other);mmq_sentinel(scratch);mmq_unchanged(maps,before);
    }
    /* Disjoint vector work is allowed inside the same FIFO scope and must
     * leave the prepared map bytes valid for their original ticket. */
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,out.body,scratch.body,weight.body,
        8,k,m,1,0,input.body,1,&error)==LIE_OK);
    mmq_unchanged(maps,before);
    CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    mmq_unchanged(weight,weights);mmq_unchanged(input,x);mmq_unchanged(did,ids);
    mmq_guards(out);mmq_guards(scratch);free(before);free(weights);
}
static void mmq_comparisons(void) {
    mmq_vector_map_refusals();
    const unsigned mixed[]={8,12,10,16,8,12};
    const unsigned routed[]={16,8,12,10},down[]={10,8};
    const unsigned iq2_pair[]={16,16},q8_pair[]={8,8},q4[]={12},q2[]={10};
    const unsigned tokens[]={1,3,7,17,33,257,2048},tiles[]={16,32,64,80};
    for(unsigned i=0;i<7;++i)
        mmq_group_case(256,37,tokens[i],1,1,0,mixed,6,tiles[i%4],0);
    mmq_group_case(256,37,3,288,8,0,routed,4,16,0);
    mmq_group_case(256,37,33,288,8,0,routed,4,32,1);
    mmq_group_case(256,37,257,288,8,0,routed,4,64,2);
    mmq_group_case(256,37,2048,288,8,0,iq2_pair,2,80,2);
    mmq_group_case(256,37,7,288,8,0,routed,4,16,3);
    mmq_group_case(256,37,33,288,8,1,down,2,32,2);
    /* Actual Flash matrix geometry; synthetic original-format weight banks. */
    mmq_group_case(4096,2048,3,1,1,0,q8_pair,2,16,0);
    mmq_group_case(4096,8192,3,1,1,0,q4,1,16,0);
    mmq_group_case(4096,2048,3,288,8,0,iq2_pair,2,16,0);
    mmq_group_case(2048,4096,3,288,8,1,q2,1,16,0);
    const unsigned head_tokens[]={1,3,7,17,33,2048};
    for(unsigned i=0;i<6;++i) {
        mmq_heads_case(256,512,head_tokens[i],tiles[i%4]);
        mmq_heads_case(512,256,head_tokens[i],tiles[i%4]);
    }
    /* Actual heads with a ragged row tail exercise checked MMQ loads. */
    mmq_heads_case(256,37,7,16);
}
/* Full-size new-only cases. Existing --mmq-only comparisons are unchanged.
 * One selected shape per child permits its own lease, bound and closure.
 * The routed pair also compares the existing distinct-input Q2 down chain. */
static void mmq_full_shape_case(unsigned index) {
    CHECK(index<lie_test_glm53_full_shape_count());
    const lie_test_glm53_full_shape *s=&lie_test_glm53_full_shapes[index];
    const unsigned types[]={s->type,s->type};
    mmq_group_case(s->columns,s->rows,2048,s->banks,s->banks==1?1:8,0,
        types,s->paired?2:1,0,0);
}
