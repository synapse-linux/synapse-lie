/* SPDX-License-Identifier: MIT */
#include "lie/cuda_window_shift.h"
#include <limits.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int loan(lie_cuda_span p,uint64_t n,size_t align) {
    uintptr_t at=(uintptr_t)p.data;return at && !(at%align) && p.bytes>=n && n<=SIZE_MAX && n<=UINTPTR_MAX-at;
}
static lie_cuda_span host(const void *p,size_t n) {return (lie_cuda_span){(void *)p,n};}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return n && m && x<y+m && y<x+n;
}
static int output(const lie_cuda_window_shift_args *a,lie_cuda_window_shift_sizes *out) {
    return loan(host(out,sizeof(*out)),sizeof(*out),_Alignof(lie_cuda_window_shift_sizes)) &&
           !overlap(host(a,sizeof(*a)),sizeof(*a),host(out,sizeof(*out)),sizeof(*out));
}
lie_status lie_cuda_window_shift_layout(const lie_cuda_window_shift_args *a,lie_cuda_window_shift_sizes *out,lie_error *e) {
    if(!loan(host(a,sizeof(*a)),sizeof(*a),_Alignof(lie_cuda_window_shift_args)) || !output(a,out) ||
       a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->layers || a->layers>65535u ||
       !a->streams || a->streams>65535u || !a->rows || !a->taps || a->taps>32u ||
       a->rows>(uint32_t)INT32_MAX-a->taps || a->max_rows<a->rows || a->max_rows>INT32_MAX ||
       !a->channels || a->channels>INT32_MAX || a->channels%256u || a->row_stride<a->channels ||
       a->row_stride>INT32_MAX || a->layer_stride<(uint64_t)a->max_rows*a->row_stride)
        return bad(e,"Invalid original window-shift geometry or ABI");
    uint64_t tail=((uint64_t)a->rows-1u)*a->row_stride+a->channels;
    if(tail>UINT64_MAX/2u || (a->layers>1u && a->layer_stride>(UINT64_MAX/2u-tail)/(a->layers-1u)))
        return bad(e,"Window-shift projection pitch exceeds address space");
    lie_cuda_window_shift_sizes s={.threads=128,.grid_x=a->layers,.grid_y=a->channels/256u,
                                   .grid_z=a->streams,.padded_taps=1};
    while(s.padded_taps<a->taps)s.padded_taps*=2u;
    s.window_bytes=(uint64_t)a->taps*a->channels*2u;
    s.bytes[LIE_WINDOW_SHIFT_NEW]=((a->layers-1u)*a->layer_stride+tail)*2u;
    s.bytes[LIE_WINDOW_SHIFT_TABLE]=(uint64_t)a->layers*a->streams*8u;
    s.bytes[LIE_WINDOW_SHIFT_COUNTS]=(uint64_t)a->streams*4u;
    s.bytes[LIE_WINDOW_SHIFT_STARTS]=((uint64_t)a->streams+1u)*4u;
    for(unsigned i=0;i<LIE_WINDOW_SHIFT_BUFFER_COUNT;++i)
        if(s.bytes[i]>SIZE_MAX)return bad(e,"Window-shift operand exceeds address space");
    *out=s;return LIE_OK;
}
static lie_status validate(const lie_cuda_window_shift_args *a,lie_cuda_window_shift_sizes *out,
    unsigned factory,lie_cuda_span destination_table,lie_cuda_span destination_loans,lie_error *e) {
    lie_cuda_window_shift_sizes s;lie_status r=lie_cuda_window_shift_layout(a,&s,e);if(r!=LIE_OK)return r;
    if(!output(a,out) || !a->stream || (uintptr_t)a->stream<=2u || a->launch.abi_version!=1 ||
       a->launch.struct_bytes!=sizeof(a->launch) || a->launch.device<0 || a->launch.threads<s.threads ||
       a->launch.grid_x<s.grid_x || a->launch.grid_y<s.grid_y || a->launch.grid_z<s.grid_z)
        return bad(e,"Invalid prepared explicit window-shift launch");
    uint64_t n=(uint64_t)a->layers*a->streams,metadata=n*sizeof(lie_cuda_span);
    if(!loan(a->window_loans,metadata,_Alignof(lie_cuda_span)) || !loan(a->kept,(uint64_t)a->streams*4u,4u) ||
       !loan(a->starts,((uint64_t)a->streams+1u)*4u,4u))
        return bad(e,"Invalid window-shift immutable HOST metadata");
    const unsigned paired=destination_table.data!=NULL;
    if(paired && (!loan(destination_table,s.bytes[LIE_WINDOW_SHIFT_TABLE],8u) ||
       !loan(destination_loans,metadata,_Alignof(lie_cuda_span))))
        return bad(e,"Invalid paired window-shift destination table or metadata");
    lie_cuda_span inputs[]={host(a,sizeof(*a)),a->window_loans,a->kept,a->starts,destination_loans};
    uint64_t used[]={sizeof(*a),metadata,(uint64_t)a->streams*4u,((uint64_t)a->streams+1u)*4u,metadata};
    lie_cuda_span device[LIE_WINDOW_SHIFT_BUFFER_COUNT+1];
    uint64_t device_bytes[LIE_WINDOW_SHIFT_BUFFER_COUNT+1];
    for(unsigned i=0;i<LIE_WINDOW_SHIFT_BUFFER_COUNT;++i) {
        device[i]=a->buffers[i];
        device_bytes[i]=s.bytes[i];
        if(factory && i==LIE_WINDOW_SHIFT_COUNTS) {
            if(a->buffers[i].data || a->buffers[i].bytes)return bad(e,"Original count factory requires absent DEVICE counts");
            device_bytes[i]=0;continue;
        }
        if(!loan(a->buffers[i],s.bytes[i],i==LIE_WINDOW_SHIFT_NEW?2u:i==LIE_WINDOW_SHIFT_TABLE?8u:4u))
            return bad(e,"Invalid sealed window-shift DEVICE operand");
    }
    device[LIE_WINDOW_SHIFT_BUFFER_COUNT]=destination_table;
    device_bytes[LIE_WINDOW_SHIFT_BUFFER_COUNT]=s.bytes[LIE_WINDOW_SHIFT_TABLE];
    const unsigned device_count=LIE_WINDOW_SHIFT_BUFFER_COUNT+paired;
    if(paired)for(unsigned i=0;i<LIE_WINDOW_SHIFT_BUFFER_COUNT;++i)
        if(overlap(destination_table,s.bytes[LIE_WINDOW_SHIFT_TABLE],device[i],device_bytes[i]))
            return bad(e,"Window-shift destination table overlaps DEVICE input");
    for(unsigned i=0;i<4+paired;++i) {
        if(overlap(inputs[i],used[i],host(out,sizeof(*out)),sizeof(*out)))
            return bad(e,"Window-shift size output overlaps HOST inputs");
        for(unsigned j=0;j<device_count;++j)
            if(overlap(inputs[i],used[i],device[j],device_bytes[j]) ||
               overlap(host(out,sizeof(*out)),sizeof(*out),device[j],device_bytes[j]))
                return bad(e,"Window-shift HOST metadata/output overlaps DEVICE operands");
    }
    const int32_t *kept=a->kept.data,*starts=a->starts.data;
    if(starts[0] || starts[a->streams]!=(int32_t)a->rows)
        return bad(e,"Window-shift sealed cohort does not span its projection rows");
    for(uint32_t i=0;i<a->streams;++i)
        if(starts[i]<0 || starts[i+1]<=starts[i] || starts[i+1]>(int32_t)a->rows ||
           kept[i]<0 || kept[i]>starts[i+1]-starts[i])
            return bad(e,"Window-shift accepted prefix exceeds its original segment");
    const lie_cuda_span *banks[]={a->window_loans.data,destination_loans.data};
    for(unsigned bank=0;bank<1+paired;++bank) {
        const lie_cuda_span *windows=banks[bank];
        for(uint64_t i=0;i<n;++i) {
            if(!loan(windows[i],s.window_bytes,2u))return bad(e,"Invalid window-shift state prefix");
            if(overlap(windows[i],s.window_bytes,host(out,sizeof(*out)),sizeof(*out)))
                return bad(e,"Window-shift size output overlaps state");
            for(unsigned j=0;j<4+paired;++j)
                if(overlap(windows[i],s.window_bytes,inputs[j],used[j]))
                    return bad(e,"Window-shift state overlaps immutable HOST metadata");
            for(unsigned j=0;j<device_count;++j)
                if(overlap(windows[i],s.window_bytes,device[j],device_bytes[j]))
                    return bad(e,"Window-shift state overlaps sealed source/table");
            for(uint64_t j=0;j<i;++j)
                if(overlap(windows[i],s.window_bytes,windows[j],s.window_bytes))
                    return bad(e,"Window-shift contexts/layers share state");
            if(bank)for(uint64_t j=0;j<n;++j)
                if(overlap(windows[i],s.window_bytes,banks[0][j],s.window_bytes))
                    return bad(e,"Window-shift destination aliases an input window");
        }
    }
    *out=s;return LIE_OK;
}
lie_status lie_cuda_window_shift_validate(const lie_cuda_window_shift_args *a,lie_cuda_window_shift_sizes *out,lie_error *e) {
    return validate(a,out,0,(lie_cuda_span){0},(lie_cuda_span){0},e);
}
lie_status lie_cuda_window_shift_factory_validate(const lie_cuda_window_shift_args *a,lie_cuda_window_shift_sizes *out,lie_error *e) {
    return validate(a,out,1,(lie_cuda_span){0},(lie_cuda_span){0},e);
}
lie_status lie_cuda_window_shift_paired_validate(const lie_cuda_window_shift_args *a,
    lie_cuda_span destination_table,lie_cuda_span destination_loans,lie_cuda_window_shift_sizes *out,lie_error *e) {
    if(!destination_table.data)return bad(e,"Missing paired window-shift destination");
    return validate(a,out,0,destination_table,destination_loans,e);
}
lie_status lie_cuda_window_shift_guard_validate(const lie_cuda_window_shift_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_window_shift_sizes s;lie_status r=lie_cuda_window_shift_validate(a,&s,e);if(r!=LIE_OK)return r;
    if(guard.bytes!=4 || !loan(guard,4,4))return bad(e,"Invalid immutable window-shift guard");
    lie_cuda_span inputs[]={host(a,sizeof(*a)),a->window_loans,a->kept,a->starts};
    uint64_t used[]={sizeof(*a),(uint64_t)a->layers*a->streams*sizeof(lie_cuda_span),
        (uint64_t)a->streams*4u,((uint64_t)a->streams+1u)*4u};
    for(unsigned i=0;i<4;++i)
        if(overlap(guard,4,inputs[i],used[i]))return bad(e,"Window-shift guard overlaps HOST metadata");
    for(unsigned i=0;i<LIE_WINDOW_SHIFT_BUFFER_COUNT;++i)
        if(overlap(guard,4,a->buffers[i],s.bytes[i]))return bad(e,"Window-shift guard overlaps sealed source/table");
    const lie_cuda_span *windows=a->window_loans.data;
    for(uint64_t i=0;i<(uint64_t)a->layers*a->streams;++i)
        if(overlap(guard,4,windows[i],s.window_bytes))return bad(e,"Window-shift guard overlaps mutable state");
    return LIE_OK;
}

static int serial_output(const lie_cuda_window_shift_serial_args *a,lie_cuda_window_shift_sizes *out) {
    return loan(host(out,sizeof(*out)),sizeof(*out),_Alignof(lie_cuda_window_shift_sizes)) &&
        !overlap(host(a,sizeof(*a)),sizeof(*a),host(out,sizeof(*out)),sizeof(*out));
}
lie_status lie_cuda_window_shift_serial_layout(const lie_cuda_window_shift_serial_args *a,lie_cuda_window_shift_sizes *out,lie_error *e) {
    if(!loan(host(a,sizeof(*a)),sizeof(*a),_Alignof(lie_cuda_window_shift_serial_args)) || !serial_output(a,out) ||
       a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->keep>a->rows)
        return bad(e,"Invalid original serial window-shift geometry or destination");
    lie_cuda_window_shift_args shape={.abi_version=1,.struct_bytes=sizeof(shape),.layers=a->layers,.streams=1,
        .rows=a->rows,.max_rows=a->max_rows,.channels=a->channels,.taps=a->taps,.row_stride=a->row_stride,.layer_stride=a->layer_stride};
    lie_cuda_window_shift_sizes s;lie_status r=lie_cuda_window_shift_layout(&shape,&s,e);if(r!=LIE_OK)return r;
    if(s.window_bytes>SIZE_MAX/a->layers)return bad(e,"Serial window-shift State exceeds address space");
    /* TABLE/COUNTS/STARTS genuinely do not exist on the serial route. */
    s.bytes[LIE_WINDOW_SHIFT_TABLE]=s.bytes[LIE_WINDOW_SHIFT_COUNTS]=s.bytes[LIE_WINDOW_SHIFT_STARTS]=0;
    *out=s;return LIE_OK;
}
lie_status lie_cuda_window_shift_serial_validate(const lie_cuda_window_shift_serial_args *a,lie_cuda_window_shift_sizes *out,lie_error *e) {
    lie_cuda_window_shift_sizes s;lie_status r=lie_cuda_window_shift_serial_layout(a,&s,e);if(r!=LIE_OK)return r;
    uint64_t old_bytes=s.window_bytes*a->layers,new_bytes=s.bytes[LIE_WINDOW_SHIFT_NEW];
    if(!serial_output(a,out) || !a->stream || (uintptr_t)a->stream<=2u || a->launch.abi_version!=1 ||
       a->launch.struct_bytes!=sizeof(a->launch) || a->launch.device<0 || a->launch.threads<s.threads ||
       a->launch.grid_x<s.grid_x || a->launch.grid_y<s.grid_y || a->launch.grid_z<s.grid_z ||
       !loan(a->old,old_bytes,2u) || !loan(a->new_rows,new_bytes,2u))
        return bad(e,"Invalid explicit original serial window-shift launch or DEVICE loans");
    if(overlap(a->old,old_bytes,a->new_rows,new_bytes) ||
       overlap(a->old,old_bytes,host(a,sizeof(*a)),sizeof(*a)) ||
       overlap(a->new_rows,new_bytes,host(a,sizeof(*a)),sizeof(*a)) ||
       overlap(a->old,old_bytes,host(out,sizeof(*out)),sizeof(*out)) ||
       overlap(a->new_rows,new_bytes,host(out,sizeof(*out)),sizeof(*out)))
        return bad(e,"Serial window-shift State/source/output loans overlap");
    *out=s;return LIE_OK;
}
lie_status lie_cuda_window_shift_serial_guard_validate(const lie_cuda_window_shift_serial_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_window_shift_sizes s;lie_status r=lie_cuda_window_shift_serial_validate(a,&s,e);if(r!=LIE_OK)return r;
    if(guard.bytes!=4 || !loan(guard,4,4) || overlap(guard,4,host(a,sizeof(*a)),sizeof(*a)) ||
       overlap(guard,4,a->old,s.window_bytes*a->layers) || overlap(guard,4,a->new_rows,s.bytes[LIE_WINDOW_SHIFT_NEW]))
        return bad(e,"Invalid or overlapping original serial window-shift guard");
    return LIE_OK;
}
