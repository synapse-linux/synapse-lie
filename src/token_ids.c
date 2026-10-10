/* SPDX-License-Identifier: MIT */
#include "lie/token_ids.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int span(const void *p,size_t n,size_t align) {
    uintptr_t a=(uintptr_t)p;return p && a%align==0 && n<=UINTPTR_MAX-a;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);
}
static lie_status table(const char *text,size_t n,int64_t *out,size_t *count,lie_error *e) {
    size_t at=0,total=0,width=0,line=0;
    while(at<n) {
        unsigned char c=(unsigned char)text[at];
        if(c>=128)return fail(e,LIE_UNSUPPORTED,"Token ID tables require the admitted ASCII integer format");
        if(c=='#') {
            while(at<n && text[at]!='\r' && text[at]!='\n') {
                if((unsigned char)text[at]>=128)return fail(e,LIE_UNSUPPORTED,"Token ID tables require ASCII comments");
                ++at;
            }
            continue;
        }
        if(c=='\n' || c=='\r') {
            if(line) {
                if(width && width!=line)return fail(e,LIE_INVALID,"Token ID table has inconsistent column counts");
                width=line;line=0;
            }
            ++at;continue;
        }
        if(c==' ' || c=='\t' || c=='\v' || c=='\f'){++at;continue;}
        int negative=0;
        if(c=='-' || c=='+'){negative=c=='-';++at;}
        size_t begin=at;uint64_t value=0,maximum=negative?(UINT64_C(1)<<63):INT64_MAX;
        while(at<n && text[at]>='0' && text[at]<='9') {
            unsigned digit=(unsigned)(text[at++]-'0');
            if(value>maximum/10 || (value==maximum/10 && digit>maximum%10))return fail(e,LIE_INVALID,"Token ID table integer overflows int64");
            value=value*10+digit;
        }
        if(at==begin)return fail(e,LIE_INVALID,"Token ID table requires integer literals");
        if(at<n) {
            c=(unsigned char)text[at];
            if(c!=' ' && c!='\t' && c!='\v' && c!='\f' && c!='\r' && c!='\n' && c!='#')
                return fail(e,LIE_UNSUPPORTED,"Token ID table token is outside the admitted integer-literal format");
        }
        if(total==SIZE_MAX || line==SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Token ID table count overflows");
        if(out)out[total]=negative?(value==(UINT64_C(1)<<63)?INT64_MIN:-(int64_t)value):(int64_t)value;
        ++total;++line;
    }
    if(line && width && width!=line)return fail(e,LIE_INVALID,"Token ID table has inconsistent column counts");
    *count=total;return LIE_OK;
}
lie_status lie_token_ids_text(const char *text,size_t n,int64_t *out,size_t capacity,size_t *required,lie_error *e) {
    if(!span(text,n,1) || !span(required,sizeof(*required),_Alignof(size_t)) ||
       overlap(text,n,required,sizeof(*required)) || capacity>SIZE_MAX/sizeof(*out) ||
       (out && (!span(out,capacity*sizeof(*out),_Alignof(int64_t)) || overlap(text,n,out,capacity*sizeof(*out)) ||
                overlap(required,sizeof(*required),out,capacity*sizeof(*out)))))
        return fail(e,LIE_INVALID,"Invalid counted token ID table loans");
    size_t count=0;lie_status r=table(text,n,NULL,&count,e);if(r!=LIE_OK)return r;
    *required=count;
    if(count && (!out || capacity<count))return LIE_BUFFER_SMALL;
    return out?table(text,n,out,&count,e):LIE_OK;
}
static void sift(uint32_t *values,size_t root,size_t n) {
    while(root<n/2) {
        size_t child=root*2+1;
        if(child+1<n && values[child]<values[child+1])++child;
        if(values[root]>=values[child])break;
        uint32_t temporary=values[root];values[root]=values[child];values[child]=temporary;root=child;
    }
}
static void ordered(uint32_t *values,size_t n) {
    for(size_t root=n/2;root;)sift(values,--root,n);
    for(size_t end=n;end>1;) {
        --end;uint32_t temporary=values[0];values[0]=values[end];values[end]=temporary;sift(values,0,end);
    }
}
lie_status lie_token_ids_unique(const int64_t *input,size_t n,uint32_t vocabulary,uint32_t *out,size_t capacity,size_t *count,lie_error *e) {
    if(!vocabulary || vocabulary>INT32_MAX || n>SIZE_MAX/sizeof(*input) || capacity>SIZE_MAX/sizeof(*out) ||
       !span(count,sizeof(*count),_Alignof(size_t)) || (n && !span(input,n*sizeof(*input),_Alignof(int64_t))) ||
       (capacity && !span(out,capacity*sizeof(*out),_Alignof(uint32_t))) ||
       overlap(input,n*sizeof(*input),out,capacity*sizeof(*out)) || overlap(input,n*sizeof(*input),count,sizeof(*count)) ||
       overlap(out,capacity*sizeof(*out),count,sizeof(*count)))return fail(e,LIE_INVALID,"Invalid token ID normalization loans");
    for(size_t i=0;i<n;++i)if(input[i]<0)return fail(e,LIE_UNSUPPORTED,"Negative draft IDs are unsupported at the physical-token ABI");
    if(capacity<n)return fail(e,LIE_BUFFER_SMALL,"Token ID normalization capacity is too small");
    size_t used=0;
    for(size_t i=0;i<n;++i)if((uint64_t)input[i]<vocabulary)out[used++]=(uint32_t)input[i];
    if(used)ordered(out,used);
    size_t unique=0;
    for(size_t i=0;i<used;++i)if(!unique || out[i]!=out[unique-1])out[unique++]=out[i];
    *count=unique;return LIE_OK;
}
