/* SPDX-License-Identifier: MIT */
/* Narrow Safetensors JSON grammar; no model or HTTP dependencies. */
#include "lie/weights.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { lie_weight_info info; uint64_t offset; } tensor;
struct lie_weight_file {
    int fd;
    struct stat identity;
    uint64_t data_offset;
    size_t count, capacity;
    tensor *tensors;
};
typedef struct { const unsigned char *p, *end; } json;

static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}
static void space(json *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\n' || *j->p == '\r' || *j->p == '\t')) ++j->p;
}
static bool take(json *j, unsigned char c) {
    space(j);
    if (j->p == j->end || *j->p != c) return false;
    ++j->p;
    return true;
}
static bool hex4(json *j, uint32_t *out) {
    uint32_t n=0;
    for (unsigned i=0; i<4; ++i) {
        if (j->p == j->end) return false;
        unsigned char c=*j->p++;
        unsigned v=c>='0'&&c<='9' ? c-'0' : c>='a'&&c<='f' ? c-'a'+10 : c>='A'&&c<='F' ? c-'A'+10 : 16;
        if (v==16) return false;
        n=(n<<4)|v;
    }
    *out=n;
    return true;
}
/* Decode strings before duplicate-key comparison; reject embedded NUL, invalid
 * UTF-8, lone surrogates and oversized decoded names. Metadata values may use
 * the whole bounded header and are validated without retaining their bytes. */
static bool string(json *j, char *out, size_t cap) {
    if (!take(j, '"')) return false;
    size_t used=0;
    while (j->p<j->end) {
        uint32_t c=*j->p++;
        if (c=='"') { if (out) out[used]=0; return true; }
        if (c<32) return false;
        if (c=='\\') {
            if (j->p==j->end) return false;
            c=*j->p++;
            switch (c) {
            case '"': case '\\': case '/': break;
            case 'b': c=8; break;
            case 'f': c=12; break;
            case 'n': c=10; break;
            case 'r': c=13; break;
            case 't': c=9; break;
            case 'u': {
                if (!hex4(j,&c)) return false;
                if (c>=0xd800 && c<=0xdbff) {
                    uint32_t lo;
                    if (j->end-j->p<2 || j->p[0]!='\\' || j->p[1]!='u') return false;
                    j->p+=2;
                    if (!hex4(j,&lo) || lo<0xdc00 || lo>0xdfff) return false;
                    c=0x10000+((c-0xd800)<<10)+(lo-0xdc00);
                } else if (c>=0xdc00 && c<=0xdfff) return false;
                break;
            }
            default: return false;
            }
        } else if (c>=128) {
            unsigned extra; uint32_t minimum;
            if (c>=0xc2 && c<=0xdf) { extra=1; minimum=0x80; c&=31; }
            else if (c>=0xe0 && c<=0xef) { extra=2; minimum=0x800; c&=15; }
            else if (c>=0xf0 && c<=0xf4) { extra=3; minimum=0x10000; c&=7; }
            else return false;
            for (unsigned i=0;i<extra;++i) {
                if (j->p==j->end || (*j->p&0xc0)!=0x80) return false;
                c=(c<<6)|(*j->p++&63);
            }
            if (c<minimum || c>0x10ffff || (c>=0xd800 && c<=0xdfff)) return false;
        }
        if (!c) return false;
        unsigned char bytes[4]; size_t n;
        if (c<0x80) { bytes[0]=(unsigned char)c; n=1; }
        else if (c<0x800) { bytes[0]=0xc0|(c>>6); bytes[1]=0x80|(c&63); n=2; }
        else if (c<0x10000) { bytes[0]=0xe0|(c>>12); bytes[1]=0x80|((c>>6)&63); bytes[2]=0x80|(c&63); n=3; }
        else { bytes[0]=0xf0|(c>>18); bytes[1]=0x80|((c>>12)&63); bytes[2]=0x80|((c>>6)&63); bytes[3]=0x80|(c&63); n=4; }
        if (out) {
            if (n>=cap-used) return false;
            memcpy(out+used,bytes,n); used+=n;
        }
    }
    return false;
}
static bool number(json *j, uint64_t *out) {
    space(j);
    if (j->p==j->end || *j->p<'0' || *j->p>'9') return false;
    uint64_t n=*j->p++-'0';
    if (!n && j->p<j->end && *j->p>='0' && *j->p<='9') return false;
    while (j->p<j->end && *j->p>='0' && *j->p<='9') {
        unsigned d=*j->p++-'0';
        if (n>(UINT64_MAX-d)/10) return false;
        n=n*10+d;
    }
    *out=n;
    return true;
}
static bool array(json *j, uint64_t *values, uint32_t cap, uint32_t *n) {
    if (!take(j,'[')) return false;
    *n=0;
    if (take(j,']')) return true;
    do {
        if (*n==cap || !number(j,&values[(*n)++])) return false;
        if (take(j,']')) return true;
    } while (take(j,','));
    return false;
}
static unsigned dtype(const char *s, lie_weight_dtype *out) {
    static const char *const names[]={"BOOL","U8","I8","U16","I16","F16","BF16","U32","I32","F32","U64","I64","F64"};
    static const unsigned widths[]={1,1,1,2,2,2,2,4,4,4,8,8,8};
    for (unsigned i=0;i<sizeof(widths)/sizeof(*widths);++i)
        if (!strcmp(s,names[i])) { *out=(lie_weight_dtype)(i+1); return widths[i]; }
    return 0;
}
static bool tensor_json(json *j, tensor *t, uint64_t payload_bytes) {
    unsigned fields=0, width=0; uint64_t offsets[2]={0};
    if (!take(j,'{')) return false;
    do {
        char key[32]; unsigned bit;
        if (!string(j,key,sizeof(key)) || !take(j,':')) return false;
        if (!strcmp(key,"dtype")) bit=1;
        else if (!strcmp(key,"shape")) bit=2;
        else if (!strcmp(key,"data_offsets")) bit=4;
        else return false;
        if (fields&bit) return false;
        fields|=bit;
        if (bit==1) {
            char name[8];
            if (!string(j,name,sizeof(name)) || !(width=dtype(name,&t->info.dtype))) return false;
        } else if (bit==2) {
            if (!array(j,t->info.shape,LIE_WEIGHT_RANK_LIMIT,&t->info.rank)) return false;
        } else {
            uint32_t n;
            if (!array(j,offsets,2,&n) || n!=2) return false;
        }
        if (take(j,'}')) break;
        if (!take(j,',')) return false;
    } while (true);
    if (fields!=7 || offsets[0]>offsets[1] || offsets[1]>payload_bytes) return false;
    bool empty=false;
    for (uint32_t i=0;i<t->info.rank;++i) {
        if (t->info.shape[i]>INT64_MAX) return false;
        if (!t->info.shape[i]) empty=true;
    }
    uint64_t bytes=empty?0:width;
    for (uint32_t i=0;!empty && i<t->info.rank;++i) {
        if (bytes>UINT64_MAX/t->info.shape[i]) return false;
        bytes*=t->info.shape[i];
    }
    t->info.bytes=bytes; t->offset=offsets[0];
    return bytes==offsets[1]-offsets[0];
}
static int key_compare(const void *a, const void *b) { return strcmp(*(char *const *)a,*(char *const *)b); }
static bool metadata(json *j) {
    if (!take(j,'{')) return false;
    if (take(j,'}')) return true;
    char **keys=NULL; size_t n=0, capacity=0; bool ok=false;
    do {
        char key[LIE_WEIGHT_NAME_LIMIT+1];
        if (n==LIE_WEIGHT_TENSOR_LIMIT || !string(j,key,sizeof(key)) || !take(j,':') || !string(j,NULL,0)) break;
        if (n==capacity) {
            size_t next_capacity=capacity?capacity*2:16;
            if (next_capacity>LIE_WEIGHT_TENSOR_LIMIT) next_capacity=LIE_WEIGHT_TENSOR_LIMIT;
            char **next=realloc(keys,next_capacity*sizeof(*keys));
            if (!next) break;
            keys=next; capacity=next_capacity;
        }
        keys[n]=strdup(key);
        if (!keys[n]) break;
        ++n;
        if (take(j,'}')) { ok=true; break; }
    } while (take(j,','));
    if (ok) {
        qsort(keys,n,sizeof(*keys),key_compare);
        for (size_t i=1;i<n;++i) if (!strcmp(keys[i-1],keys[i])) ok=false;
    }
    for (size_t i=0;i<n;++i) free(keys[i]);
    free(keys);
    return ok;
}
static int name_compare(const void *a, const void *b) { return strcmp(((const tensor *)a)->info.name,((const tensor *)b)->info.name); }
static int offset_compare(const void *a, const void *b) {
    const tensor *x=a,*y=b;
    if (x->offset!=y->offset) return x->offset<y->offset?-1:1;
    return x->info.bytes<y->info.bytes?-1:x->info.bytes>y->info.bytes;
}
static bool header(lie_weight_file *f, const unsigned char *raw, size_t bytes) {
    json j={raw,raw+bytes}; bool meta=false;
    if (!bytes || raw[0]!='{') return false;
    if (!take(&j,'{')) return false;
    if (!take(&j,'}')) do {
        char key[LIE_WEIGHT_NAME_LIMIT+1];
        if (!string(&j,key,sizeof(key)) || !*key || !take(&j,':')) return false;
        if (!strcmp(key,"__metadata__")) {
            if (meta || !metadata(&j)) return false;
            meta=true;
        } else {
            if (f->count==LIE_WEIGHT_TENSOR_LIMIT) return false;
            tensor t={0};
            if (!tensor_json(&j,&t,(uint64_t)f->identity.st_size-f->data_offset)) return false;
            if (f->count==f->capacity) {
                size_t capacity=f->capacity?f->capacity*2:32;
                if (capacity>LIE_WEIGHT_TENSOR_LIMIT) capacity=LIE_WEIGHT_TENSOR_LIMIT;
                tensor *next=realloc(f->tensors,capacity*sizeof(*next));
                if (!next) return false;
                f->tensors=next; f->capacity=capacity;
            }
            t.info.name=strdup(key);
            if (!t.info.name) return false;
            f->tensors[f->count++]=t;
        }
        if (take(&j,'}')) break;
        if (!take(&j,',')) return false;
    } while (true);
    space(&j);
    if (j.p!=j.end) return false;
    /* The payload must be fully indexed, with neither overlap nor holes. Empty
     * tensors at a boundary sort before nonempty tensors at that boundary. */
    if (f->count) qsort(f->tensors,f->count,sizeof(tensor),offset_compare);
    uint64_t end=0;
    for (size_t i=0;i<f->count;++i) {
        if (f->tensors[i].offset!=end) return false;
        end+=f->tensors[i].info.bytes;
    }
    if (end!=(uint64_t)f->identity.st_size-f->data_offset) return false;
    if (f->count) qsort(f->tensors,f->count,sizeof(tensor),name_compare);
    for (size_t i=1;i<f->count;++i)
        if (!strcmp(f->tensors[i-1].info.name,f->tensors[i].info.name)) return false;
    return true;
}
static bool unchanged(const lie_weight_file *f) {
    struct stat s;
    return fstat(f->fd,&s)==0 && S_ISREG(s.st_mode) &&
        s.st_dev==f->identity.st_dev && s.st_ino==f->identity.st_ino && s.st_size==f->identity.st_size &&
        s.st_mtim.tv_sec==f->identity.st_mtim.tv_sec && s.st_mtim.tv_nsec==f->identity.st_mtim.tv_nsec &&
        s.st_ctim.tv_sec==f->identity.st_ctim.tv_sec && s.st_ctim.tv_nsec==f->identity.st_ctim.tv_nsec;
}
static bool read_all(int fd, uint64_t offset, void *dst, size_t bytes) {
    unsigned char *p=dst;
    while (bytes) {
        size_t count=bytes>(size_t)SSIZE_MAX?(size_t)SSIZE_MAX:bytes;
        ssize_t n=pread(fd,p,count,(off_t)offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return false;
        p+=n; bytes-=(size_t)n; offset+=(uint64_t)n;
    }
    return true;
}
void lie_weight_close(lie_weight_file **p) {
    if (!p || !*p) return;
    lie_weight_file *f=*p; *p=NULL;
    if (f->fd>=0) close(f->fd);
    for (size_t i=0;i<f->count;++i) free((void *)f->tensors[i].info.name);
    free(f->tensors); free(f);
}
lie_status lie_weight_open(const char *path, lie_weight_file **out, lie_error *e) {
    if (!out || *out || !path || !*path) return fail(e,LIE_INVALID,"Expected an empty shard handle and a path");
    if (sizeof(off_t)<8) return fail(e,LIE_UNSUPPORTED,"Safetensors requires 64-bit file offsets");
    lie_weight_file *f=calloc(1,sizeof(*f));
    if (!f) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate shard handle");
    f->fd=open(path,O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    lie_status s=LIE_INVALID; const char *message="Invalid Safetensors header or tensor extents";
    unsigned char *raw=NULL, prefix[8];
    if (f->fd<0 || fstat(f->fd,&f->identity)) { s=LIE_BACKEND_FAILED; message="Cannot open or stat shard"; goto done; }
    if (!S_ISREG(f->identity.st_mode) || f->identity.st_size<8) goto done;
    if (!read_all(f->fd,0,prefix,sizeof(prefix))) { s=LIE_BACKEND_FAILED; message="Cannot read header length"; goto done; }
    uint64_t n=0;
    for (unsigned i=0;i<8;++i) n|=(uint64_t)prefix[i]<<(8*i);
    if (n>LIE_WEIGHT_HEADER_LIMIT) { s=LIE_RESOURCE_LIMIT; message="Safetensors header exceeds byte limit"; goto done; }
    if (!n || n>(uint64_t)f->identity.st_size-8) goto done;
    f->data_offset=n+8; raw=malloc((size_t)n);
    if (!raw) { s=LIE_RESOURCE_LIMIT; message="Cannot allocate bounded header"; goto done; }
    if (!read_all(f->fd,8,raw,(size_t)n)) { s=LIE_BACKEND_FAILED; message="Cannot read header"; goto done; }
    if (!header(f,raw,(size_t)n)) goto done;
    if (!unchanged(f)) { s=LIE_BACKEND_FAILED; message="Shard changed during open"; goto done; }
    s=LIE_OK; *out=f; f=NULL;
done:
    free(raw); lie_weight_close(&f);
    if (s!=LIE_OK) return fail(e,s,message);
    return LIE_OK;
}
size_t lie_weight_count(const lie_weight_file *f) { return f?f->count:0; }
const lie_weight_info *lie_weight_at(const lie_weight_file *f, size_t i) { return f && i<f->count?&f->tensors[i].info:NULL; }
size_t lie_weight_find(const lie_weight_file *f, const char *name) {
    if (!f || !name) return SIZE_MAX;
    size_t a=0,b=f->count;
    while (a<b) {
        size_t m=a+(b-a)/2; int order=strcmp(name,f->tensors[m].info.name);
        if (!order) return m;
        if (order<0) b=m; else a=m+1;
    }
    return SIZE_MAX;
}
lie_status lie_weight_read(const lie_weight_file *f, size_t i, uint64_t offset,
                           void *out, size_t bytes, lie_error *e) {
    if (!f || i>=f->count || (!out && bytes)) return fail(e,LIE_INVALID,"Invalid tensor read destination or index");
    const tensor *t=&f->tensors[i];
    if (offset>t->info.bytes || bytes>t->info.bytes-offset) return fail(e,LIE_INVALID,"Read exceeds tensor extent");
    if (!unchanged(f) || !read_all(f->fd,f->data_offset+t->offset+offset,out,bytes) || !unchanged(f))
        return fail(e,LIE_BACKEND_FAILED,"Shard changed or tensor read failed; discard output");
    return LIE_OK;
}
