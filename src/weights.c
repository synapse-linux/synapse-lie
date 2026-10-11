/* SPDX-License-Identifier: MIT */
/* Narrow Safetensors JSON grammar; no model or HTTP dependencies. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include "lie/weights.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct { lie_weight_info info; uint64_t offset; } tensor;
struct lie_weight_file {
    int fd;
    struct stat identity;
    uint64_t data_offset;
    size_t count, capacity;
    tensor *tensors;
};
#include "weight_json.h"

static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}
static unsigned dtype(const char *s, lie_weight_dtype *out) {
    static const char *const names[]={"BOOL","U8","I8","U16","I16","F16","BF16","U32","I32","F32","U64","I64","F64","F8_E4M3"};
    static const unsigned widths[]={1,1,1,2,2,2,2,4,4,4,8,8,8,1};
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
static bool same_file(int fd, const struct stat *identity) {
    struct stat s;
    return fstat(fd,&s)==0 && S_ISREG(s.st_mode) &&
        s.st_dev==identity->st_dev && s.st_ino==identity->st_ino && s.st_size==identity->st_size &&
        s.st_mtim.tv_sec==identity->st_mtim.tv_sec && s.st_mtim.tv_nsec==identity->st_mtim.tv_nsec &&
        s.st_ctim.tv_sec==identity->st_ctim.tv_sec && s.st_ctim.tv_nsec==identity->st_ctim.tv_nsec;
}
static bool unchanged(const lie_weight_file *f) { return same_file(f->fd,&f->identity); }
lie_status lie_weight_file_release_pages(const lie_weight_file *f,uint32_t *advised,lie_error *e) {
    if(!f || !advised)return fail(e,LIE_INVALID,"Missing checkpoint page-release owner or result");
    if(!unchanged(f))return fail(e,LIE_BACKEND_FAILED,"Checkpoint source file changed before page release");
    *advised=posix_fadvise(f->fd,0,0,POSIX_FADV_DONTNEED)==0;
    return unchanged(f)?LIE_OK:fail(e,LIE_BACKEND_FAILED,"Checkpoint source file changed during page release");
}
lie_status lie_weight_source_check(const lie_weight_source *s,lie_error *e) {
    if(!s || !s->file || s->offset>(uint64_t)s->file->identity.st_size || s->bytes>(uint64_t)s->file->identity.st_size-s->offset)
        return fail(e,LIE_INVALID,"Invalid immutable checkpoint source extent");
    return unchanged(s->file)?LIE_OK:fail(e,LIE_BACKEND_FAILED,"Checkpoint source file changed");
}
uint64_t lie_weight_source_file_bytes(const lie_weight_source *s) {return s && s->file?(uint64_t)s->file->identity.st_size:0;}
lie_status lie_weight_source_tensor(const lie_weight_file *f,size_t i,uint64_t offset,size_t bytes,lie_weight_source *out,lie_error *e) {
    if(!f || !out || i>=f->count || offset>f->tensors[i].info.bytes || bytes>f->tensors[i].info.bytes-offset)
        return fail(e,LIE_INVALID,"Invalid checkpoint tensor source selection");
    lie_weight_source s={f,f->data_offset+f->tensors[i].offset+offset,bytes};
    lie_status r=lie_weight_source_check(&s,e);if(r==LIE_OK)*out=s;return r;
}
lie_status lie_weight_source_open_random(const lie_weight_source *s,int *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing SSD checkpoint descriptor destination");
    lie_status r=lie_weight_source_check(s,e);if(r!=LIE_OK)return r;
    char path[64];int n=snprintf(path,sizeof(path),"/proc/self/fd/%d",s->file->fd);
    if(n<=0 || (size_t)n>=sizeof(path))return fail(e,LIE_INVALID,"Pinned SSD descriptor path overflows");
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if(fd<0)return fail(e,LIE_BACKEND_FAILED,"Cannot open pinned SSD checkpoint");
    if(!same_file(fd,&s->file->identity) || posix_fadvise(fd,0,0,POSIX_FADV_RANDOM)) {
        close(fd);return fail(e,LIE_BACKEND_FAILED,"SSD checkpoint identity or random-read advice failed");
    }
    *out=fd;return LIE_OK;
}
lie_status lie_weight_source_open_direct(const lie_weight_source *s,int *out,uint32_t *refused,lie_error *e) {
    if(!out || !refused)return fail(e,LIE_INVALID,"Missing direct checkpoint descriptor destination");
    lie_status r=lie_weight_source_check(s,e);if(r!=LIE_OK)return r;*refused=0;
#ifdef O_DIRECT
    char path[64];int n=snprintf(path,sizeof(path),"/proc/self/fd/%d",s->file->fd);
    if(n<=0 || (size_t)n>=sizeof(path))return fail(e,LIE_INVALID,"Pinned checkpoint descriptor path overflows");
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_DIRECT);
    if(fd<0) {if(errno==EINVAL) {*refused=1;return LIE_OK;}return fail(e,LIE_BACKEND_FAILED,"Cannot open pinned checkpoint with O_DIRECT");}
    if(!same_file(fd,&s->file->identity)) {close(fd);return fail(e,LIE_BACKEND_FAILED,"Direct checkpoint identity changed");}
    *out=fd;return LIE_OK;
#else
    *refused=1;return LIE_OK;
#endif
}
struct lie_weight_mapping { const lie_weight_file *file;pthread_t owner;void *base;size_t bytes;uint64_t file_offset,locked_views; };
size_t lie_weight_mapping_storage(void) { return sizeof(lie_weight_mapping); }
uint64_t lie_weight_mapping_extent(const lie_weight_file *f) { return f && f->identity.st_size>0?(uint64_t)f->identity.st_size:0; }
uint64_t lie_weight_mapping_bytes(const lie_weight_mapping *m) {return m && m->base?m->bytes:0;}
const lie_weight_file *lie_weight_mapping_file(const lie_weight_mapping *m) { return m?m->file:NULL; }
uint64_t lie_weight_mapping_locked_views(const lie_weight_mapping *m) {return m?m->locked_views:0;}
lie_status lie_weight_mapping_check(const lie_weight_mapping *m,lie_error *e) {
    if(!m || !m->base || !m->file)return fail(e,LIE_INVALID,"Missing read-only weight mapping");
    return unchanged(m->file)?LIE_OK:fail(e,LIE_BACKEND_FAILED,"Mapped weight file changed");
}
lie_status lie_weight_mapping_close(lie_weight_mapping **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing weight mapping handle");
    lie_weight_mapping *m=*out;if(!m)return LIE_OK;
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Weight mapping belongs to another creator");
    if(m->locked_views)return fail(e,LIE_INVALID,"Weight mapping still has locked table views");
    if(m->base && munmap(m->base,m->bytes))return fail(e,LIE_BACKEND_FAILED,"Cannot retire read-only weight mapping");
    free(m);*out=NULL;return LIE_OK;
}
static lie_status mapping_open(const lie_weight_file *f,uint64_t offset,size_t bytes,int flags,lie_weight_mapping **out,lie_error *e) {
    if(!f || !out || *out)return fail(e,LIE_INVALID,"Invalid weight mapping destination");
    uint64_t extent=lie_weight_mapping_extent(f);
    if(!bytes || bytes>PTRDIFF_MAX || offset>INT64_MAX || (off_t)offset<0 || (uint64_t)(off_t)offset!=offset)
        return fail(e,LIE_RESOURCE_LIMIT,"Weight mapping exceeds address space or file offsets");
    if(offset>extent || bytes>extent-offset)return fail(e,LIE_INVALID,"Weight mapping exceeds file extent");
    if(!unchanged(f))return fail(e,LIE_BACKEND_FAILED,"Weight file changed before mapping");
    lie_weight_mapping *m=calloc(1,sizeof(*m));if(!m)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate weight mapping metadata");
    m->owner=pthread_self();m->file=f;m->bytes=bytes;m->file_offset=offset;
    m->base=mmap(NULL,m->bytes,PROT_READ,flags,f->fd,(off_t)offset);
    if(m->base==MAP_FAILED) { int reason=errno;free(m);return fail(e,reason==ENOMEM?LIE_RESOURCE_LIMIT:LIE_BACKEND_FAILED,"Cannot map read-only weight file"); }
    *out=m;
    (void)posix_madvise(m->base,m->bytes,POSIX_MADV_RANDOM);
    if(!unchanged(f)) {
        lie_error cleanup={0};(void)lie_weight_mapping_close(out,&cleanup);
        return fail(e,LIE_BACKEND_FAILED,"Weight file changed during mapping");
    }
    return LIE_OK;
}
lie_status lie_weight_mapping_open(const lie_weight_file *f,lie_weight_mapping **out,lie_error *e) {
    if(!f || !out || *out)return fail(e,LIE_INVALID,"Invalid weight mapping destination");
    uint64_t bytes=lie_weight_mapping_extent(f);
    if(!bytes || bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Weight mapping exceeds address space");
    return mapping_open(f,0,(size_t)bytes,MAP_PRIVATE,out,e);
}
lie_status lie_weight_mapping_open_shared(const lie_weight_file *f,lie_weight_mapping **out,lie_error *e) {
    if(!f || !out || *out)return fail(e,LIE_INVALID,"Invalid shared weight mapping destination");
    uint64_t bytes=lie_weight_mapping_extent(f);
    if(!bytes || bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Shared weight mapping exceeds address space");
    return mapping_open(f,0,(size_t)bytes,MAP_SHARED,out,e);
}
lie_status lie_weight_mapping_source_plan(const lie_weight_source *s,lie_weight_mapping_source_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing component mapping plan destination");
    lie_status r=lie_weight_source_check(s,e);if(r!=LIE_OK)return r;
    if(!s->bytes || s->bytes>PTRDIFF_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Component mapping requires an addressable positive payload");
    long page=sysconf(_SC_PAGESIZE);
    if(page<=0)return fail(e,LIE_BACKEND_FAILED,"Cannot determine component mapping allocation granularity");
    uint64_t prefix=s->offset%(uint64_t)page,at=s->offset-prefix;
    if(prefix>(uint64_t)PTRDIFF_MAX-s->bytes || at>INT64_MAX || (off_t)at<0 || (uint64_t)(off_t)at!=at)
        return fail(e,LIE_RESOURCE_LIMIT,"Component mapping extent overflows");
    *out=(lie_weight_mapping_source_sizes){at,(size_t)(prefix+s->bytes),(size_t)prefix};return LIE_OK;
}
lie_status lie_weight_mapping_open_source(const lie_weight_source *s,lie_weight_mapping **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid component mapping destination");
    lie_weight_mapping_source_sizes p;lie_status r=lie_weight_mapping_source_plan(s,&p,e);if(r!=LIE_OK)return r;
    return mapping_open(s->file,p.file_offset,p.mapped_bytes,MAP_SHARED,out,e);
}
lie_status lie_weight_mapping_source_view(const lie_weight_mapping *m,const lie_weight_source *s,const void **out,lie_error *e) {
    if(!m || !s || !out || !m->base || m->file!=s->file || s->offset<m->file_offset)
        return fail(e,LIE_INVALID,"Invalid component mapping source view");
    uint64_t at=s->offset-m->file_offset;
    if(at>m->bytes || s->bytes>m->bytes-at)return fail(e,LIE_INVALID,"Component mapping view exceeds mapped extent");
    lie_status r=lie_weight_mapping_check(m,e);if(r==LIE_OK)*out=(const unsigned char*)m->base+(size_t)at;return r;
}
lie_status lie_weight_mapping_view(const lie_weight_mapping *m,size_t i,uint64_t offset,size_t bytes,const void **out,lie_error *e) {
    if(!m || !out || !m->file || i>=m->file->count)return fail(e,LIE_INVALID,"Invalid mapped tensor selection");
    const tensor *t=&m->file->tensors[i];
    if(offset>t->info.bytes || bytes>t->info.bytes-offset)return fail(e,LIE_INVALID,"Mapped tensor range is out of bounds");
    uint64_t at=m->file->data_offset+t->offset+offset;
    if(at<m->file_offset)return fail(e,LIE_INVALID,"Mapped tensor precedes mapped extent");
    at-=m->file_offset;
    if(at>m->bytes || bytes>m->bytes-at)return fail(e,LIE_INVALID,"Mapped tensor exceeds mapped extent");
    lie_status r=lie_weight_mapping_check(m,e);if(r==LIE_OK)*out=(const unsigned char*)m->base+(size_t)at;return r;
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
lie_status lie_weight_source_read_fd(const lie_weight_source *s,int fd,uint64_t offset,void *dst,size_t bytes,lie_error *e) {
    lie_status r=lie_weight_source_check(s,e);if(r!=LIE_OK)return r;
    if(fd<0 || (!dst && bytes) || offset>s->bytes || bytes>s->bytes-offset)
        return fail(e,LIE_INVALID,"SSD checkpoint read exceeds its source extent");
    if(!same_file(fd,&s->file->identity) || !read_all(fd,s->offset+offset,dst,bytes) || !same_file(fd,&s->file->identity))
        return fail(e,LIE_BACKEND_FAILED,"SSD checkpoint read failed or its identity changed");
    return LIE_OK;
}
lie_status lie_weight_source_read(const lie_weight_source *s,uint64_t offset,void *dst,size_t bytes,lie_error *e) {
    lie_status r=lie_weight_source_check(s,e);if(r!=LIE_OK)return r;
    if((!dst && bytes) || offset>s->bytes || bytes>s->bytes-offset)
        return fail(e,LIE_INVALID,"Checkpoint buffered read exceeds its source extent");
    if(!read_all(s->file->fd,s->offset+offset,dst,bytes) || !unchanged(s->file))
        return fail(e,LIE_BACKEND_FAILED,"Buffered checkpoint read failed or its identity changed");
    return LIE_OK;
}
lie_status lie_weight_mapping_span_check(const lie_weight_mapping *m,const void *p,size_t bytes,lie_error *e) {
    if(!m || !m->base || !p)return fail(e,LIE_INVALID,"Invalid mapped page range");
    uintptr_t at=(uintptr_t)p,base=(uintptr_t)m->base;
    if(at<base || at-base>m->bytes || bytes>m->bytes-(at-base))
        return fail(e,LIE_INVALID,"Mapped page range exceeds the file view");
    return lie_weight_mapping_check(m,e);
}
static int page_destination(const lie_weight_mapping *m,const void *out,size_t bytes,size_t alignment) {
    if(!bytes)return 1;
    uintptr_t x=(uintptr_t)out;
    if(!x || x%alignment || bytes>UINTPTR_MAX-x)return 0;
    const void *objects[]={m,m->file,m->base};
    const size_t sizes[]={sizeof(*m),sizeof(*m->file),m->bytes};
    for(unsigned i=0;i<3;++i) {
        uintptr_t y=(uintptr_t)objects[i];
        if(x<=y?y-x<bytes:x-y<sizes[i])return 0;
    }
    return 1;
}
lie_status lie_weight_mapping_read_span(const lie_weight_mapping *m,const void *p,size_t bytes,void *out,lie_error *e) {
    lie_status r=lie_weight_mapping_span_check(m,p,bytes,e);if(r!=LIE_OK)return r;
    uintptr_t base=(uintptr_t)m->base;
    if(!page_destination(m,out,bytes,1))
        return fail(e,LIE_INVALID,"Invalid or overlapping buffered page destination");
    if(!read_all(m->file->fd,m->file_offset+((uintptr_t)p-base),out,bytes) || !unchanged(m->file))
        return fail(e,LIE_BACKEND_FAILED,"Buffered table page read failed or the file changed");
    return LIE_OK;
}
lie_status lie_weight_mapping_lock_span(lie_weight_mapping *m,const void *p,size_t bytes,uint32_t *locked,lie_error *e) {
    if(!m || !locked || !bytes)return fail(e,LIE_INVALID,"Invalid table page lock request");
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Page locking belongs to the mapping creator");
    lie_status r=lie_weight_mapping_span_check(m,p,bytes,e);if(r!=LIE_OK)return r;
    if(!page_destination(m,locked,sizeof(*locked),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Page lock output aliases retained metadata or mapped data");
    if(m->locked_views==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Table page lock counter is exhausted");
    *locked=0;
    if(mlock(p,bytes)==0) {++m->locked_views;*locked=1;}
    return LIE_OK;
}
lie_status lie_weight_mapping_unlock_span(lie_weight_mapping *m,const void *p,size_t bytes,lie_error *e) {
    if(!m || !p || !bytes || !m->locked_views)return fail(e,LIE_INVALID,"Invalid table page unlock request");
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Page unlocking belongs to the mapping creator");
    uintptr_t at=(uintptr_t)p,base=(uintptr_t)m->base;
    if(at<base || at-base>m->bytes || bytes>m->bytes-(at-base))
        return fail(e,LIE_INVALID,"Table page unlock exceeds the file view");
    /* A changed file must not prevent retirement of already-locked pages. */
    if(munlock(p,bytes))return fail(e,LIE_BACKEND_FAILED,"Cannot retire locked table pages");
    --m->locked_views;return LIE_OK;
}
void lie_weight_close(lie_weight_file **p) {
    if (!p || !*p) return;
    lie_weight_file *f=*p; *p=NULL;
    if (f->fd>=0) close(f->fd);
    for (size_t i=0;i<f->count;++i) free((void *)f->tensors[i].info.name);
    free(f->tensors); free(f);
}
lie_status lie_weight_file_reference_fd(int fd,lie_weight_file **out,lie_error *e) {
    if(fd<0 || !out || *out)return fail(e,LIE_INVALID,"Invalid raw weight source descriptor or destination");
    if(sizeof(off_t)<8)return fail(e,LIE_UNSUPPORTED,"Raw weight sources require 64-bit file offsets");
    int flags=fcntl(fd,F_GETFL);
    if(flags<0 || (flags&O_ACCMODE)==O_WRONLY
#ifdef O_PATH
       || (flags&O_PATH)
#endif
       )return fail(e,LIE_INVALID,"Raw weight source descriptor is not readable");
    struct stat identity;
    if(fstat(fd,&identity)!=0 || !S_ISREG(identity.st_mode) || identity.st_size<=0)
        return fail(e,LIE_INVALID,"Raw weight source is not a positive regular file");
    int owned=fcntl(fd,F_DUPFD_CLOEXEC,0);
    if(owned<0)return fail(e,LIE_BACKEND_FAILED,"Cannot duplicate raw weight source descriptor");
    struct stat pinned;
    if(fstat(owned,&pinned)!=0 || pinned.st_dev!=identity.st_dev || pinned.st_ino!=identity.st_ino ||
       pinned.st_size!=identity.st_size || pinned.st_mtim.tv_sec!=identity.st_mtim.tv_sec ||
       pinned.st_mtim.tv_nsec!=identity.st_mtim.tv_nsec || pinned.st_ctim.tv_sec!=identity.st_ctim.tv_sec ||
       pinned.st_ctim.tv_nsec!=identity.st_ctim.tv_nsec) {
        close(owned);
        return fail(e,LIE_BACKEND_FAILED,"Raw weight source changed while pinning its descriptor");
    }
    lie_weight_file *f=calloc(1,sizeof(*f));
    if(!f) {close(owned);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate raw weight source owner");}
    f->fd=owned;f->identity=pinned;*out=f;return LIE_OK;
}
lie_status lie_weight_source_range(const lie_weight_file *f,uint64_t offset,uint64_t bytes,
                                   lie_weight_source *out,lie_error *e) {
    if(!f || !out || offset>(uint64_t)f->identity.st_size ||
       bytes>(uint64_t)f->identity.st_size-offset)
        return fail(e,LIE_INVALID,"Raw weight source range exceeds its pinned file");
    lie_weight_source s={f,offset,bytes};
    lie_status r=lie_weight_source_check(&s,e);if(r==LIE_OK)*out=s;return r;
}
static lie_status open_shard(int directory, const char *path, uint64_t *budget,
                            lie_weight_file **out, lie_error *e) {
    if (!out || *out || !path || !*path) return fail(e,LIE_INVALID,"Expected an empty shard handle and a path");
    if (sizeof(off_t)<8) return fail(e,LIE_UNSUPPORTED,"Safetensors requires 64-bit file offsets");
    lie_weight_file *f=calloc(1,sizeof(*f));
    if (!f) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate shard handle");
    f->fd=openat(directory,path,O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    lie_status s=LIE_INVALID; const char *message="Invalid Safetensors header or tensor extents";
    unsigned char *raw=NULL, prefix[8];
    if (f->fd<0 || fstat(f->fd,&f->identity)) { s=LIE_BACKEND_FAILED; message="Cannot open or stat shard"; goto done; }
    if (!S_ISREG(f->identity.st_mode) || f->identity.st_size<8) goto done;
    if (*budget<8) { s=LIE_RESOURCE_LIMIT; message="Aggregate shard header byte limit"; goto done; }
    *budget-=8;
    if (!read_all(f->fd,0,prefix,sizeof(prefix))) { s=LIE_BACKEND_FAILED; message="Cannot read header length"; goto done; }
    uint64_t n=0;
    for (unsigned i=0;i<8;++i) n|=(uint64_t)prefix[i]<<(8*i);
    if (n>LIE_WEIGHT_HEADER_LIMIT) { s=LIE_RESOURCE_LIMIT; message="Safetensors header exceeds byte limit"; goto done; }
    if (n>*budget) { s=LIE_RESOURCE_LIMIT; message="Aggregate shard header byte limit"; goto done; }
    if (!n || n>(uint64_t)f->identity.st_size-8) goto done;
    *budget-=n;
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
lie_status lie_weight_open(const char *path, lie_weight_file **out, lie_error *e) {
    uint64_t budget=LIE_WEIGHT_HEADER_LIMIT+8u;
    return open_shard(AT_FDCWD,path,&budget,out,e);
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

typedef struct { char *name; size_t tensor_index; uint32_t shard;size_t ordinal; } index_entry;
typedef struct { char *name; lie_weight_file *file; } index_shard;
struct lie_weight_index {
    int directory, fd;
    struct stat identity;
    index_entry *entries;
    size_t *original;
    size_t count, capacity;
    index_shard shards[LIE_WEIGHT_SHARD_LIMIT];
    uint32_t shard_count;
    bool declared_total;
    uint64_t total;
    lie_weight_index_stats stats;
};
static int entry_compare(const void *a,const void *b) {
    return strcmp(((const index_entry *)a)->name,((const index_entry *)b)->name);
}
static bool shard_name(const char *name) {
    size_t n=strlen(name);
    if (n<13 || strcmp(name+n-12,".safetensors")) return false;
    for (size_t i=0;i<n;++i) {
        unsigned char c=(unsigned char)name[i];
        if (!((c>='a'&&c<='z') || (c>='A'&&c<='Z') || (c>='0'&&c<='9') || c=='_' || c=='-' || c=='.')) return false;
    }
    return name[0]!='.';
}
static bool index_map(lie_weight_index *idx,json *j) {
    if (!take(j,'{') || take(j,'}')) return false;
    do {
        char name[LIE_WEIGHT_NAME_LIMIT+1],file[256];
        if (idx->count==LIE_WEIGHT_INDEX_TENSOR_LIMIT || !string(j,name,sizeof(name)) ||
            !*name || !take(j,':') || !string(j,file,sizeof(file)) || !shard_name(file)) return false;
        uint32_t shard=0;
        while (shard<idx->shard_count && strcmp(file,idx->shards[shard].name)) ++shard;
        if (shard==idx->shard_count) {
            if (shard==LIE_WEIGHT_SHARD_LIMIT) return false;
            idx->shards[shard].name=strdup(file);
            if (!idx->shards[shard].name) return false;
            ++idx->shard_count;
        }
        if (idx->count==idx->capacity) {
            size_t capacity=idx->capacity?idx->capacity*2:64;
            index_entry *entries=realloc(idx->entries,capacity*sizeof(*entries));
            if (!entries) return false;
            idx->entries=entries;idx->capacity=capacity;
        }
        char *copy=strdup(name);
        if (!copy) return false;
        idx->entries[idx->count]=(index_entry){copy,SIZE_MAX,shard,idx->count};++idx->count;
        if (take(j,'}')) return true;
    } while (take(j,','));
    return false;
}
static bool index_metadata(lie_weight_index *idx,json *j) {
    if (!take(j,'{')) return false;
    if (take(j,'}')) return true;
    char key[32];
    if (!string(j,key,sizeof(key)) || strcmp(key,"total_size") || !take(j,':') ||
        !number(j,&idx->total) || !take(j,'}')) return false;
    idx->declared_total=true;
    return true;
}
static bool index_json(lie_weight_index *idx,const unsigned char *raw,size_t n) {
    json j={raw,raw+n};unsigned fields=0;
    if (!take(&j,'{') || take(&j,'}')) return false;
    do {
        char key[32];unsigned bit;
        if (!string(&j,key,sizeof(key)) || !take(&j,':')) return false;
        if (!strcmp(key,"metadata")) bit=1;
        else if (!strcmp(key,"weight_map")) bit=2;
        else return false;
        if (fields&bit) return false;
        fields|=bit;
        if (!(bit==1?index_metadata(idx,&j):index_map(idx,&j))) return false;
        if (take(&j,'}')) break;
        if (!take(&j,',')) return false;
    } while (true);
    space(&j);
    if (j.p!=j.end || !(fields&2)) return false;
    qsort(idx->entries,idx->count,sizeof(*idx->entries),entry_compare);
    for (size_t i=1;i<idx->count;++i)
        if (!strcmp(idx->entries[i-1].name,idx->entries[i].name)) return false;
    return true;
}
void lie_weight_index_close(lie_weight_index **p) {
    if (!p || !*p) return;
    lie_weight_index *idx=*p;*p=NULL;
    if (idx->directory>=0) close(idx->directory);
    if (idx->fd>=0) close(idx->fd);
    for (size_t i=0;i<idx->count;++i) free(idx->entries[i].name);
    free(idx->entries);free(idx->original);
    for (uint32_t i=0;i<idx->shard_count;++i) {
        free(idx->shards[i].name);lie_weight_close(&idx->shards[i].file);
    }
    free(idx);
}
size_t lie_weight_index_find(const lie_weight_index *idx,const char *name) {
    if (!idx || !name) return SIZE_MAX;
    size_t lo=0,hi=idx->count;
    while (lo<hi) {
        size_t mid=lo+(hi-lo)/2;int order=strcmp(name,idx->entries[mid].name);
        if (!order) return mid;
        if (order<0) hi=mid;else lo=mid+1;
    }
    return SIZE_MAX;
}
lie_status lie_weight_index_open(const char *directory,lie_weight_index **out,lie_error *e) {
    if (!directory || !*directory || !out || *out) return fail(e,LIE_INVALID,"Expected model directory and empty index handle");
    lie_weight_index *idx=calloc(1,sizeof(*idx));
    if (!idx) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate checkpoint index");
    idx->directory=idx->fd=-1;
    lie_status status=LIE_INVALID;const char *message="Invalid Safetensors index or shard membership";
    unsigned char *raw=NULL;
    idx->directory=open(directory,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (idx->directory>=0) idx->fd=openat(idx->directory,"model.safetensors.index.json",O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    if (idx->fd<0 || fstat(idx->fd,&idx->identity)) { status=LIE_BACKEND_FAILED;message="Cannot open checkpoint directory/index";goto done; }
    if (!S_ISREG(idx->identity.st_mode) || idx->identity.st_size<=0) goto done;
    if (idx->identity.st_size>LIE_WEIGHT_INDEX_LIMIT) { status=LIE_RESOURCE_LIMIT;message="Checkpoint index byte limit";goto done; }
    size_t bytes=(size_t)idx->identity.st_size;
    raw=malloc(bytes);
    if (!raw) { status=LIE_RESOURCE_LIMIT;message="Cannot allocate bounded index input";goto done; }
    if (!read_all(idx->fd,0,raw,bytes)) { status=LIE_BACKEND_FAILED;message="Cannot read checkpoint index";goto done; }
    if (!index_json(idx,raw,bytes)) goto done;
    free(raw);raw=NULL;
    idx->original=malloc(idx->count*sizeof(*idx->original));
    if(!idx->original) {status=LIE_RESOURCE_LIMIT;message="Cannot retain original checkpoint tensor order";goto done;}
    for(size_t i=0;i<idx->count;++i)idx->original[idx->entries[i].ordinal]=i;
    uint64_t budget=LIE_WEIGHT_TOTAL_HEADER_LIMIT,total=0;size_t count=0;
    for (uint32_t s=0;s<idx->shard_count;++s) {
        lie_weight_file *f=NULL;
        status=open_shard(idx->directory,idx->shards[s].name,&budget,&f,e);
        if (status!=LIE_OK) { message=NULL;goto done; }
        idx->shards[s].file=f;status=LIE_INVALID;
        for (uint32_t t=0;t<s;++t) {
            const struct stat *old=&idx->shards[t].file->identity;
            if (old->st_dev==f->identity.st_dev && old->st_ino==f->identity.st_ino) goto done;
        }
        if (!f->count || f->count>idx->count-count) goto done;
        count+=f->count;
        uint64_t payload=(uint64_t)f->identity.st_size-f->data_offset;
        if (payload>UINT64_MAX-total) goto done;
        total+=payload;
        for (size_t t=0;t<f->count;++t) {
            size_t pos=lie_weight_index_find(idx,f->tensors[t].info.name);
            if (pos==SIZE_MAX || idx->entries[pos].shard!=s) goto done;
            idx->entries[pos].tensor_index=t;
        }
    }
    if (count!=idx->count || (idx->declared_total && total!=idx->total)) goto done;
    for (uint32_t s=0;s<idx->shard_count;++s)
        if (!unchanged(idx->shards[s].file)) { status=LIE_BACKEND_FAILED;message="Shard changed during index open";goto done; }
    if (!same_file(idx->fd,&idx->identity)) { status=LIE_BACKEND_FAILED;message="Checkpoint index changed during open";goto done; }
    idx->stats=(lie_weight_index_stats){idx->shard_count,(uint32_t)idx->count,bytes,LIE_WEIGHT_TOTAL_HEADER_LIMIT-budget,total};
    *out=idx;idx=NULL;status=LIE_OK;
done:
    free(raw);lie_weight_index_close(&idx);
    return status!=LIE_OK && message?fail(e,status,message):status;
}
lie_weight_index_stats lie_weight_index_get_stats(const lie_weight_index *idx) {
    return idx?idx->stats:(lie_weight_index_stats){0};
}
const lie_weight_file *lie_weight_index_file(const lie_weight_index *idx,uint32_t shard) {
    return idx && shard<idx->shard_count?idx->shards[shard].file:NULL;
}
const lie_weight_info *lie_weight_index_at(const lie_weight_index *idx,size_t i) {
    if (!idx || i>=idx->count) return NULL;
    const index_entry *entry=&idx->entries[i];
    return lie_weight_at(idx->shards[entry->shard].file,entry->tensor_index);
}
size_t lie_weight_index_original(const lie_weight_index *idx,size_t ordinal) {
    return idx && ordinal<idx->count?idx->original[ordinal]:SIZE_MAX;
}
lie_status lie_weight_index_source(const lie_weight_index *idx,size_t i,lie_weight_source *out,lie_error *e) {
    if(!idx || i>=idx->count || !out)return fail(e,LIE_INVALID,"Invalid checkpoint physical source index");
    const index_entry *entry=idx->entries+i;const lie_weight_file *file=idx->shards[entry->shard].file;
    const lie_weight_info *info=lie_weight_at(file,entry->tensor_index);
    if(!info || info->bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Checkpoint tensor exceeds source address space");
    return lie_weight_source_tensor(file,entry->tensor_index,0,(size_t)info->bytes,out,e);
}
lie_status lie_weight_index_component(const lie_weight_index *idx,size_t i,lie_weight_component *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing checkpoint component destination");
    const lie_weight_info *info=lie_weight_index_at(idx,i);
    if(!info)return fail(e,LIE_INVALID,"Invalid checkpoint component index");
    lie_weight_source source;lie_status s=lie_weight_index_source(idx,i,&source,e);if(s!=LIE_OK)return s;
    *out=(lie_weight_component){info,source};return LIE_OK;
}
lie_status lie_weight_index_read(const lie_weight_index *idx,size_t i,uint64_t offset,void *out,size_t bytes,lie_error *e) {
    if (!idx || i>=idx->count) return fail(e,LIE_INVALID,"Invalid checkpoint tensor index");
    const index_entry *entry=&idx->entries[i];
    return lie_weight_read(idx->shards[entry->shard].file,entry->tensor_index,offset,out,bytes,e);
}
static lie_status index_affine(const lie_weight_index *idx,const char *stem,uint32_t plane,int batch,lie_affine4 **out,lie_error *e) {
    if (!idx || !stem || !*stem || !out || *out) return fail(e,LIE_INVALID,"Expected tensor stem and empty affine binding");
    const char *suffix[]={".weight",".scales",".biases"};
    lie_weight_file *files[3];size_t slots[3];
    for (unsigned i=0;i<3;++i) {
        char name[LIE_WEIGHT_NAME_LIMIT+1];
        int n=snprintf(name,sizeof(name),"%s%s",stem,suffix[i]);
        if (n<0 || (size_t)n>=sizeof(name)) return fail(e,LIE_INVALID,"Affine tensor name exceeds limit");
        size_t at=lie_weight_index_find(idx,name);
        if (at==SIZE_MAX) return fail(e,LIE_INVALID,"Affine tensor is absent from checkpoint index");
        files[i]=idx->shards[idx->entries[at].shard].file;slots[i]=idx->entries[at].tensor_index;
    }
    return batch?lie_affine4_bind_plane(files[0],slots[0],files[1],slots[1],files[2],slots[2],plane,out,e):
        lie_affine4_bind(files[0],slots[0],files[1],slots[1],files[2],slots[2],out,e);
}
lie_status lie_weight_index_affine4(const lie_weight_index *idx,const char *stem,lie_affine4 **out,lie_error *e) {
    return index_affine(idx,stem,0,0,out,e);
}
lie_status lie_weight_index_affine4_plane(const lie_weight_index *idx,const char *stem,uint32_t plane,lie_affine4 **out,lie_error *e) {
    return index_affine(idx,stem,plane,1,out,e);
}
static lie_status sidecar_read(const lie_weight_index *idx,const char *name,
                           void *out,size_t capacity,size_t *bytes,unsigned *present,lie_error *e) {
    if (!idx || !name || !out || !bytes || name[0]=='.' || strlen(name)>255 || strlen(name)<6 ||
        strcmp(name+strlen(name)-5,".json") || strchr(name,'/') || strchr(name,'\\'))
        return fail(e,LIE_INVALID,"Expected bounded JSON sidecar name and destination");
    *bytes=0;
    int fd=openat(idx->directory,name,O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    if (fd<0) {
        if (present && errno==ENOENT) {*present=0;return LIE_OK;}
        return fail(e,LIE_BACKEND_FAILED,"Cannot open checkpoint sidecar");
    }
    struct stat identity;lie_status status=LIE_INVALID;const char *message="Invalid checkpoint sidecar";
    if (fstat(fd,&identity)) { status=LIE_BACKEND_FAILED;goto done; }
    if (!S_ISREG(identity.st_mode) || identity.st_size<=0) goto done;
    if (identity.st_size>1024*1024) { status=LIE_RESOURCE_LIMIT;message="Checkpoint sidecar byte limit";goto done; }
    if ((uint64_t)identity.st_size>capacity) { status=LIE_BUFFER_SMALL;message="Checkpoint sidecar destination too small";goto done; }
    if (!read_all(fd,0,out,(size_t)identity.st_size) || !same_file(fd,&identity)) {
        status=LIE_BACKEND_FAILED;message="Sidecar changed or read failed; discard output";goto done;
    }
    *bytes=(size_t)identity.st_size;status=LIE_OK;
done:
    close(fd);return status==LIE_OK?LIE_OK:fail(e,status,message);
}
lie_status lie_weight_index_metadata(const lie_weight_index *idx,const char *name,
                                    void *out,size_t capacity,size_t *bytes,lie_error *e) {
    return sidecar_read(idx,name,out,capacity,bytes,NULL,e);
}
lie_status lie_weight_index_metadata_optional(const lie_weight_index *idx,const char *name,
                                             void *out,size_t capacity,size_t *bytes,unsigned *present,lie_error *e) {
    if(!present)return fail(e,LIE_INVALID,"Missing checkpoint sidecar presence destination");
    lie_status status=sidecar_read(idx,name,out,capacity,bytes,present,e);
    if(status==LIE_OK && *bytes)*present=1;
    return status;
}
