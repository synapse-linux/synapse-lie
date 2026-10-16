/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "lie/gguf_source.h"
#include "lie/file_mapping.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
    char name[256];
    size_t offset, bytes;
    uint64_t count;
    uint32_t type, element_type;
} metadata;
struct lie_gguf_catalog {
    lie_file_mapping *storage;
    bool closing;
    lie_gguf_info info;
    unsigned char *header;
    size_t capacity;
    metadata *meta;
    lie_gguf_tensor *tensors;
    int fd;
    struct stat identity;
};
typedef struct {
    lie_gguf_catalog *catalog;
    const unsigned char *input;
    size_t input_bytes, pos;
    lie_error *error;
    lie_status status;
} reader;
static lie_status fail(lie_error *error, lie_status status, const char *fmt, ...) {
    if (error) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(error->message, sizeof(error->message), fmt, args);
        va_end(args);
    }
    return status;
}
static uint64_t le(const unsigned char *p, size_t n) {
    uint64_t x = 0;
    for (size_t i = 0; i < n; ++i) x |= (uint64_t)p[i] << (i * 8);
    return x;
}
/* Reads exactly the requested catalog field; no read-ahead into weights. */
static const unsigned char *take(reader *r, uint64_t count) {
    lie_gguf_catalog *c = r->catalog;
    if (r->status != LIE_OK) return NULL;
    if (count > LIE_GGUF_HEADER_LIMIT - r->pos) {
        r->status = fail(r->error, LIE_RESOURCE_LIMIT, "GGUF catalog exceeds 32 MiB");
        return NULL;
    }
    size_t n = (size_t)count, end = r->pos + n;
    if (end > c->info.file_bytes || (c->fd < 0 && end > r->input_bytes)) {
        r->status = fail(r->error, LIE_INVALID, "Truncated GGUF catalog at byte %zu", r->pos);
        return NULL;
    }
    if (end > c->capacity) {
        size_t cap = c->capacity ? c->capacity : 4096;
        while (cap < end) cap *= 2;
        unsigned char *buf = realloc(c->header, cap);
        if (!buf) {
            r->status = fail(r->error, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF catalog");
            return NULL;
        }
        c->header = buf;
        c->capacity = cap;
    }
    if (c->fd < 0) {
        if (n) memcpy(c->header + r->pos, r->input + r->pos, n);
    } else {
        size_t done = 0;
        while (done < n) {
            ssize_t got = pread(c->fd, c->header + r->pos + done, n - done,
                                (off_t)(r->pos + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) {
                r->status = fail(r->error, LIE_INVALID, "Cannot read GGUF catalog at byte %zu", r->pos + done);
                return NULL;
            }
            done += (size_t)got;
        }
    }
    const unsigned char *out = c->header + r->pos;
    r->pos = end;
    return out;
}
static uint64_t number(reader *r, size_t n) {
    const unsigned char *p = take(r, n);
    return p ? le(p, n) : 0;
}
static int name(reader *r, char out[256]) {
    uint64_t n = number(r, 8);
    if (r->status != LIE_OK) return 0;
    if (!n || n >= 256) {
        r->status = fail(r->error, LIE_INVALID, "Invalid GGUF name length");
        return 0;
    }
    const unsigned char *p = take(r, n);
    if (!p) return 0;
    if (memchr(p, 0, (size_t)n)) {
        r->status = fail(r->error, LIE_INVALID, "NUL in GGUF name");
        return 0;
    }
    memcpy(out, p, (size_t)n);
    out[n] = 0;
    return 1;
}
static size_t scalar_size(uint32_t type) {
    static const unsigned char sizes[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    return type < sizeof(sizes) ? sizes[type] : 0;
}
static int element(reader *r, uint32_t type) {
    size_t n = scalar_size(type);
    if (n) {
        const unsigned char *p = take(r, n);
        if (!p) return 0;
        if (type == 7 && *p > 1) {
            r->status = fail(r->error, LIE_INVALID, "Invalid GGUF boolean");
            return 0;
        }
        return 1;
    }
    if (type == 8) {
        uint64_t bytes = number(r, 8);
        return take(r, bytes) != NULL;
    }
    r->status = fail(r->error, LIE_UNSUPPORTED, "Unsupported GGUF metadata type %u", type);
    return 0;
}
static int value(reader *r, metadata *m) {
    m->offset = r->pos;
    m->count = 1;
    if (m->type == 9) {
        m->element_type = (uint32_t)number(r, 4);
        m->count = number(r, 8);
        if (r->status != LIE_OK) return 0;
        if (m->count > 2000000 || m->element_type == 9 ||
            (!scalar_size(m->element_type) && m->element_type != 8)) {
            r->status = fail(r->error, LIE_UNSUPPORTED, "Unsupported GGUF array");
            return 0;
        }
        m->offset = r->pos;
        size_t n = scalar_size(m->element_type);
        if (n) {
            const unsigned char *p = take(r, m->count * n);
            if (!p) return 0;
            if (m->element_type == 7)
                for (uint64_t i = 0; i < m->count; ++i) if (p[i] > 1) {
                    r->status = fail(r->error, LIE_INVALID, "Invalid GGUF array boolean");
                    return 0;
                }
        } else for (uint64_t i = 0; i < m->count; ++i)
            if (!element(r, m->element_type)) return 0;
    } else if (m->type == 8) {
        uint64_t n = number(r, 8);
        m->offset = r->pos;
        if (!take(r, n)) return 0;
    } else if (!element(r, m->type)) return 0;
    m->bytes = r->pos - m->offset;
    return 1;
}
static int compare_meta(const void *a, const void *b) {
    return strcmp(((const metadata *)a)->name, ((const metadata *)b)->name);
}
static int compare_tensor(const void *a, const void *b) {
    return strcmp(((const lie_gguf_tensor *)a)->name, ((const lie_gguf_tensor *)b)->name);
}
static int compare_offset(const void *a, const void *b) {
    const lie_gguf_tensor *x = *(const lie_gguf_tensor *const *)a;
    const lie_gguf_tensor *y = *(const lie_gguf_tensor *const *)b;
    return (x->offset > y->offset) - (x->offset < y->offset);
}
static int tensor_size(lie_gguf_tensor *t) {
    /* Catalog byte extents use the same format registry as the file reader.
     * Executable support remains the model binder's separate responsibility. */
    uint32_t block, width;
    if (lie_gguf_type_geometry(t->type,&block,&width,NULL)!=LIE_OK) return 0;
    if (t->ne[0] % block) return 0;
    uint64_t bytes = width;
    for (uint32_t i = 0; i < t->rank; ++i) {
        uint64_t dim = i ? t->ne[i] : t->ne[i] / block;
        if (!dim || dim > UINT64_MAX / bytes) return 0;
        bytes *= dim;
    }
    t->bytes = bytes;
    return 1;
}
static lie_status parse(reader *r) {
    lie_gguf_catalog *c = r->catalog;
    const unsigned char *magic = take(r, 4);
    if (!magic) return r->status;
    if (memcmp(magic, "GGUF", 4)) return fail(r->error, LIE_INVALID, "Expected GGUF magic");
    uint64_t version = number(r, 4), nt = number(r, 8), nm = number(r, 8);
    if (r->status != LIE_OK) return r->status;
    if (version != 3) return fail(r->error, LIE_UNSUPPORTED, "Only GGUFv3 is supported");
    if (!nt || nt > 16384 || nm > 8192) return fail(r->error, LIE_RESOURCE_LIMIT, "GGUF catalog count exceeds limits");
    c->info.tensor_count = (uint32_t)nt;
    c->info.metadata_count = (uint32_t)nm;
    c->tensors = calloc((size_t)nt, sizeof(*c->tensors));
    c->meta = calloc((size_t)nm + 1, sizeof(*c->meta));
    if (!c->tensors || !c->meta) return fail(r->error, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF index");
    for (uint32_t i = 0; i < nm; ++i) {
        metadata *m = &c->meta[i];
        if (!name(r, m->name)) return r->status;
        m->type = (uint32_t)number(r, 4);
        if (!value(r, m)) return r->status;
    }
    qsort(c->meta, (size_t)nm, sizeof(*c->meta), compare_meta);
    for (uint32_t i = 1; i < nm; ++i)
        if (!strcmp(c->meta[i-1].name, c->meta[i].name)) return fail(r->error, LIE_INVALID, "Duplicate GGUF metadata key");
    uint64_t alignment = 32;
    lie_gguf_value a;
    if (lie_gguf_metadata(c, "general.alignment", &a) && !lie_gguf_unsigned(&a, &alignment))
        return fail(r->error, LIE_INVALID, "GGUF alignment must be unsigned");
    if (!alignment || alignment > 4096 || (alignment & (alignment - 1)))
        return fail(r->error, LIE_INVALID, "Invalid GGUF alignment");
    c->info.alignment = (uint32_t)alignment;
    for (uint32_t i = 0; i < nt; ++i) {
        lie_gguf_tensor *t = &c->tensors[i];
        if (!name(r, t->name)) return r->status;
        t->rank = (uint32_t)number(r, 4);
        if (r->status != LIE_OK) return r->status;
        if (!t->rank || t->rank > 4) return fail(r->error, LIE_INVALID, "Invalid GGUF tensor rank");
        for (uint32_t d = 0; d < t->rank; ++d) t->ne[d] = number(r, 8);
        t->type = (uint32_t)number(r, 4);
        t->offset = number(r, 8);
        if (r->status != LIE_OK) return r->status;
        if (!tensor_size(t)) return fail(r->error, LIE_UNSUPPORTED, "Unsupported format/shape: %s", t->name);
    }
    c->info.catalog_bytes = r->pos;
    c->info.data_offset = (r->pos + alignment - 1) & ~(alignment - 1);
    if (c->info.data_offset > c->info.file_bytes) return fail(r->error, LIE_INVALID, "GGUF data offset exceeds file size");
    qsort(c->tensors, (size_t)nt, sizeof(*c->tensors), compare_tensor);
    for (uint32_t i = 1; i < nt; ++i)
        if (!strcmp(c->tensors[i-1].name, c->tensors[i].name)) return fail(r->error, LIE_INVALID, "Duplicate GGUF tensor name");
    const lie_gguf_tensor **ordered = malloc((size_t)nt * sizeof(*ordered));
    if (!ordered) return fail(r->error, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF extent index");
    for (uint32_t i = 0; i < nt; ++i) ordered[i] = &c->tensors[i];
    qsort(ordered, (size_t)nt, sizeof(*ordered), compare_offset);
    lie_status status = LIE_OK;
    uint64_t end = 0, available = c->info.file_bytes - c->info.data_offset;
    for (uint32_t i = 0; i < nt; ++i) {
        const lie_gguf_tensor *t = ordered[i];
        if (t->offset % alignment || t->offset < end || t->offset > available || t->bytes > available - t->offset) {
            status = fail(r->error, LIE_INVALID, "Invalid/overlapping GGUF extent: %s", t->name);
            break;
        }
        end = t->offset + t->bytes;
        c->info.payload_bytes += t->bytes; /* Nonoverlap bounds sum by file size. */
    }
    free(ordered);
    return status;
}
lie_status lie_gguf_catalog_close_checked(lie_gguf_catalog **p,lie_error *e) {
    if(!p||!*p)return LIE_OK;
    lie_gguf_catalog *c=*p;c->closing=true;
    lie_status status=lie_file_mapping_close(&c->storage,e);
    if(status!=LIE_OK)return status;
    c->fd=-1;
    free(c->tensors);free(c->meta);free(c->header);free(c);*p=NULL;
    return LIE_OK;
}
void lie_gguf_catalog_close(lie_gguf_catalog **p) {
    if(lie_gguf_catalog_close_checked(p,NULL)!=LIE_OK)abort();
}
static int same_stat(const struct stat *a, const struct stat *b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
        a->st_mtim.tv_sec == b->st_mtim.tv_sec && a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
        a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec &&
        a->st_atim.tv_sec == b->st_atim.tv_sec && a->st_atim.tv_nsec == b->st_atim.tv_nsec;
}
lie_status lie_gguf_catalog_check_identity(const lie_gguf_catalog *c, lie_error *error) {
    if (!c || c->closing || c->fd < 0) return fail(error, LIE_UNSUPPORTED, "Catalog has no file identity");
    struct stat now;
    if (fstat(c->fd, &now) || !same_stat(&c->identity, &now))
        return fail(error, LIE_INVALID, "GGUF file identity changed");
    return LIE_OK;
}
static void cleanup_error(lie_error *error,const lie_error *original,const lie_error *cleanup) {
    if(error)snprintf(error->message,sizeof(error->message),"%.115s; cleanup: %.115s",
        original->message,cleanup->message);
}
static lie_status discard_catalog(lie_gguf_catalog **out,lie_status cause,lie_error *error) {
    lie_error original={{0}},cleanup={{0}};if(error)original=*error;
    if(lie_gguf_catalog_close_checked(out,&cleanup)!=LIE_OK)cleanup_error(error,&original,&cleanup);
    return cause;
}
lie_status lie_gguf_catalog_open(const char *path, lie_gguf_catalog **out, lie_error *error) {
    if (!out) return fail(error, LIE_INVALID, "Missing GGUF output");
    *out = NULL;
    if (!path) return fail(error, LIE_INVALID, "Missing GGUF path");
    lie_gguf_catalog *c=calloc(1,sizeof(*c));
    if(!c)return fail(error,LIE_RESOURCE_LIMIT,"Cannot allocate GGUF catalog");
    c->fd=-1;*out=c;
    lie_status opened=lie_file_mapping_open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NOATIME|O_NONBLOCK,&c->storage,error);
    if(opened!=LIE_OK)return discard_catalog(out,opened,error);
    c->fd=lie_file_mapping_descriptor(c->storage);
    struct stat identity;
    if(fstat(c->fd,&identity)||!S_ISREG(identity.st_mode)||identity.st_size<24) {
        fail(error,LIE_INVALID,"Expected a regular GGUF file");
        return discard_catalog(out,LIE_INVALID,error);
    }
    c->identity = identity;
    c->info.file_bytes = (uint64_t)identity.st_size;
    reader r = {.catalog=c, .error=error};
    lie_status status = parse(&r);
    if (status == LIE_OK) status = lie_gguf_catalog_check_identity(c, error);
    if(status!=LIE_OK)return discard_catalog(out,status,error);
    return status;
}
lie_status lie_gguf_catalog_parse(const void *data, size_t bytes, uint64_t file_bytes,
                                lie_gguf_catalog **out, lie_error *error) {
    if (!out) return fail(error, LIE_INVALID, "Missing GGUF output");
    *out = NULL;
    if (!data || !bytes) return fail(error, LIE_INVALID, "Missing GGUF input");
    lie_gguf_catalog *c = calloc(1, sizeof(*c));
    if (!c) return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF catalog");
    c->fd = -1;
    c->info.file_bytes = file_bytes;
    reader r = {.catalog=c, .input=data, .input_bytes=bytes, .error=error};
    lie_status status = parse(&r);
    if (status != LIE_OK) lie_gguf_catalog_close(&c);
    *out = c;
    return status;
}
const lie_gguf_info *lie_gguf_catalog_info(const lie_gguf_catalog *c) { return c ? &c->info : NULL; }
const lie_gguf_tensor *lie_gguf_tensor_at(const lie_gguf_catalog *c, uint32_t i) {
    return c && i < c->info.tensor_count ? &c->tensors[i] : NULL;
}
const lie_gguf_tensor *lie_gguf_tensor_find(const lie_gguf_catalog *c, const char *key) {
    if (!c || !key) return NULL;
    uint32_t lo = 0, hi = c->info.tensor_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int order = strcmp(key, c->tensors[mid].name);
        if (!order) return &c->tensors[mid];
        if (order < 0) hi = mid; else lo = mid + 1;
    }
    return NULL;
}
int lie_gguf_metadata(const lie_gguf_catalog *c, const char *key, lie_gguf_value *out) {
    if (!c || !key || !out) return 0;
    uint32_t lo = 0, hi = c->info.metadata_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        const metadata *m = &c->meta[mid];
        int order = strcmp(key, m->name);
        if (!order) {
            *out = (lie_gguf_value){.data=c->header + m->offset, .bytes=m->bytes,
                .count=m->count, .type=m->type, .element_type=m->element_type};
            return 1;
        }
        if (order < 0) hi = mid; else lo = mid + 1;
    }
    return 0;
}
int lie_gguf_unsigned(const lie_gguf_value *v, uint64_t *out) {
    if (!v || !out || !v->data || (v->type != 0 && v->type != 2 && v->type != 4 && v->type != 10) ||
        v->bytes != scalar_size(v->type)) return 0;
    *out = le(v->data, v->bytes);
    return 1;
}
int lie_gguf_float(const lie_gguf_value *v, double *out) {
    if (!v || !out || !v->data) return 0;
    if (v->type == 6 && v->bytes == 4) {
        uint32_t bits = (uint32_t)le(v->data, 4);
        float x;
        memcpy(&x, &bits, 4);
        *out = x;
    } else if (v->type == 12 && v->bytes == 8) {
        uint64_t bits = le(v->data, 8);
        memcpy(out, &bits, 8);
    } else return 0;
    return isfinite(*out);
}
int lie_gguf_string_equal(const lie_gguf_value *v, const char *s) {
    return v && s && v->data && v->type == 8 && strlen(s) == v->bytes && !memcmp(v->data, s, v->bytes);
}

struct lie_gguf_payload {
    lie_file_mapping *storage;
    bool closing;
    void *data;
    size_t bytes;
    uint64_t data_offset;
    lie_gguf_tensor *tensors;
    uint32_t tensor_count;
    int fd;
    struct stat identity;
};
lie_status lie_gguf_payload_close_checked(lie_gguf_payload **ptr,lie_error *e) {
    if(!ptr||!*ptr)return LIE_OK;
    lie_gguf_payload *p=*ptr;p->closing=true;
    lie_status status=lie_file_mapping_close(&p->storage,e);
    if(status!=LIE_OK)return status;
    p->fd=-1;p->data=NULL;
    free(p->tensors);free(p);*ptr=NULL;return LIE_OK;
}
void lie_gguf_payload_close(lie_gguf_payload **ptr) {
    if(lie_gguf_payload_close_checked(ptr,NULL)!=LIE_OK)abort();
}
lie_status lie_gguf_payload_check_identity(const lie_gguf_payload *p,lie_error *e) {
    if (!p || p->closing || p->fd<0) return fail(e,LIE_INVALID,"Missing GGUF weight mapping");
    struct stat now;
    if (fstat(p->fd,&now) || !same_stat(&p->identity,&now)) return fail(e,LIE_INVALID,"GGUF mapped file identity changed");
    return LIE_OK;
}
static lie_status discard_payload(lie_gguf_payload **out,lie_status cause,lie_error *error) {
    lie_error original={{0}},cleanup={{0}};if(error)original=*error;
    if(lie_gguf_payload_close_checked(out,&cleanup)!=LIE_OK)cleanup_error(error,&original,&cleanup);
    return cause;
}
lie_status lie_gguf_payload_open(const lie_gguf_catalog *c,lie_gguf_payload **out,lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing GGUF mapping output");
    *out=NULL;
    if (!c || c->fd<0) return fail(e,LIE_UNSUPPORTED,"Only file catalogs can map weights");
    lie_status s=lie_gguf_catalog_check_identity(c,e); if(s!=LIE_OK) return s;
    if(c->info.file_bytes>SIZE_MAX) return fail(e,LIE_RESOURCE_LIMIT,"GGUF mapping exceeds address space");
    lie_gguf_payload *p=calloc(1,sizeof(*p));
    if (!p) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GGUF mapping");
    *out=p;
    p->fd=-1;p->bytes=(size_t)c->info.file_bytes;p->identity=c->identity;
    p->data_offset=c->info.data_offset;p->tensor_count=c->info.tensor_count;
    p->tensors=malloc((size_t)p->tensor_count*sizeof(*p->tensors));
    if(!p->tensors) {
        fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate mapped tensor index");
        return discard_payload(out,LIE_RESOURCE_LIMIT,e);
    }
    memcpy(p->tensors,c->tensors,(size_t)p->tensor_count*sizeof(*p->tensors));
    s=lie_file_mapping_duplicate(c->fd,&p->storage,e);if(s!=LIE_OK)return discard_payload(out,s,e);
    p->fd=lie_file_mapping_descriptor(p->storage);
    s=lie_file_mapping_map(p->storage,p->bytes,false,e);if(s!=LIE_OK)return discard_payload(out,s,e);
    p->data=(void*)lie_file_mapping_data(p->storage,NULL);
    s=lie_gguf_payload_check_identity(p,e);
    if(s!=LIE_OK)return discard_payload(out,s,e);
    return s;
}
const void *lie_gguf_payload_data(const lie_gguf_payload *p,size_t *bytes) {
    if(bytes) *bytes=p&&!p->closing?p->bytes:0;
    return p&&!p->closing?p->data:NULL;
}
lie_status lie_gguf_payload_tensor(const lie_gguf_payload *p,const char *name,const void **data,size_t *bytes,lie_error *e) {
    if(data) *data=NULL;
    if(bytes) *bytes=0;
    if(!p || p->closing || !p->data || !name || !data || !bytes) return fail(e,LIE_INVALID,"Invalid mapped tensor arguments");
    uint32_t lo=0,hi=p->tensor_count;
    while(lo<hi) {
        uint32_t mid=lo+(hi-lo)/2;const lie_gguf_tensor *t=p->tensors+mid;
        int order=strcmp(name,t->name);
        if(!order) {
            if(t->offset>p->bytes-p->data_offset || t->bytes>p->bytes-p->data_offset-t->offset)
                return fail(e,LIE_INVALID,"Mapped tensor exceeds original file");
            *data=(const unsigned char *)p->data+p->data_offset+t->offset;*bytes=(size_t)t->bytes;return LIE_OK;
        }
        if(order<0) hi=mid;else lo=mid+1;
    }
    return fail(e,LIE_INVALID,"Unknown original tensor: %s",name);
}

#include <sys/types.h>
#include <unistd.h>

typedef struct {
    size_t key_offset, key_bytes, value_offset, value_bytes;
    uint32_t type, array_type;
    uint64_t array_count;
} gguf_metadata;

typedef struct {
    lie_gguf_tensor_info info;
    size_t name_offset;
} gguf_tensor;

struct lie_gguf_file {
    int fd;
    struct stat initial;
    unsigned char *header;
    size_t header_length, header_capacity;
    uint32_t version, alignment;
    uint64_t file_bytes, data_offset, encoded_bytes;
    size_t tensor_count, metadata_count;
    gguf_tensor *tensors;
    gguf_metadata *metadata;
    lie_weight_file *source_file;
};

typedef struct { lie_gguf_file *file; size_t at; } cursor;

static lie_status error(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t le64(const unsigned char *p) {
    return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32;
}

static bool add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

static bool add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static bool unchanged(const lie_gguf_file *f) {
    struct stat now;
    if (!f || f->fd < 0 || fstat(f->fd, &now) != 0) return false;
    return S_ISREG(now.st_mode) && now.st_dev == f->initial.st_dev &&
           now.st_ino == f->initial.st_ino && now.st_size == f->initial.st_size &&
           now.st_mtim.tv_sec == f->initial.st_mtim.tv_sec &&
           now.st_mtim.tv_nsec == f->initial.st_mtim.tv_nsec &&
           now.st_ctim.tv_sec == f->initial.st_ctim.tv_sec &&
           now.st_ctim.tv_nsec == f->initial.st_ctim.tv_nsec;
}

static lie_status pread_exact(int fd, uint64_t offset, void *dst, size_t bytes,
                              lie_error *e) {
    unsigned char *p = dst;
    while (bytes) {
        if (offset > (uint64_t)INT64_MAX)
            return error(e, LIE_RESOURCE_LIMIT, "GGUF read offset exceeds off_t");
        size_t chunk = bytes;
        if (chunk > (size_t)SSIZE_MAX) chunk = (size_t)SSIZE_MAX;
        ssize_t got = pread(fd, p, chunk, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return error(e, LIE_BACKEND_FAILED, "Short or failed GGUF read");
        p += (size_t)got;
        bytes -= (size_t)got;
        offset += (uint64_t)got;
    }
    return LIE_OK;
}

static lie_status ensure(cursor *c, size_t need, lie_error *e) {
    lie_gguf_file *f = c->file;
    if (need > LIE_GGUF_HEADER_LIMIT || (uint64_t)need > f->file_bytes)
        return error(e, LIE_RESOURCE_LIMIT, "GGUF header exceeds its bounded extent");
    if (need > f->header_capacity) {
        size_t cap = f->header_capacity ? f->header_capacity : 4096;
        while (cap < need) {
            if (cap > LIE_GGUF_HEADER_LIMIT / 2) { cap = LIE_GGUF_HEADER_LIMIT; break; }
            cap *= 2;
        }
        if (cap < need) return error(e, LIE_RESOURCE_LIMIT, "GGUF header exceeds its bounded extent");
        unsigned char *grown = realloc(f->header, cap);
        if (!grown) return error(e, LIE_RESOURCE_LIMIT, "Cannot allocate bounded GGUF header");
        f->header = grown;
        f->header_capacity = cap;
    }
    if (need > f->header_length) {
        lie_status s = pread_exact(f->fd, f->header_length,
                                   f->header + f->header_length,
                                   need - f->header_length, e);
        if (s != LIE_OK) return s;
        f->header_length = need;
    }
    return LIE_OK;
}

static lie_status read_u32(cursor *c, uint32_t *out, lie_error *e) {
    size_t end;
    if (!add_size(c->at, 4, &end)) return error(e, LIE_RESOURCE_LIMIT, "GGUF cursor overflow");
    lie_status s = ensure(c, end, e);
    if (s != LIE_OK) return s;
    *out = le32(c->file->header + c->at);
    c->at = end;
    return LIE_OK;
}

static lie_status read_u64(cursor *c, uint64_t *out, lie_error *e) {
    size_t end;
    if (!add_size(c->at, 8, &end)) return error(e, LIE_RESOURCE_LIMIT, "GGUF cursor overflow");
    lie_status s = ensure(c, end, e);
    if (s != LIE_OK) return s;
    *out = le64(c->file->header + c->at);
    c->at = end;
    return LIE_OK;
}

static lie_status read_string(cursor *c, size_t *offset, size_t *bytes,
                              lie_error *e) {
    uint64_t length;
    lie_status s = read_u64(c, &length, e);
    if (s != LIE_OK) return s;
    if (length > LIE_GGUF_HEADER_LIMIT)
        return error(e, LIE_RESOURCE_LIMIT, "GGUF string exceeds the header limit");
    size_t end;
    if (!add_size(c->at, (size_t)length, &end))
        return error(e, LIE_RESOURCE_LIMIT, "GGUF string length overflows");
    s = ensure(c, end, e);
    if (s != LIE_OK) return s;
    *offset = c->at;
    *bytes = (size_t)length;
    c->at = end;
    return LIE_OK;
}

static size_t scalar_bytes(uint32_t type) {
    switch (type) {
        case LIE_GGUF_UINT8: case LIE_GGUF_INT8: case LIE_GGUF_BOOL: return 1;
        case LIE_GGUF_UINT16: case LIE_GGUF_INT16: return 2;
        case LIE_GGUF_UINT32: case LIE_GGUF_INT32: case LIE_GGUF_FLOAT32: return 4;
        case LIE_GGUF_UINT64: case LIE_GGUF_INT64: case LIE_GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

static lie_status skip_value(cursor *c, uint32_t type, gguf_metadata *m,
                             lie_error *e) {
    size_t n = scalar_bytes(type), end;
    if (n) {
        if (!add_size(c->at, n, &end)) return error(e, LIE_RESOURCE_LIMIT, "GGUF value offset overflows");
        lie_status s = ensure(c, end, e);
        if (s != LIE_OK) return s;
        if (type == LIE_GGUF_BOOL && c->file->header[c->at] > 1)
            return error(e, LIE_INVALID, "Invalid GGUF boolean metadata");
        m->value_offset = c->at;
        m->value_bytes = n;
        c->at = end;
        return LIE_OK;
    }
    if (type == LIE_GGUF_STRING) {
        size_t off, bytes;
        lie_status s = read_string(c, &off, &bytes, e);
        if (s != LIE_OK) return s;
        m->value_offset = off;
        m->value_bytes = bytes;
        return LIE_OK;
    }
    if (type != LIE_GGUF_ARRAY)
        return error(e, LIE_UNSUPPORTED, "Unsupported GGUF metadata value type");
    uint32_t element_type;
    uint64_t count;
    lie_status s = read_u32(c, &element_type, e);
    if (s != LIE_OK) return s;
    s = read_u64(c, &count, e);
    if (s != LIE_OK) return s;
    if (element_type == LIE_GGUF_ARRAY ||
        (!scalar_bytes(element_type) && element_type != LIE_GGUF_STRING))
        return error(e, LIE_UNSUPPORTED, "Unsupported nested or unknown GGUF array type");
    m->array_type = element_type;
    m->array_count = count;
    m->value_offset = c->at;
    if (element_type != LIE_GGUF_STRING) {
        size_t width = scalar_bytes(element_type);
        if (count > (uint64_t)(SIZE_MAX / width))
            return error(e, LIE_RESOURCE_LIMIT, "GGUF array extent overflows");
        if (!add_size(c->at, (size_t)count * width, &end))
            return error(e, LIE_RESOURCE_LIMIT, "GGUF array extent overflows");
        s = ensure(c, end, e);
        if (s != LIE_OK) return s;
        if (element_type == LIE_GGUF_BOOL) {
            for (uint64_t i = 0; i < count; ++i)
                if (c->file->header[c->at + (size_t)i] > 1)
                    return error(e, LIE_INVALID, "Invalid GGUF boolean array");
        }
        m->value_bytes = (size_t)count * width;
        c->at = end;
        return LIE_OK;
    }
    for (uint64_t i = 0; i < count; ++i) {
        size_t off, bytes;
        s = read_string(c, &off, &bytes, e);
        if (s != LIE_OK) return s;
    }
    m->value_bytes = c->at - m->value_offset;
    return LIE_OK;
}

static bool same_bytes(const unsigned char *a, size_t an,
                       const unsigned char *b, size_t bn) {
    return an == bn && (!an || memcmp(a, b, an) == 0);
}

static lie_status parse_metadata(cursor *c, lie_error *e) {
    lie_gguf_file *f = c->file;
    for (size_t i = 0; i < f->metadata_count; ++i) {
        gguf_metadata *m = &f->metadata[i];
        lie_status s = read_string(c, &m->key_offset, &m->key_bytes, e);
        if (s != LIE_OK) return s;
        if (!m->key_bytes || m->key_bytes > 65535)
            return error(e, LIE_INVALID, "Invalid GGUF metadata key length");
        for (size_t j = 0; j < i; ++j) {
            gguf_metadata *prior = &f->metadata[j];
            if (same_bytes(f->header + m->key_offset, m->key_bytes,
                           f->header + prior->key_offset, prior->key_bytes))
                return error(e, LIE_INVALID, "Duplicate GGUF metadata key");
        }
        s = read_u32(c, &m->type, e);
        if (s != LIE_OK) return s;
        s = skip_value(c, m->type, m, e);
        if (s != LIE_OK) return s;
    }
    return LIE_OK;
}

size_t lie_gguf_metadata_find(const lie_gguf_file *f, const char *key) {
    if (!f || !key) return SIZE_MAX;
    size_t bytes = strlen(key);
    for (size_t i = 0; i < f->metadata_count; ++i) {
        const gguf_metadata *m = &f->metadata[i];
        if (same_bytes(f->header + m->key_offset, m->key_bytes,
                       (const unsigned char *)key, bytes)) return i;
    }
    return SIZE_MAX;
}

static uint32_t metadata_u32_raw(const lie_gguf_file *f, size_t index,
                                 uint32_t *value) {
    const gguf_metadata *m = &f->metadata[index];
    const unsigned char *p = f->header + m->value_offset;
    if (m->type != LIE_GGUF_UINT32) return 0;
    *value = le32(p);
    return 1;
}

lie_status lie_gguf_type_geometry(uint32_t type, uint32_t *elements,
                                  uint32_t *bytes, lie_error *e) {
    if (!elements || !bytes) return error(e, LIE_INVALID, "Missing GGUF block geometry destination");
    uint32_t block = 0, size = 0;
    switch (type) {
        case LIE_GGUF_F32: block=1; size=4; break;
        case LIE_GGUF_F16: case LIE_GGUF_BF16: block=1; size=2; break;
        case LIE_GGUF_Q4_0: block=32; size=18; break;
        case LIE_GGUF_Q4_1: block=32; size=20; break;
        case LIE_GGUF_Q5_0: block=32; size=22; break;
        case LIE_GGUF_Q5_1: block=32; size=24; break;
        case LIE_GGUF_Q8_0: block=32; size=34; break;
        case LIE_GGUF_Q8_1: block=32; size=36; break;
        case LIE_GGUF_Q2_K: block=256; size=84; break;
        case LIE_GGUF_Q3_K: block=256; size=110; break;
        case LIE_GGUF_Q4_K: block=256; size=144; break;
        case LIE_GGUF_Q5_K: block=256; size=176; break;
        case LIE_GGUF_Q6_K: block=256; size=210; break;
        case LIE_GGUF_Q8_K: block=256; size=292; break;
        case LIE_GGUF_IQ2_XXS: block=256; size=66; break;
        case LIE_GGUF_IQ2_XS: block=256; size=74; break;
        case LIE_GGUF_IQ3_XXS: block=256; size=98; break;
        case LIE_GGUF_IQ1_S: block=256; size=50; break;
        case LIE_GGUF_IQ4_NL: block=32; size=18; break;
        case LIE_GGUF_IQ3_S: block=256; size=110; break;
        case LIE_GGUF_IQ2_S: block=256; size=82; break;
        case LIE_GGUF_IQ4_XS: block=256; size=136; break;
        case LIE_GGUF_I8: block=1; size=1; break;
        case LIE_GGUF_I16: block=1; size=2; break;
        case LIE_GGUF_I32: block=1; size=4; break;
        case LIE_GGUF_I64: case LIE_GGUF_F64: block=1; size=8; break;
        case LIE_GGUF_IQ1_M: block=256; size=56; break;
        case LIE_GGUF_TQ1_0: block=256; size=54; break;
        case LIE_GGUF_TQ2_0: block=256; size=66; break;
        case LIE_GGUF_MXFP4: block=32; size=17; break;
        default: return error(e, LIE_UNSUPPORTED, "Unsupported GGUF tensor encoding");
    }
    *elements = block;
    *bytes = size;
    return LIE_OK;
}

static int compare_tensor_offset(const void *a, const void *b) {
    const gguf_tensor *const *x = a, *const *y = b;
    if ((*x)->info.data_offset < (*y)->info.data_offset) return -1;
    if ((*x)->info.data_offset > (*y)->info.data_offset) return 1;
    return 0;
}

static lie_status parse_tensors(cursor *c, lie_error *e) {
    lie_gguf_file *f = c->file;
    uint64_t tensor_count, metadata_count;
    uint32_t magic, version;
    lie_status s = read_u32(c, &magic, e); if (s != LIE_OK) return s;
    s = read_u32(c, &version, e); if (s != LIE_OK) return s;
    s = read_u64(c, &tensor_count, e); if (s != LIE_OK) return s;
    s = read_u64(c, &metadata_count, e); if (s != LIE_OK) return s;
    if (magic != UINT32_C(0x46554747) || (version != 2 && version != 3))
        return error(e, LIE_UNSUPPORTED, "Unsupported GGUF magic or version");
    if (!tensor_count || tensor_count > LIE_GGUF_TENSOR_LIMIT ||
        metadata_count > LIE_GGUF_METADATA_LIMIT ||
        tensor_count > SIZE_MAX / sizeof(*f->tensors) ||
        metadata_count > SIZE_MAX / sizeof(*f->metadata))
        return error(e, LIE_RESOURCE_LIMIT, "GGUF descriptor count exceeds limits");
    f->version = version;
    f->tensor_count = (size_t)tensor_count;
    f->metadata_count = (size_t)metadata_count;
    f->metadata = calloc(f->metadata_count ? f->metadata_count : 1, sizeof(*f->metadata));
    f->tensors = calloc(f->tensor_count, sizeof(*f->tensors));
    if (!f->metadata || !f->tensors)
        return error(e, LIE_RESOURCE_LIMIT, "Cannot allocate bounded GGUF descriptors");
    s = parse_metadata(c, e); if (s != LIE_OK) return s;
    f->alignment = 32;
    size_t align_index = lie_gguf_metadata_find(f, "general.alignment");
    if (align_index != SIZE_MAX) {
        uint32_t alignment;
        if (!metadata_u32_raw(f, align_index, &alignment) || alignment < 8 ||
            alignment % 8)
            return error(e, LIE_INVALID, "Invalid GGUF data alignment metadata");
        f->alignment = alignment;
    }
    for (size_t i = 0; i < f->tensor_count; ++i) {
        gguf_tensor *t = &f->tensors[i];
        size_t name_bytes;
        s = read_string(c, &t->name_offset, &name_bytes, e); if (s != LIE_OK) return s;
        if (!name_bytes || name_bytes > 64)
            return error(e, LIE_INVALID, "Invalid GGUF tensor name length");
        t->info.name_bytes = name_bytes;
        s = read_u32(c, &t->info.rank, e); if (s != LIE_OK) return s;
        if (!t->info.rank || t->info.rank > LIE_GGUF_RANK_LIMIT)
            return error(e, LIE_UNSUPPORTED, "Unsupported GGUF tensor rank");
        uint64_t elements = 1;
        for (uint32_t d = 0; d < t->info.rank; ++d) {
            s = read_u64(c, &t->info.dimensions[d], e); if (s != LIE_OK) return s;
            if (!t->info.dimensions[d] ||
                t->info.dimensions[d] > UINT64_MAX / elements)
                return error(e, LIE_INVALID, "Invalid GGUF tensor dimensions");
            elements *= t->info.dimensions[d];
        }
        s = read_u32(c, &t->info.type, e); if (s != LIE_OK) return s;
        uint32_t block, block_bytes;
        s = lie_gguf_type_geometry(t->info.type, &block, &block_bytes, e);
        if (s != LIE_OK) return s;
        if (t->info.dimensions[0] % block || elements % block)
            return error(e, LIE_INVALID, "GGUF tensor shape is not block aligned");
        uint64_t blocks = elements / block;
        if (blocks > UINT64_MAX / block_bytes)
            return error(e, LIE_RESOURCE_LIMIT, "GGUF tensor encoding size overflows");
        uint64_t encoded = blocks * block_bytes;
        uint64_t relative;
        s = read_u64(c, &relative, e); if (s != LIE_OK) return s;
        if (relative % f->alignment || !add_u64(relative, encoded, &relative))
            return error(e, LIE_INVALID, "Invalid GGUF tensor offset or extent");
        /* Reconstruct the encoded start after the checked end calculation. */
        t->info.data_offset = relative - encoded;
        t->info.data_bytes = encoded;
        for (size_t j = 0; j < i; ++j) {
            gguf_tensor *prior = &f->tensors[j];
            if (same_bytes(f->header + t->name_offset, name_bytes,
                           f->header + prior->name_offset, prior->info.name_bytes))
                return error(e, LIE_INVALID, "Duplicate GGUF tensor name");
        }
    }
    uint64_t aligned = c->at;
    uint64_t rem = aligned % f->alignment;
    if (rem && !add_u64(aligned, f->alignment - rem, &aligned))
        return error(e, LIE_RESOURCE_LIMIT, "GGUF tensor data offset overflows");
    if (aligned > LIE_GGUF_HEADER_LIMIT)
        return error(e, LIE_RESOURCE_LIMIT, "GGUF header offset exceeds its bounded extent");
    s = ensure(c, (size_t)aligned, e); if (s != LIE_OK) return s;
    f->data_offset = aligned;
    uint64_t payload = 0;
    gguf_tensor **order = calloc(f->tensor_count, sizeof(*order));
    if (!order) return error(e, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF overlap plan");
    for (size_t i = 0; i < f->tensor_count; ++i) {
        gguf_tensor *t = &f->tensors[i];
        uint64_t absolute, end;
        if (!add_u64(f->data_offset, t->info.data_offset, &absolute) ||
            !add_u64(absolute, t->info.data_bytes, &end) || end > f->file_bytes ||
            !add_u64(payload, t->info.data_bytes, &payload)) {
            free(order);
            return error(e, LIE_INVALID, "GGUF tensor exceeds its pinned file extent");
        }
        t->info.data_offset = absolute;
        t->info.name = (const char *)(f->header + t->name_offset);
        order[i] = t;
    }
    qsort(order, f->tensor_count, sizeof(*order), compare_tensor_offset);
    uint64_t previous_end = f->data_offset;
    for (size_t i = 0; i < f->tensor_count; ++i) {
        gguf_tensor *t = order[i];
        uint64_t end = t->info.data_offset + t->info.data_bytes;
        if (t->info.data_offset < previous_end) {
            free(order);
            return error(e, LIE_INVALID, "Overlapping GGUF tensor payloads");
        }
        previous_end = end;
    }
    free(order);
    f->encoded_bytes = payload;
    f->header_length = (size_t)f->data_offset;
    return LIE_OK;
}

static void destroy(lie_gguf_file *f) {
    if (!f) return;
    lie_weight_close(&f->source_file);
    if (f->fd >= 0) close(f->fd);
    free(f->metadata);
    free(f->tensors);
    free(f->header);
    free(f);
}

lie_status lie_gguf_open(const char *path, lie_gguf_file **out, lie_error *e) {
    if (!path || !path[0] || !out || *out)
        return error(e, LIE_INVALID, "Invalid GGUF open arguments");
    lie_gguf_file *f = calloc(1, sizeof(*f));
    if (!f) return error(e, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF reader");
    f->fd = -1;
    f->fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (f->fd < 0) { destroy(f); return error(e, LIE_BACKEND_FAILED, "Cannot open GGUF file"); }
    if (fstat(f->fd, &f->initial) != 0 || !S_ISREG(f->initial.st_mode) ||
        f->initial.st_size <= 0) {
        destroy(f); return error(e, LIE_INVALID, "GGUF input is not a positive regular file");
    }
    f->file_bytes = (uint64_t)f->initial.st_size;
    cursor c = {.file=f,.at=0};
    lie_status s = parse_tensors(&c, e);
    if (s != LIE_OK) { destroy(f); return s; }
    s = lie_weight_file_reference_fd(f->fd, &f->source_file, e);
    if (s != LIE_OK) { destroy(f); return s; }
    if (!unchanged(f)) { destroy(f); return error(e, LIE_BACKEND_FAILED, "GGUF file changed while opening"); }
    *out = f;
    return LIE_OK;
}

void lie_gguf_close(lie_gguf_file **out) {
    if (!out || !*out) return;
    lie_gguf_file *f = *out;
    destroy(f);
    *out = NULL;
}

lie_status lie_gguf_file_check(const lie_gguf_file *f, lie_error *e) {
    if (!f || f->fd < 0) return error(e, LIE_INVALID, "Missing GGUF file");
    return unchanged(f) ? LIE_OK : error(e, LIE_BACKEND_FAILED, "Pinned GGUF file changed");
}
int lie_gguf_file_fd(const lie_gguf_file *f) { return f ? f->fd : -1; }

lie_status lie_gguf_file_stats(const lie_gguf_file *f, lie_gguf_stats *out, lie_error *e) {
    if (!f || !out) return error(e, LIE_INVALID, "Missing GGUF statistics destination");
    lie_status s = lie_gguf_file_check(f, e); if (s != LIE_OK) return s;
    lie_gguf_stats stats = {.version=f->version,.alignment=f->alignment,
        .file_bytes=f->file_bytes,.header_bytes=f->data_offset,
        .tensor_count=f->tensor_count,.metadata_count=f->metadata_count,
        .encoded_tensor_bytes=f->encoded_bytes};
    *out = stats;
    return LIE_OK;
}

size_t lie_gguf_tensor_count(const lie_gguf_file *f) { return f ? f->tensor_count : 0; }

const lie_gguf_tensor_info *lie_gguf_file_tensor_at(const lie_gguf_file *f, size_t i) {
    return f && i < f->tensor_count ? &f->tensors[i].info : NULL;
}

size_t lie_gguf_file_tensor_find(const lie_gguf_file *f, const char *name) {
    if (!f || !name) return SIZE_MAX;
    /* Tensor info names borrow length-delimited bytes from the GGUF header,
     * so recognize the catalogue pointer before attempting strlen(). */
    for (size_t i = 0; i < f->tensor_count; ++i)
        if (f->tensors[i].info.name == name) return i;
    size_t n = strlen(name);
    for (size_t i = 0; i < f->tensor_count; ++i)
        if (same_bytes((const unsigned char *)f->tensors[i].info.name,
                       f->tensors[i].info.name_bytes,
                       (const unsigned char *)name, n)) return i;
    return SIZE_MAX;
}

lie_status lie_gguf_tensor_read(const lie_gguf_file *f, size_t i, uint64_t offset,
                                void *out, size_t bytes, lie_error *e) {
    if (!f || i >= f->tensor_count || (!out && bytes))
        return error(e, LIE_INVALID, "Invalid GGUF tensor read arguments");
    const lie_gguf_tensor_info *t = &f->tensors[i].info;
    if (offset > t->data_bytes || bytes > t->data_bytes - offset)
        return error(e, LIE_INVALID, "GGUF tensor read exceeds encoded tensor extent");
    lie_status s = lie_gguf_file_check(f, e); if (s != LIE_OK) return s;
    uint64_t absolute;
    if (!add_u64(t->data_offset, offset, &absolute))
        return error(e, LIE_RESOURCE_LIMIT, "GGUF tensor read offset overflows");
    s = pread_exact(f->fd, absolute, out, bytes, e);
    if (s != LIE_OK) return s;
    return lie_gguf_file_check(f, e);
}

lie_status lie_gguf_tensor_weight_source(const lie_gguf_file *f,size_t i,
    uint64_t offset,uint64_t bytes,lie_weight_source *out,lie_error *e) {
    if(!f || i>=f->tensor_count || !out)
        return error(e,LIE_INVALID,"Invalid GGUF tensor source destination or index");
    const lie_gguf_tensor_info *t=&f->tensors[i].info;
    if(offset>t->data_bytes || bytes>t->data_bytes-offset ||
       t->data_offset>UINT64_MAX-offset)
        return error(e,LIE_INVALID,"GGUF tensor source range exceeds its encoded extent");
    lie_status s=lie_gguf_file_check(f,e);if(s!=LIE_OK)return s;
    return lie_weight_source_range(f->source_file,t->data_offset+offset,bytes,out,e);
}

size_t lie_gguf_metadata_count(const lie_gguf_file *f) { return f ? f->metadata_count : 0; }

lie_status lie_gguf_metadata_type(const lie_gguf_file *f, size_t i,
                                  uint32_t *type, uint32_t *array_type,
                                  uint64_t *count, lie_error *e) {
    if (!f || i >= f->metadata_count || !type)
        return error(e, LIE_INVALID, "Invalid GGUF metadata index");
    const gguf_metadata *m = &f->metadata[i];
    *type = m->type;
    if (array_type) *array_type = m->array_type;
    if (count) *count = m->array_count;
    return LIE_OK;
}

static lie_status metadata_by_key(const lie_gguf_file *f, const char *key,
                                  const gguf_metadata **out, lie_error *e) {
    size_t i = lie_gguf_metadata_find(f, key);
    if (i == SIZE_MAX) return error(e, LIE_INVALID, "Required GGUF metadata key is absent");
    *out = &f->metadata[i];
    return LIE_OK;
}

static bool unsigned_integer(const lie_gguf_file *f, uint32_t type,
                            size_t offset, uint64_t *out) {
    const unsigned char *p = f->header + offset;
    switch (type) {
        case LIE_GGUF_UINT8: *out=p[0]; return true;
        case LIE_GGUF_UINT16: *out=(uint64_t)p[0] | (uint64_t)p[1] << 8; return true;
        case LIE_GGUF_UINT32: *out=le32(p); return true;
        case LIE_GGUF_UINT64: *out=le64(p); return true;
        case LIE_GGUF_INT8: if ((int8_t)p[0] < 0) return false; *out=p[0]; return true;
        case LIE_GGUF_INT16: { int16_t v=(int16_t)((uint16_t)p[0] | (uint16_t)p[1]<<8); if(v<0)return false; *out=(uint64_t)v; return true; }
        case LIE_GGUF_INT32: { int32_t v=(int32_t)le32(p); if(v<0)return false; *out=(uint64_t)v; return true; }
        case LIE_GGUF_INT64: { int64_t v=(int64_t)le64(p); if(v<0)return false; *out=(uint64_t)v; return true; }
        default: return false;
    }
}

lie_status lie_gguf_metadata_u64(const lie_gguf_file *f, const char *key,
                                 uint64_t *out, lie_error *e) {
    if (!f || !key || !out) return error(e, LIE_INVALID, "Invalid GGUF integer destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    uint64_t value;
    if (m->type == LIE_GGUF_BOOL || m->type == LIE_GGUF_STRING || m->type == LIE_GGUF_ARRAY ||
        !unsigned_integer(f, m->type, m->value_offset, &value))
        return error(e, LIE_INVALID, "GGUF metadata value is not an unsigned integer");
    *out = value;
    return LIE_OK;
}

lie_status lie_gguf_metadata_f64(const lie_gguf_file *f, const char *key,
                                 double *out, lie_error *e) {
    if (!f || !key || !out) return error(e, LIE_INVALID, "Invalid GGUF number destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    const unsigned char *p = f->header + m->value_offset;
    double value;
    if (m->type == LIE_GGUF_FLOAT32) { uint32_t bits=le32(p); float x; memcpy(&x,&bits,sizeof(x)); value=x; }
    else if (m->type == LIE_GGUF_FLOAT64) { uint64_t bits=le64(p); memcpy(&value,&bits,sizeof(value)); }
    else return error(e, LIE_INVALID, "GGUF metadata value is not floating point");
    if (!isfinite(value)) return error(e, LIE_INVALID, "Non-finite GGUF metadata number");
    *out = value;
    return LIE_OK;
}

lie_status lie_gguf_metadata_bool(const lie_gguf_file *f, const char *key,
                                  uint32_t *out, lie_error *e) {
    if (!f || !key || !out) return error(e, LIE_INVALID, "Invalid GGUF boolean destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    if (m->type != LIE_GGUF_BOOL) return error(e, LIE_INVALID, "GGUF metadata value is not boolean");
    *out = f->header[m->value_offset];
    return LIE_OK;
}

lie_status lie_gguf_metadata_string(const lie_gguf_file *f, const char *key,
                                    const char **value, size_t *bytes,
                                    lie_error *e) {
    if (!f || !key || !value || !bytes)
        return error(e, LIE_INVALID, "Invalid GGUF string destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    if (m->type != LIE_GGUF_STRING)
        return error(e, LIE_INVALID, "GGUF metadata value is not a string");
    *value = (const char *)(f->header + m->value_offset);
    *bytes = m->value_bytes;
    return LIE_OK;
}

static bool array_u32_compatible(uint32_t type) {
    return type == LIE_GGUF_UINT8 || type == LIE_GGUF_UINT16 ||
           type == LIE_GGUF_UINT32 || type == LIE_GGUF_UINT64 ||
           type == LIE_GGUF_INT8 || type == LIE_GGUF_INT16 ||
           type == LIE_GGUF_INT32 || type == LIE_GGUF_INT64;
}

lie_status lie_gguf_metadata_array_u32(const lie_gguf_file *f, const char *key,
                                        uint32_t *out, size_t capacity,
                                        size_t *count, lie_error *e) {
    if (!f || !key || !count) return error(e, LIE_INVALID, "Invalid GGUF array destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    if (m->type != LIE_GGUF_ARRAY || !array_u32_compatible(m->array_type) ||
        m->array_count > LIE_GGUF_HEADER_LIMIT)
        return error(e, LIE_INVALID, "GGUF metadata is not an integer array");
    size_t n = (size_t)m->array_count;
    *count = n;
    if (n > capacity || (n && !out)) return error(e, LIE_BUFFER_SMALL, "GGUF integer array destination is too small");
    size_t width = scalar_bytes(m->array_type);
    for (size_t i = 0; i < n; ++i) {
        uint64_t value;
        if (!unsigned_integer(f, m->array_type, m->value_offset + i * width, &value) || value > UINT32_MAX)
            return error(e, LIE_INVALID, "GGUF integer array contains a negative or oversized value");
    }
    for (size_t i = 0; i < n; ++i) {
        uint64_t value;
        (void)unsigned_integer(f, m->array_type, m->value_offset + i * width, &value);
        out[i] = (uint32_t)value;
    }
    return LIE_OK;
}

static bool array_u64_compatible(uint32_t type) {
    return array_u32_compatible(type) || type == LIE_GGUF_UINT64 ||
           type == LIE_GGUF_INT64;
}

lie_status lie_gguf_metadata_array_u64(const lie_gguf_file *f, const char *key,
                                        uint64_t *out, size_t capacity,
                                        size_t *count, lie_error *e) {
    if (!f || !key || !count) return error(e, LIE_INVALID, "Invalid GGUF array destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    if (m->type != LIE_GGUF_ARRAY || !array_u64_compatible(m->array_type) ||
        m->array_count > LIE_GGUF_HEADER_LIMIT)
        return error(e, LIE_INVALID, "GGUF metadata is not an integer array");
    size_t n = (size_t)m->array_count;
    *count = n;
    if (n > capacity || (n && !out))
        return error(e, LIE_BUFFER_SMALL, "GGUF integer array destination is too small");
    size_t width = scalar_bytes(m->array_type);
    for (size_t i = 0; i < n; ++i) {
        uint64_t value;
        if (!unsigned_integer(f, m->array_type, m->value_offset + i * width, &value))
            return error(e, LIE_INVALID, "GGUF integer array contains a negative value");
    }
    for (size_t i = 0; i < n; ++i)
        (void)unsigned_integer(f, m->array_type, m->value_offset + i * width, &out[i]);
    return LIE_OK;
}

lie_status lie_gguf_metadata_array_string(const lie_gguf_file *f, const char *key,
                                          size_t element, const char **value,
                                          size_t *bytes, lie_error *e) {
    if (!f || !key || !value || !bytes)
        return error(e, LIE_INVALID, "Invalid GGUF string-array destination");
    const gguf_metadata *m;
    lie_status s = metadata_by_key(f, key, &m, e); if (s != LIE_OK) return s;
    if (m->type != LIE_GGUF_ARRAY || m->array_type != LIE_GGUF_STRING || element >= m->array_count)
        return error(e, LIE_INVALID, "GGUF metadata is not the requested string array");
    size_t at = m->value_offset;
    for (size_t i = 0; i <= element; ++i) {
        uint64_t n = le64(f->header + at);
        at += 8;
        if (n > LIE_GGUF_HEADER_LIMIT || at > f->header_length ||
            (size_t)n > f->header_length - at)
            return error(e, LIE_INVALID, "Corrupt GGUF string-array extent");
        if (i == element) { *value=(const char *)(f->header + at); *bytes=(size_t)n; return LIE_OK; }
        at += (size_t)n;
    }
    return error(e, LIE_INVALID, "GGUF string-array element is unavailable");
}

lie_status lie_gguf_metadata_array_strings(const lie_gguf_file *f,const char *key,
    lie_gguf_string *out,size_t capacity,size_t *required,lie_error *e) {
    if(!f||!key||!required||(!out&&capacity))
        return error(e,LIE_INVALID,"Invalid GGUF string-array view destination");
    const gguf_metadata *m;
    lie_status s=metadata_by_key(f,key,&m,e);if(s!=LIE_OK)return s;
    if(m->type!=LIE_GGUF_ARRAY||m->array_type!=LIE_GGUF_STRING||m->array_count>SIZE_MAX)
        return error(e,LIE_INVALID,"GGUF metadata is not a string array");
    if(capacity<m->array_count){*required=(size_t)m->array_count;return LIE_BUFFER_SMALL;}
    size_t at=m->value_offset;
    for(size_t i=0;i<(size_t)m->array_count;++i) {
        if(at>f->header_length||f->header_length-at<8u)
            return error(e,LIE_INVALID,"Corrupt GGUF string-array header");
        const uint64_t n=le64(f->header+at);at+=8u;
        if(n>f->header_length-at)return error(e,LIE_INVALID,"Corrupt GGUF string-array value");
        out[i]=(lie_gguf_string){(const char *)f->header+at,(size_t)n};at+=(size_t)n;
    }
    *required=(size_t)m->array_count;return LIE_OK;
}
