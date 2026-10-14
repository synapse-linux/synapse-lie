/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "lie/gguf.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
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
    uint64_t block = 1, width;
    switch (t->type) {
    case 0: width = 4; break;
    case 1: case 30: width = 2; break;
    case 8: block = 32; width = 34; break;
    case 10: block = 256; width = 84; break;
    case 12: block = 256; width = 144; break;
    case 16: block = 256; width = 66; break;
    default: return 0;
    }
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
void lie_gguf_catalog_close(lie_gguf_catalog **p) {
    if (!p || !*p) return;
    lie_gguf_catalog *c = *p;
    *p = NULL;
    if (c->fd >= 0) close(c->fd);
    free(c->tensors);
    free(c->meta);
    free(c->header);
    free(c);
}
static int same_stat(const struct stat *a, const struct stat *b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
        a->st_mtim.tv_sec == b->st_mtim.tv_sec && a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
        a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec &&
        a->st_atim.tv_sec == b->st_atim.tv_sec && a->st_atim.tv_nsec == b->st_atim.tv_nsec;
}
lie_status lie_gguf_catalog_check_identity(const lie_gguf_catalog *c, lie_error *error) {
    if (!c || c->fd < 0) return fail(error, LIE_UNSUPPORTED, "Catalog has no file identity");
    struct stat now;
    if (fstat(c->fd, &now) || !same_stat(&c->identity, &now))
        return fail(error, LIE_INVALID, "GGUF file identity changed");
    return LIE_OK;
}
lie_status lie_gguf_catalog_open(const char *path, lie_gguf_catalog **out, lie_error *error) {
    if (!out) return fail(error, LIE_INVALID, "Missing GGUF output");
    *out = NULL;
    if (!path) return fail(error, LIE_INVALID, "Missing GGUF path");
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NOATIME | O_NONBLOCK);
    if (fd < 0) return fail(error, LIE_INVALID, "Cannot open GGUF read-only: %s", strerror(errno));
    struct stat identity;
    if (fstat(fd, &identity) || !S_ISREG(identity.st_mode) || identity.st_size < 24) {
        close(fd);
        return fail(error, LIE_INVALID, "Expected a regular GGUF file");
    }
    lie_gguf_catalog *c = calloc(1, sizeof(*c));
    if (!c) { close(fd); return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF catalog"); }
    c->fd = fd;
    c->identity = identity;
    c->info.file_bytes = (uint64_t)identity.st_size;
    reader r = {.catalog=c, .error=error};
    lie_status status = parse(&r);
    if (status == LIE_OK) status = lie_gguf_catalog_check_identity(c, error);
    if (status != LIE_OK) lie_gguf_catalog_close(&c);
    *out = c;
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
    void *data;
    size_t bytes;
    uint64_t data_offset;
    lie_gguf_tensor *tensors;
    uint32_t tensor_count;
    int fd;
    struct stat identity;
};
void lie_gguf_payload_close(lie_gguf_payload **ptr) {
    if (!ptr || !*ptr) return;
    lie_gguf_payload *p=*ptr; *ptr=NULL;
    if (p->data && p->data!=MAP_FAILED) munmap(p->data,p->bytes);
    if (p->fd>=0) close(p->fd);
    free(p->tensors); free(p);
}
lie_status lie_gguf_payload_check_identity(const lie_gguf_payload *p,lie_error *e) {
    if (!p || p->fd<0) return fail(e,LIE_INVALID,"Missing GGUF weight mapping");
    struct stat now;
    if (fstat(p->fd,&now) || !same_stat(&p->identity,&now)) return fail(e,LIE_INVALID,"GGUF mapped file identity changed");
    return LIE_OK;
}
lie_status lie_gguf_payload_open(const lie_gguf_catalog *c,lie_gguf_payload **out,lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing GGUF mapping output");
    *out=NULL;
    if (!c || c->fd<0) return fail(e,LIE_UNSUPPORTED,"Only file catalogs can map weights");
    lie_status s=lie_gguf_catalog_check_identity(c,e); if(s!=LIE_OK) return s;
    if(c->info.file_bytes>SIZE_MAX) return fail(e,LIE_RESOURCE_LIMIT,"GGUF mapping exceeds address space");
    lie_gguf_payload *p=calloc(1,sizeof(*p));
    if (!p) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GGUF mapping");
    p->fd=-1;p->bytes=(size_t)c->info.file_bytes;p->identity=c->identity;
    p->data_offset=c->info.data_offset;p->tensor_count=c->info.tensor_count;
    p->tensors=malloc((size_t)p->tensor_count*sizeof(*p->tensors));
    if(!p->tensors) { lie_gguf_payload_close(&p); return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate mapped tensor index"); }
    memcpy(p->tensors,c->tensors,(size_t)p->tensor_count*sizeof(*p->tensors));
    p->fd=fcntl(c->fd,F_DUPFD_CLOEXEC,0);
    if(p->fd<0) { lie_gguf_payload_close(&p); return fail(e,LIE_RESOURCE_LIMIT,"Cannot duplicate read-only GGUF descriptor"); }
    p->data=mmap(NULL,p->bytes,PROT_READ,MAP_PRIVATE,p->fd,0);
    if(p->data==MAP_FAILED) { lie_gguf_payload_close(&p); return fail(e,LIE_RESOURCE_LIMIT,"Cannot map original GGUF weights"); }
    s=lie_gguf_payload_check_identity(p,e);
    if(s!=LIE_OK) lie_gguf_payload_close(&p);
    *out=p;return s;
}
const void *lie_gguf_payload_data(const lie_gguf_payload *p,size_t *bytes) {
    if(bytes) *bytes=p?p->bytes:0;
    return p?p->data:NULL;
}
lie_status lie_gguf_payload_tensor(const lie_gguf_payload *p,const char *name,const void **data,size_t *bytes,lie_error *e) {
    if(data) *data=NULL;
    if(bytes) *bytes=0;
    if(!p || !name || !data || !bytes) return fail(e,LIE_INVALID,"Invalid mapped tensor arguments");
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
