/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/file_mapping.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
struct lie_file_mapping {
    void *data;
    size_t bytes;
    int fd;
    bool closing,busy,mapped;
};
static lie_status fail(lie_error *e,lie_status s,const char *operation) {
    if(e)snprintf(e->message,sizeof(e->message),"%s: %s",operation,strerror(errno));
    return s;
}
static lie_status create(lie_file_mapping **out,lie_error *e) {
    if(!out||*out){errno=EINVAL;return fail(e,LIE_INVALID,"Invalid file mapping output");}
    lie_file_mapping *p=calloc(1,sizeof(*p));
    if(!p){errno=ENOMEM;return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate file mapping owner");}
    p->fd=-1;*out=p;return LIE_OK;
}
lie_status lie_file_mapping_open(const char *path,int flags,lie_file_mapping **out,lie_error *e) {
    if(!path||(flags&O_ACCMODE)!=O_RDONLY||(flags&(O_CREAT|O_TRUNC|O_APPEND))) {
        errno=EINVAL;return fail(e,LIE_INVALID,"Invalid read-only mapping open");
    }
    lie_status s=create(out,e);if(s!=LIE_OK)return s;
    (*out)->fd=open(path,flags);
    return (*out)->fd<0?fail(e,LIE_INVALID,"Cannot open read-only mapping source"):LIE_OK;
}
lie_status lie_file_mapping_duplicate(int descriptor,lie_file_mapping **out,lie_error *e) {
    if(descriptor<0){errno=EBADF;return fail(e,LIE_INVALID,"Invalid mapping source descriptor");}
    lie_status s=create(out,e);if(s!=LIE_OK)return s;
    (*out)->fd=fcntl(descriptor,F_DUPFD_CLOEXEC,0);
    return (*out)->fd<0?fail(e,LIE_RESOURCE_LIMIT,"Cannot duplicate mapping descriptor"):LIE_OK;
}
lie_status lie_file_mapping_map(lie_file_mapping *p,size_t bytes,bool sequential,lie_error *e) {
    if(!p||p->closing||p->busy||p->fd<0||p->mapped||!bytes) {
        errno=EINVAL;return fail(e,LIE_INVALID,"Invalid read-only mapping request");
    }
    p->busy=true;
    void *data=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,p->fd,0);
    if(data==MAP_FAILED){p->busy=false;return fail(e,LIE_RESOURCE_LIMIT,"Cannot map read-only source");}
    p->data=data;p->bytes=bytes;p->mapped=true;
    if(sequential)(void)madvise(data,bytes,MADV_SEQUENTIAL);
    p->busy=false;return LIE_OK;
}
int lie_file_mapping_descriptor(const lie_file_mapping *p) {return p&&!p->closing?p->fd:-1;}
const void *lie_file_mapping_data(const lie_file_mapping *p,size_t *bytes) {
    if(bytes)*bytes=p&&!p->closing?p->bytes:0;
    return p&&!p->closing?p->data:NULL;
}
lie_status lie_file_mapping_close(lie_file_mapping **out,lie_error *e) {
    if(!out||!*out)return LIE_OK;
    lie_file_mapping *p=*out;
    if(p->busy){errno=EBUSY;return fail(e,LIE_INVALID,"File mapping callback reentry");}
    p->closing=p->busy=true;
    if(p->mapped) {
        if(munmap(p->data,p->bytes)) {p->busy=false;return fail(e,LIE_BACKEND_FAILED,"Cannot retire read-only mapping");}
        p->data=NULL;p->bytes=0;p->mapped=false;
    }
    if(p->fd>=0) {
        int fd=p->fd;p->fd=-1;
        if(close(fd)) {p->busy=false;return fail(e,LIE_BACKEND_FAILED,"Cannot retire mapping descriptor");}
    }
    free(p);*out=NULL;return LIE_OK;
}

size_t lie_file_mapping_owned_bytes(const lie_file_mapping *p){return p?sizeof(*p):0;}
