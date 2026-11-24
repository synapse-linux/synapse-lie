/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "hc_ffn_fp64.h"
#include <math.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { COUNT=16*(4*320+6*2560+24) };
typedef struct { const char *name; size_t size; void *data; } file;
static file inputs[]={
 {"ffn-down-weights.f16",6553600,NULL},{"ffn-down-input-last16.f16",327680,NULL},
 {"ffn-down-last16.f32",20480,NULL},{"ffn-up-weights.f16",6553600,NULL},
 {"ffn-low-last16.f16",10240,NULL},{"ffn-normal-last16.f32",655360,NULL},
 {"ffn-inject-weights.f32",163840,NULL},{"ffn-mixed-last16.f32",163840,NULL},
 {"ffn-mixed-last16.q8tile",46080,NULL}};
static bool same_stat(const struct stat *a, const struct stat *b) {
    return a->st_dev==b->st_dev && a->st_ino==b->st_ino && a->st_size==b->st_size &&
        a->st_mtim.tv_sec==b->st_mtim.tv_sec && a->st_mtim.tv_nsec==b->st_mtim.tv_nsec &&
        a->st_ctim.tv_sec==b->st_ctim.tv_sec && a->st_ctim.tv_nsec==b->st_ctim.tv_nsec;
}
static bool private_stat(const struct stat *s, bool directory) {
    return s->st_uid==geteuid() && !(s->st_mode&0077) &&
        (directory ? S_ISDIR(s->st_mode) : S_ISREG(s->st_mode) && s->st_nlink==1);
}
static bool read_inputs(const char *path) {
    int dir=open(path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    struct stat ds;
    bool ok=dir>=0 && fstat(dir,&ds)==0 && private_stat(&ds,true);
    for (size_t i=0; ok && i<sizeof(inputs)/sizeof(*inputs); ++i) {
        file *f=&inputs[i]; struct stat before,after;
        int fd=openat(dir,f->name,O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
        ok=fd>=0 && fstat(fd,&before)==0 && private_stat(&before,false) &&
            before.st_size==(off_t)f->size && (f->data=malloc(f->size))!=NULL;
        size_t done=0;
        while (ok && done<f->size) {
            ssize_t n=read(fd,(char *)f->data+done,f->size-done);
            if (n<0 && errno==EINTR) continue;
            ok=n>0; if (ok) done+=(size_t)n;
        }
        if (ok) ok=fstat(fd,&after)==0 && same_stat(&before,&after);
        if (fd>=0 && close(fd)!=0) ok=false;
    }
    if (dir>=0 && close(dir)!=0) ok=false;
    if (!ok) return false;
    for(unsigned i=0;i<9;++i){
        if(i==0||i==1||i==3||i==4){
            const uint16_t *v=inputs[i].data;
            for(size_t j=0;j<inputs[i].size/2;++j)if((v[j]&0x7c00u)==0x7c00u)return false;
        }else if(i!=8){
            const float *v=inputs[i].data;
            for(size_t j=0;j<inputs[i].size/4;++j)if(!isfinite(v[j]))return false;
        }else for(unsigned b=0;b<80;++b)for(unsigned t=0;t<16;++t){
            float scale;memcpy(&scale,(char *)inputs[i].data+b*576+512+t*4,4);
            if(!isfinite(scale)||scale<0)return false;
        }
    }
    return true;
}
static bool write_file(int dir, const char *name, const void *data, size_t bytes) {
    int fd=openat(dir,name,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if (fd<0) return false;
    bool ok=true; size_t done=0;
    while (ok && done<bytes) {
        ssize_t n=write(fd,(const char *)data+done,bytes-done);
        if (n<0 && errno==EINTR) continue;
        ok=n>0; if (ok) done+=(size_t)n;
    }
    if (ok) ok=fsync(fd)==0;
    if (close(fd)!=0) ok=false;
    return ok;
}
static void free_inputs(void) {for(size_t i=0;i<sizeof(inputs)/sizeof(*inputs);++i)free(inputs[i].data);}
int main(int argc,char **argv) {
    umask(0077);
    if(argc==2&&!strcmp(argv[1],"--build-info")) {
        puts("{\"schema\":1,\"tool\":\"hc-ffn-fp64-reference\",\"CPU_forward\":false,\"shared_numerical_production_operations\":false,\"quality_claim\":false}");return 0;
    }
    if(argc==2&&!strcmp(argv[1],"--self-test")) {
        bool ok=lie_qual_ffn_fp64_fixture();puts(ok?"GPU synthetic HC FFN PASS":"GPU synthetic HC FFN FAIL");return ok?0:1;
    }
    bool only=argc==3&&!strcmp(argv[1],"--input-only");
    bool qualify=argc==4&&!strcmp(argv[1],"--qualify");
    if(!only&&!qualify) {fputs("Usage: hc-ffn-fp64-reference --build-info | --self-test | --input-only DIR | --qualify INPUT OUTPUT\n",stderr);return 2;}
#ifdef LIE_QUAL_FFN_HOST_FIXTURE
    fputs("HOST fixture refuses original operands; NOT INFERENCE\n",stderr);return 2;
#endif
    if(!read_inputs(argv[2])) {free_inputs();fputs("Captured HC FFN input contract failed\n",stderr);return 1;}
    if(only) {free_inputs();puts("Captured representations PASS; GPU not used");return 0;}
    if(!lie_qual_ffn_fp64_fixture()) {fputs("GPU synthetic gate failed\n",stderr);_Exit(1);}
    if(mkdir(argv[3],0700)) {free_inputs();fputs("New private output directory required\n",stderr);return 1;}
    int dir=open(argv[3],O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);struct stat ds;
    if(dir<0||fstat(dir,&ds)||!private_stat(&ds,true))_Exit(1);
    double *out=malloc(COUNT*8);const void *borrowed[9];
    for(unsigned i=0;i<9;++i)borrowed[i]=inputs[i].data;
    if(!out)_Exit(1);
    if(!lie_qual_ffn_fp64(borrowed,16,2560,320,out)||
        !write_file(dir,"ffn-reference.f64",out,COUNT*8)){
        fputs("GPU HC FFN arithmetic or artifact failure; no fallback\n",stderr);_Exit(1);
    }
    static const char note[]="{\"schema\":1,\"GPU_synthetic_gate\":true,\"hidden\":2560,\"streams\":4,\"rows\":16,\"rank\":320,\"CPU_forward\":false,\"quality_claim\":false}\n";
    if(!write_file(dir,"arithmetic.json",note,sizeof(note)-1)||close(dir))_Exit(1);
    free(out);free_inputs();puts("GPU HC FFN capture complete; numerical review required");return 0;
}
