/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "ssm_fp64_oracle.h"
#include "ssm_fp64_format.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { M=16384, K=2560, N=4, C=10240 };
typedef struct { const char *name; size_t size; void *data; } file;
static file inputs[]={
    {"ssm-weights.q8_0",(size_t)M*K/32*34,NULL},
    {"ssm-input-last4.f16",N*K*2,NULL},
    {"ssm-input-last4.f32",N*K*4,NULL},
    {"ssm-conv-weights.f32",C*4*4,NULL},
    {"ssm-raw-last3.f32",3*M*4,NULL},
    {"ssm-convolved-last.f32",C*4,NULL}};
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
    for (size_t i=2; i<sizeof(inputs)/sizeof(*inputs); ++i) {
        const float *p=inputs[i].data;
        for (size_t j=0; j<inputs[i].size/4; ++j) if (!isfinite(p[j])) return false;
    }
    const uint16_t *half=inputs[1].data; const float *full=inputs[2].data;
    for (size_t i=0; i<N*K; ++i) {
        uint16_t h=0;
        if (!lie_qual_f16_round(full[i],&h) || h!=half[i]) return false;
    }
    const unsigned char *w=inputs[0].data;
    for (size_t i=0; i<inputs[0].size; i+=34) {
        double scale;
        if (!lie_q8_reference_half(lie_q8_reference_u16(w+i),&scale)) return false;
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
static bool save_axis(int dir, const char *prefix, const double *raw,
    const double *pre, const float *act) {
    char path[80];
    int n=snprintf(path,sizeof(path),"%s-raw.f64",prefix);
    if (n<=0 || n>=(int)sizeof(path) || !write_file(dir,path,raw,N*M*8)) return false;
    n=snprintf(path,sizeof(path),"%s-preactivation.f64",prefix);
    if (n<=0 || n>=(int)sizeof(path) || !write_file(dir,path,pre,C*8)) return false;
    n=snprintf(path,sizeof(path),"%s-activated.f32",prefix);
    return n>0 && n<(int)sizeof(path) && write_file(dir,path,act,C*4);
}
static bool decode(double *w, double *x, double *coeff, bool rounded, bool absolute,
    bool full_input) {
    const unsigned char *encoded=inputs[0].data;
    for (size_t b=0; b<(size_t)M*K/32; ++b) {
        double scale;
        if (!lie_q8_reference_half(lie_q8_reference_u16(encoded+b*34),&scale)) return false;
        for (unsigned j=0; j<32; ++j) {
            double value=scale*lie_q8_reference_i8(encoded[b*34+2+j]);
            if (rounded) {
                uint16_t half;
                /* Original decoder uses an F32 fused product plus positive
                 * zero, then F16 RNE. Adding +0 preserves its zero semantics. */
                if (!lie_qual_f16_round((float)value+0.0f,&half) ||
                    !lie_q8_reference_half(half,&value)) return false;
            }
            w[b*32+j]=absolute ? fabs(value) : value;
        }
    }
    const uint16_t *halves=inputs[1].data; const float *full=inputs[2].data;
    for (size_t i=0; i<N*K; ++i) {
        double value;
        if (!lie_q8_reference_half(halves[i],&value)) return false;
        if (full_input) value=full[i];
        x[i]=absolute ? fabs(value) : value;
    }
    const float *f=inputs[3].data;
    for (unsigned j=0; j<4; ++j) for (unsigned i=0; i<C; ++i)
        coeff[j*C+i]=absolute ? 0 : f[4*i+j];
    return true;
}
int main(int argc, char **argv) {
    umask(0077);
    if (argc==2 && strcmp(argv[1],"--build-info")==0) {
        puts("{\"schema\":1,\"tool\":\"ssm-fp64-reference\",\"math\":\"independent GPU F64 kernels\",\"activation\":\"shared native F32 SiLU\",\"CPU_forward\":false,\"quality_gate\":false}");
        return 0;
    }
    if (argc==2 && strcmp(argv[1],"--self-test")==0) {
        bool ok=lie_qual_ssm_fp64_fixture();
        puts(ok ? "GPU synthetic known-answer PASS" : "GPU synthetic known-answer FAIL");
        return ok ? 0 : 1;
    }
    bool input_only=argc==3 && strcmp(argv[1],"--input-only")==0;
    bool qualify=argc==4 && strcmp(argv[1],"--qualify")==0;
    if (!input_only && !qualify) { fputs("Usage: ssm-fp64-reference --build-info | --self-test | --input-only DIR | --qualify INPUT OUTPUT\n",stderr); return 2; }
#ifdef LIE_QUAL_SSM_ORACLE_HOST_FIXTURE
    fputs("HOST fixture refuses original operands; NOT INFERENCE\n",stderr); return 2;
#endif
    if (!read_inputs(argv[2])) { fputs("Captured input contract failed\n",stderr); return 1; }
    if (input_only) {
        for (size_t i=0; i<sizeof(inputs)/sizeof(*inputs); ++i) free(inputs[i].data);
        puts("Captured representation contract PASS; GPU not used"); return 0;
    }
    /* Independent asymmetric synthetic gate precedes any real GPU operand. */
    if (!lie_qual_ssm_fp64_fixture()) { fputs("GPU synthetic gate failed\n",stderr); _Exit(1); }
    if (mkdir(argv[3],0700)!=0) { fputs("New private output directory required\n",stderr); return 1; }
    int dir=open(argv[3],O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    struct stat ds;
    if (dir<0 || fstat(dir,&ds)!=0 || !private_stat(&ds,true)) _Exit(1);
    double *w=malloc((size_t)M*K*8), *x=malloc(N*K*8), *coeff=malloc(4*C*8);
    double *raw=malloc(N*M*8), *pre=malloc(C*8); float *act=malloc(C*4);
    if (!w || !x || !coeff || !raw || !pre || !act) _Exit(1);
    const char *names[]={"rounded","l1","exact-weight","full-input"};
    for (unsigned axis=0; axis<4; ++axis) {
        bool ok=decode(w,x,coeff,axis<2,axis==1,axis==3) &&
            lie_qual_ssm_fp64(w,x,coeff,M,K,C,raw,pre,act) &&
            save_axis(dir,names[axis],raw,pre,act);
        /* A failed queue/BLAS call may retain borrowed host memory. Never
         * free/retry/fallback: supervisor retires this whole process. */
        if (!ok) { fputs("GPU arithmetic or artifact failure\n",stderr); _Exit(1); }
    }
    static const char note[]="{\"schema\":1,\"GPU_synthetic_gate\":true,\"axes\":4,\"M\":16384,\"K\":2560,\"rows\":4,\"channels\":10240,\"CPU_forward\":false,\"activation_independent\":false,\"performance_claim\":false,\"quality_claim\":false}\n";
    if (!write_file(dir,"arithmetic.json",note,sizeof(note)-1) || close(dir)!=0) _Exit(1);
    free(w); free(x); free(coeff); free(raw); free(pre); free(act);
    for (size_t i=0; i<sizeof(inputs)/sizeof(*inputs); ++i) free(inputs[i].data);
    puts("GPU arithmetic capture complete; numerical review required"); return 0;
}
