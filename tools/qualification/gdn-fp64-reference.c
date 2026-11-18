/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "gdn_fp64_oracle.h"
#include "ssm_fp64_format.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
enum { T=2048, KH=16, VH=48, D=128, C=(2*KH+VH)*D };
typedef struct {const char *name;size_t size;void *data;} file;
static file inputs[]={
 {"gdn-convolved.f32",(size_t)T*C*4,NULL},
 {"gdn-scales.f32",T*KH*3*4,NULL},
 {"gdn-decay-beta.f32",T*VH*2*4,NULL},
 {"gdn-state-before.f32",VH*D*D*4,NULL},
 {"gdn-raw.f32",(size_t)T*VH*D*4,NULL},
 {"gdn-norm.f32",D*4,NULL},
 {"gdn-z-last.f32",VH*D*4,NULL},
 {"gdn-state-after.f32",VH*D*D*4,NULL},
 {"gdn-output-last.f16",VH*D*2,NULL}};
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
    for (size_t i=0; i<8; ++i) {
        const float *f=inputs[i].data;
        for(size_t j=0; j<inputs[i].size/4; ++j) if(!isfinite(f[j])) return false;
    }
    const float *ab=inputs[2].data,*s=inputs[1].data;
    for(size_t i=0;i<inputs[2].size/4;++i) if(ab[i]<0||ab[i]>1)return false;
    for(size_t i=0;i<inputs[1].size/4;++i) if(i%3<2&&s[i]<=0)return false;
    const uint16_t *half=inputs[8].data;
    for(size_t i=0;i<inputs[8].size/2;++i) {double value;if(!lie_q8_reference_half(half[i],&value))return false;}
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
static void free_inputs(void){for(size_t i=0;i<sizeof(inputs)/sizeof(*inputs);++i)free(inputs[i].data);}
int main(int argc,char **argv){
 umask(0077);
 if(argc==2&&strcmp(argv[1],"--build-info")==0){
  puts("{\"schema\":1,\"tool\":\"gdn-fp64-reference\",\"CPU_neural_forward\":false,\"shared_native_prep_and_sigmoid\":true,\"quality_claim\":false}");return 0;
 }
 if(argc==2&&strcmp(argv[1],"--self-test")==0){
  bool ok=lie_qual_gdn_fp64_fixture();puts(ok?"GPU synthetic GDN PASS":"GPU synthetic GDN FAIL");return ok?0:1;
 }
 bool only=argc==3&&strcmp(argv[1],"--input-only")==0;
 bool qualify=argc==4&&strcmp(argv[1],"--qualify")==0;
 if(!only&&!qualify){fputs("Usage: gdn-fp64-reference --build-info | --self-test | --input-only DIR | --qualify INPUT OUTPUT\n",stderr);return 2;}
#ifdef LIE_QUAL_GDN_ORACLE_HOST_FIXTURE
 fputs("HOST fixture refuses original data; NOT INFERENCE\n",stderr);return 2;
#endif
 if(!read_inputs(argv[2])){free_inputs();fputs("Captured GDN input contract failed\n",stderr);return 1;}
 if(only){free_inputs();puts("Captured GDN inputs PASS; GPU not used");return 0;}
 if(!lie_qual_gdn_fp64_fixture()){fputs("GPU synthetic GDN gate failed\n",stderr);_Exit(1);}
 if(mkdir(argv[3],0700)!=0){free_inputs();fputs("New private output directory required\n",stderr);return 1;}
 int dir=open(argv[3],O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);struct stat ds;
 if(dir<0||fstat(dir,&ds)!=0||!private_stat(&ds,true))_Exit(1);
 double *state=malloc((size_t)VH*D*D*8),*raw=malloc((size_t)T*VH*D*8);
 double *stats=malloc((size_t)T*KH*4*8),*epilogue=malloc(VH*D*8);
 if(!state||!raw||!stats||!epilogue)_Exit(1);
 const float *initial=inputs[3].data,*native=inputs[4].data;
 for(size_t i=0;i<(size_t)VH*D*D;++i)state[i]=initial[i]; /* Format widening only. */
 bool ok=lie_qual_gdn_fp64(inputs[0].data,inputs[1].data,inputs[2].data,
  native+(size_t)(T-1)*VH*D,inputs[5].data,inputs[6].data,(double)(float)1e-6,
  T,KH,VH,D,state,raw,stats,epilogue);
 if(!ok){fputs("GPU GDN reference failed; no fallback\n",stderr);_Exit(1);}
 ok=write_file(dir,"gdn-raw.f64",raw,(size_t)T*VH*D*8)&&
  write_file(dir,"gdn-state-after.f64",state,(size_t)VH*D*D*8)&&
  write_file(dir,"gdn-prep-stats.f64",stats,(size_t)T*KH*4*8)&&
  write_file(dir,"gdn-epilogue-last.f64",epilogue,VH*D*8);
 static const char note[]="{\"schema\":1,\"GPU_synthetic_gate\":true,\"tokens\":2048,\"key_heads\":16,\"value_heads\":48,\"dim\":128,\"shared_prep_scalars\":true,\"shared_sigmoid\":true,\"CPU_forward\":false,\"performance_or_quality_claim\":false}\n";
 if(!ok||!write_file(dir,"arithmetic.json",note,sizeof(note)-1)||close(dir)!=0)_Exit(1);
 free(state);free(raw);free(stats);free(epilogue);free_inputs();
 puts("GPU GDN reference captured; numerical review required");return 0;
}
