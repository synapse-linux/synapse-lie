/* SPDX-License-Identifier: MIT */
/* HOST only: fake HIP memory/streams and tiny 3x5 data. Never a GPU result. */
#define LIE_QUAL_PROJECTION_STUBS_ONLY
#define main lie_qual_blas_client_main
#define sleep lie_qual_test_sleep
#include "blas-repeat.c"
#undef main
#undef sleep
#include "test-projection-fp64-oracle.c"
#include <dirent.h>

static bool blas_live;
unsigned lie_qual_test_sleep(unsigned seconds){assert(seconds==1);return 0;}
int hipblasCreate(void **p){if(mode==10)return 1;assert(!blas_live);blas_live=true;*p=&blas_live;return 0;}
int hipblasDestroy(void *p){assert(p==&blas_live&&blas_live);blas_live=false;return 0;}
int hipblasSetStream(void *p,void *s){assert(p==&blas_live&&s==stream);return 0;}
int hipblasGetStream(void *p,void **s){assert(p==&blas_live);*s=stream;return 0;}
int hipblasSetMathMode(void *p,int n){assert(p==&blas_live&&n==0);return 0;}
int hipblasGetMathMode(void *p,int *n){assert(p==&blas_live);*n=0;return 0;}
int hipblasGetPointerMode(void *p,int *n){assert(p==&blas_live);*n=0;return 0;}
int hipblasGetAtomicsMode(void *p,int *n){assert(p==&blas_live);*n=0;return 0;}
int hipblasSgemm(void *p,int ta,int tb,int m,int n,int k,const float *alpha,
    const float *a,int lda,const float *b,int ldb,const float *beta,float *c,int ldc){
    assert(p==&blas_live&&ta==112&&tb==111&&m==3&&n==4&&k==5&&
        lda==5&&ldb==5&&ldc==3&&*alpha==1&&*beta==0);
    if(mode==11)return 1;
    for(int t=0;t<n;++t)for(int r=0;r<m;++r){
        c[t*m+r]=0;for(int j=0;j<k;++j)c[t*m+r]+=a[r*k+j]*b[t*k+j];
    }
    return 0;
}
int main(void){
    char path[]="/tmp/lie-blas-host-XXXXXX";
    assert(mkdtemp(path)&&chdir(path)==0);
    const unsigned modes[]={0,1,2,3,4,5,6,10,11};
    for(unsigned i=0;i<sizeof(modes)/sizeof(modes[0]);++i){
        mode=modes[i];bool pass=one_case(0,3,4,5,0);
        assert(pass==(mode==0)&&!blas_live&&live==0);
        DIR *dir=opendir(".");assert(dir);struct dirent *e;
        while((e=readdir(dir)))if(e->d_name[0]!='.')assert(unlink(e->d_name)==0);
        assert(closedir(dir)==0);
    }
    assert(chdir("/")==0&&rmdir(path)==0);
    puts("HOST synthetic SGEMM lifecycle:9 cases PASS; NOT GPU/INFERENCE");return 0;
}
