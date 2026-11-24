/* SPDX-License-Identifier: MIT */
#include "output-loan-capture.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
static unsigned native_calls,writes;static bool native_ok=true;static int sink_mode;
static const void *expected_w=(void *)0x1000000,*expected_x=(void *)0x2000000;
static float *expected_y=(float *)0x4000000;static void *expected_stream=(void *)0x8000;
static size_t expected_rows=2048,expected_m=2560,expected_k=6144;
bool __real_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t rows,size_t m,size_t k,void *stream) {
    assert(w==expected_w&&x==expected_x&&y==expected_y&&rows==expected_rows&&m==expected_m&&k==expected_k&&stream==expected_stream);
    ++native_calls;return native_ok;
}
ssize_t __wrap_write(int fd,const void *data,size_t n) {
    assert(fd==STDERR_FILENO&&data&&n&&n<LIE_OUTPUT_LOAN_BYTES);++writes;
    assert(!memcmp(data,"LIE_QWEN_OUTPUT_LOAN ",21));
    if(sink_mode==1){errno=EINTR;return -1;}
    if(sink_mode==2)return (ssize_t)n-1;
    return (ssize_t)n;
}
bool __wrap_lie_hip_qwen_dense_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
static bool call(void){return __wrap_lie_hip_qwen_dense_f16(expected_w,expected_x,expected_y,expected_rows,expected_m,expected_k,expected_stream);}
int main(int argc,char **argv) {
    assert(argc==2);
    if(!strcmp(argv[1],"native-failure")){native_ok=false;assert(!call()&&native_calls==1&&writes==0);}
    else if(!strcmp(argv[1],"sink-failure")||!strcmp(argv[1],"short-write")){
        sink_mode=!strcmp(argv[1],"sink-failure")?1:2;assert(!call()&&native_calls==1&&writes==1);
    }else if(!strcmp(argv[1],"bad-pointer")){expected_w=NULL;assert(!call()&&native_calls==1&&writes==0);}
    else if(!strcmp(argv[1],"normal")){
        expected_rows=1;assert(call()&&native_calls==1&&writes==0);
        expected_rows=2048;expected_m=10240;assert(call()&&native_calls==2&&writes==0);
        expected_m=2560;expected_k=2560;assert(call()&&native_calls==3&&writes==0);
        expected_k=6144;
        for(unsigned i=0;i<144;++i)assert(call());
        assert(native_calls==147&&writes==144);assert(!call()&&native_calls==148&&writes==144);
    }else assert(false);
    puts("Actual C17 wrapper PASS: one native call, borrowed arguments/stream, sticky failures; CPU only");
}
