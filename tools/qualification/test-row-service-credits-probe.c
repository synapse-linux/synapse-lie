/* SPDX-License-Identifier: MIT */
/* Private selector-to-reader binding and refusal/descriptor/value invariants. */
#define _GNU_SOURCE 1
#include "lie/row_service_credits.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    char path[]="/tmp/lie-credit-selector-XXXXXX";
    int fd=mkstemp(path);
    assert(fd>=0 && !unlink(path));
    uint16_t stored[1024*160];
    for (size_t k=0;k<1024*160;++k) stored[k]=(uint16_t)(k*431u+0x3011u);
    assert(write(fd,stored,sizeof(stored))==(ssize_t)sizeof(stored));
    int flags=fcntl(fd,F_GETFL);
    off_t position=lseek(fd,0,SEEK_CUR);
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor=fd; o.rows=1024; o.elements=160; o.io=LIE_ROW_BUFFERED; o.cache_bytes=0;
    const uint32_t ids[]={1023,0,77,77,9};
    float out[5*160];
    for (unsigned mode=0;mode<3;++mode) {
        if (mode==0) assert(!unsetenv("LIE_DIAG_PLE_SERVICE_CREDITS"));
        else assert(!setenv("LIE_DIAG_PLE_SERVICE_CREDITS",mode==1?"0":"1",1));
        const lie_row_reader_options before=o;
        lie_row_reader *r=NULL;
        assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK && !memcmp(&before,&o,sizeof(o)));
        lie_row_service_credit_info info;
        assert(lie_row_reader_service_credit_describe(r,&info)==LIE_ROW_OK);
        assert(info.enabled==(mode==2) && info.initial_readers<=32 && info.maximum_readers==(mode==2?64:info.initial_readers));
        lie_row_ticket t;
        assert(lie_row_reader_submit(r,ids,5,out,5*160,LIE_ROW_DEMAND,1,&t)==LIE_ROW_OK);
        lie_row_completion c;
        assert(lie_row_reader_wait(r,t,&c)==LIE_ROW_OK && c.status==LIE_ROW_OK);
        for (unsigned row=0;row<5;++row) for (unsigned d=0;d<160;++d) {
            uint32_t bits; memcpy(&bits,out+row*160+d,4);
            assert(bits==(uint32_t)stored[ids[row]*160+d]<<16);
        }
        assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);
        assert(flags==fcntl(fd,F_GETFL) && position==lseek(fd,0,SEEK_CUR));
    }
    assert(!setenv("LIE_DIAG_PLE_SERVICE_CREDITS","invalid",1));
    lie_row_reader *sentinel=(lie_row_reader *)(uintptr_t)0x1230;
    assert(lie_row_reader_create(&o,&sentinel)==LIE_ROW_INVALID && sentinel==(lie_row_reader *)(uintptr_t)0x1230);
    /* Explicit and other-shape requests bypass the private model envelope. */
    o.readers=2;
    lie_row_reader *r=NULL;
    assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK);
    lie_row_reader_info info;
    assert(lie_row_reader_describe(r,&info)==LIE_ROW_OK && info.readers==2);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);
    o.readers=0; o.elements=80;
    assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK);
    lie_row_service_credit_info credits;
    assert(lie_row_reader_service_credit_describe(r,&credits)==LIE_ROW_OK && !credits.enabled);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);
    o.elements=160; o.descriptor=-1;
    assert(!setenv("LIE_DIAG_PLE_SERVICE_CREDITS","1",1));
    assert(lie_row_reader_create(&o,&sentinel)==LIE_ROW_INVALID && sentinel==(lie_row_reader *)(uintptr_t)0x1230);
    assert(lie_row_reader_close(NULL,NULL)==LIE_ROW_OK);
    assert(!close(fd));
    return 0;
}
