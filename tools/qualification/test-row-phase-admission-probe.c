/* SPDX-License-Identifier: MIT */
/* Private sparse-file constructor/value/refusal oracle; no original model/GPU. */
#define _POSIX_C_SOURCE 200809L
#include "row-phase-admission-probe.h"
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    lie_row_reader_options o;lie_row_reader_options_init(&o);
    o.rows=LIE_ROW_PHASE_ADMISSION_ROWS;o.elements=160;o.requests=3;o.io=LIE_ROW_BUFFERED;
    lie_row_phase_admission_policy p={99,99},before=p;bool enabled=true;
    assert(lie_row_phase_admission_choose(&o,"bad",&p,&enabled)==LIE_ROW_INVALID);
    assert(!memcmp(&p,&before,sizeof(p)) && enabled);
    const char *bad[]={"","01","yes","1 ","2","-1"};
    for(unsigned k=0;k<sizeof(bad)/sizeof(*bad);++k)
        assert(lie_row_phase_admission_choose(&o,bad[k],&p,&enabled)==LIE_ROW_INVALID);
    assert(lie_row_phase_admission_choose(NULL,"1",&p,&enabled)==LIE_ROW_INVALID);
    assert(lie_row_phase_admission_choose(&o,"1",NULL,&enabled)==LIE_ROW_INVALID);
    assert(lie_row_phase_admission_choose(&o,"1",&p,NULL)==LIE_ROW_INVALID);
    for(unsigned k=0;k<8;++k) {
        lie_row_reader_options other=o;
        switch(k) {
        case 0:other.encoding=LIE_WEIGHT_ENCODING_IQ4_NL;break;
        case 1:other.elements=80;break;
        case 2:other.rows--;break;
        case 3:other.readers=1;break;
        case 4:other.requests=2;break;
        case 5:other.cache_bytes*=2;break;
        case 6:other.max_owned_bytes*=2;break;
        case 7:other.io=LIE_ROW_DIRECT_REQUIRED;break;
        }
        assert(lie_row_phase_admission_choose(&other,"bad",&p,&enabled)==LIE_ROW_OK && !enabled);
    }
    char path[]="/tmp/lie-row-phase-binding-XXXXXX";
    int fd=mkstemp(path);assert(fd>=0 && !unlink(path));
    /* Sparse address space only: no 102GB allocation, write, scan or model. */
    assert(!ftruncate(fd,(off_t)o.rows*320));o.descriptor=fd;
    const uint32_t row=(uint32_t)LIE_ROW_PHASE_ADMISSION_CUT+3;
    uint16_t stored[160];for(unsigned k=0;k<160;++k)stored[k]=(uint16_t)(k*1039u+0x3125u);
    assert(pwrite(fd,stored,sizeof(stored),(off_t)row*320)==sizeof(stored));
    int flags=fcntl(fd,F_GETFL);off_t position=lseek(fd,0,SEEK_CUR);
    for(unsigned mode=0;mode<3;++mode) {
        if(!mode)assert(!unsetenv(LIE_ROW_PHASE_ADMISSION_ENV));
        else assert(!setenv(LIE_ROW_PHASE_ADMISSION_ENV,mode==1?"0":"1",1));
        const lie_row_reader_options saved=o;lie_row_reader *r=NULL;
        assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK && !memcmp(&o,&saved,sizeof(o)));
        lie_row_phase_admission_info a;
        assert(lie_row_reader_phase_admission_describe(r,&a)==LIE_ROW_OK && a.enabled==(mode==2));
        if(mode==2)assert(a.policy.request_rows==32768 && a.policy.row_end==LIE_ROW_PHASE_ADMISSION_CUT);
        assert(!setenv(LIE_ROW_PHASE_ADMISSION_ENV,mode==2?"0":"1",1));
        float out[160];lie_row_ticket t;
        assert(lie_row_reader_submit(r,&row,1,out,160,LIE_ROW_DEMAND,19,&t)==LIE_ROW_OK);
        lie_row_completion c;assert(lie_row_reader_wait(r,t,&c)==LIE_ROW_OK && c.status==LIE_ROW_OK);
        for(unsigned k=0;k<160;++k){uint32_t bits;memcpy(&bits,out+k,4);assert(bits==(uint32_t)stored[k]<<16);}
        assert(lie_row_reader_phase_admission_describe(r,&a)==LIE_ROW_OK && a.enabled==(mode==2));
        assert(a.published_rows==1 && !a.bypassed_rows);
        assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);
    }
    assert(!setenv(LIE_ROW_PHASE_ADMISSION_ENV,"bad",1));
    lie_row_reader *sentinel=(lie_row_reader *)(uintptr_t)0x1230;
    assert(lie_row_reader_create(&o,&sentinel)==LIE_ROW_INVALID && sentinel==(lie_row_reader *)(uintptr_t)0x1230);
    o.readers=1;lie_row_reader *r=NULL;
    assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK);
    lie_row_phase_admission_info a;assert(lie_row_reader_phase_admission_describe(r,&a)==LIE_ROW_OK && !a.enabled);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);
    assert(flags==fcntl(fd,F_GETFL) && position==lseek(fd,0,SEEK_CUR) && !close(fd));
    return 0;
}
