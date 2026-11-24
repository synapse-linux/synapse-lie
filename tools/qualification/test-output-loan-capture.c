/* SPDX-License-Identifier: MIT */
#include "output-loan-capture.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    char data[LIE_OUTPUT_LOAN_BYTES];unsigned accepted=0,refused=0;
    for(uint32_t sequence=1;sequence<=144;++sequence)
        for(uintptr_t residue=0;residue<256;++residue) {
            size_t n=lie_output_loan_format(data,sizeof(data),sequence,
                (const void *)(0x1000000+residue),(const void *)(0x2000000+residue),
                (float *)(0x4000000+residue),2048,2560,6144,(void *)0x100);
            assert(n&&n<sizeof(data)&&data[n-1]=='\n');++accepted;
        }
    const size_t full=lie_output_loan_format(data,sizeof(data),1,
        (void *)0x1000000,(void *)0x2000000,(float *)0x4000000,2048,2560,6144,NULL);
    for(size_t capacity=0;capacity<=full;++capacity) {
        assert(!lie_output_loan_format(data,capacity,1,(void *)0x1000000,
            (void *)0x2000000,(float *)0x4000000,2048,2560,6144,NULL));++refused;
    }
    assert(!lie_output_loan_format(NULL,sizeof(data),1,(void *)1,(void *)1,(float *)1,2048,2560,6144,NULL));++refused;
    for(unsigned slot=0;slot<3;++slot)for(unsigned invalid=0;invalid<2;++invalid) {
        uintptr_t pointers[]={0x1000000,0x2000000,0x4000000};pointers[slot]=invalid?UINTPTR_MAX:0;
        assert(!lie_output_loan_format(data,sizeof(data),1,(void *)pointers[0],
            (void *)pointers[1],(float *)pointers[2],2048,2560,6144,NULL));++refused;
    }
    for(unsigned sequence=0;sequence<2;++sequence) {
        assert(!lie_output_loan_format(data,sizeof(data),sequence?145:0,(void *)1,
            (void *)1,(float *)1,2048,2560,6144,NULL));++refused;
    }
    for(unsigned slot=0;slot<3;++slot) {
        size_t dims[]={2048,2560,6144};++dims[slot];
        assert(!lie_output_loan_format(data,sizeof(data),1,(void *)1,(void *)1,
            (float *)1,dims[0],dims[1],dims[2],NULL));++refused;
    }
    /* Emit one nonzero-origin example for the independent Python reader. */
    assert(lie_output_loan_format(data,sizeof(data),1,(void *)0x1000022,
        (void *)0x2000020,(float *)0x4000040,2048,2560,6144,(void *)0x1230));
    fputs(data,stdout);
    fprintf(stderr,"Metadata formatter PASS: %u valid/%u refusals; CPU only\n",accepted,refused);
}
