/* SPDX-License-Identifier: MIT */
/* Synthetic IEEE representation transport, no GPU or model forward. */
#include "ssm_fp64_format.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    uint32_t bits;
    while(fread(&bits,sizeof bits,1,stdin)==1) {
        float x;memcpy(&x,&bits,sizeof x);uint16_t value=0xa55a;
        unsigned char result[3];bool ok=lie_qual_f16_round(x,&value);
        assert(ok||value==0xa55a);
        result[0]=(unsigned char)ok;result[1]=(unsigned char)value;result[2]=(unsigned char)(value>>8);
        assert(fwrite(result,sizeof result,1,stdout)==1);
    }
    assert(!ferror(stdin)&&fflush(stdout)==0);return 0;
}
