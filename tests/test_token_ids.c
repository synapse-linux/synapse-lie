/* SPDX-License-Identifier: MIT */
/* Pure metadata admission controls, no model weights or GPU. */
#include "lie/token_ids.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    lie_error e={0};size_t n=0;
    const char *text="# original integer table\r\n9 3 9\n0 90 3 # comment\n";
    assert(lie_token_ids_text(text,strlen(text),NULL,0,&n,&e)==LIE_BUFFER_SMALL && n==6);
    int64_t input[8]={0};assert(lie_token_ids_text(text,strlen(text),input,8,&n,&e)==LIE_OK);
    const int64_t expected[]={9,3,9,0,90,3};assert(!memcmp(input,expected,sizeof(expected)));
    uint32_t output[8]={0};size_t count=0;
    assert(lie_token_ids_unique(input,n,16,output,8,&count,&e)==LIE_OK && count==3);
    assert(output[0]==0 && output[1]==3 && output[2]==9);
    const int64_t reverse[]={8,7,6,5,4,3,2,1};
    assert(lie_token_ids_unique(reverse,8,16,output,8,&count,&e)==LIE_OK && count==8);
    for(unsigned i=0;i<8;++i)assert(output[i]==i+1);
    const char *limits="-9223372036854775808 +9223372036854775807 -0";
    assert(lie_token_ids_text(limits,strlen(limits),input,8,&n,&e)==LIE_OK && n==3);
    assert(input[0]==INT64_MIN && input[1]==INT64_MAX && input[2]==0);
    uint32_t saved[8];memcpy(saved,output,sizeof(saved));
    assert(lie_token_ids_unique(input,n,16,output,8,&count,&e)==LIE_UNSUPPORTED);
    assert(!memcmp(saved,output,sizeof(saved)));
    const char *bad[]={"1 2\n3\n","9223372036854775808","-9223372036854775809","1 \0 2"};
    for(unsigned i=0;i<4;++i) {
        size_t bytes=i==3?6:strlen(bad[i]);int64_t before[8];memcpy(before,input,sizeof(input));
        assert(lie_token_ids_text(bad[i],bytes,input,8,&n,&e)==LIE_INVALID);
        assert(!memcmp(before,input,sizeof(input)));
    }
    assert(lie_token_ids_text("1.5",3,input,8,&n,&e)==LIE_UNSUPPORTED);
    assert(lie_token_ids_text("# è\n1",6,input,8,&n,&e)==LIE_UNSUPPORTED);
    assert(lie_token_ids_text("1 2",3,input,1,&n,&e)==LIE_BUFFER_SMALL && n==2);
    assert(lie_token_ids_text("# empty\n",8,NULL,0,&n,&e)==LIE_OK && n==0);
    assert(lie_token_ids_text((const char *)input,sizeof(input),input,8,&n,&e)==LIE_INVALID);
    assert(lie_token_ids_unique(input,3,16,(uint32_t *)input,8,&count,&e)==LIE_INVALID);
    assert(lie_token_ids_unique(reverse,8,16,output,7,&count,&e)==LIE_BUFFER_SMALL);
    assert(lie_token_ids_text((const char *)(UINTPTR_MAX-1),8,input,8,&n,&e)==LIE_INVALID);
    puts("Counted token ID table/selection CPU metadata controls passed; no model or GPU evidence");return 0;
}
