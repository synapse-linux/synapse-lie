/* SPDX-License-Identifier: MIT */
#include "qwen35_split.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Qwen split check failed at line %d: %s\n",__LINE__,#x); return 1; } } while (0)

static int cases(const char *input, const char *const *want, size_t count) {
    lie_qwen35_pieces p={0};
    CHECK(lie_qwen35_split(input,strlen(input),&p)==LIE_OK);
    CHECK(p.count==count);
    CHECK(p.offsets[0]==0 && p.offsets[count]==p.bytes);
    for (size_t i=0;i<count;++i) {
        size_t n=p.offsets[i+1]-p.offsets[i];
        CHECK(n==strlen(want[i]));
        CHECK(memcmp(p.text+p.offsets[i],want[i],n)==0);
    }
    lie_qwen35_pieces_close(&p);
    CHECK(!p.text && !p.offsets && !p.count);
    return 0;
}
int main(void) {
    const char *a[]={"Hello"," world","!"};
    CHECK(cases("Hello world!",a,3)==0);
    const char *b[]={"I","'m"," "," ","1","2","3","\r\n","汉语","!"};
    CHECK(cases("I'm  123\r\n汉语!",b,10)==0);
    const char *c[]={"é"," café"," 🙂!"};
    CHECK(cases("e\xcc\x81 cafe\xcc\x81 🙂!",c,3)==0);
    const char *d[]={" "," x"," \t"};
    CHECK(cases("  x \t",d,3)==0);
    const char *none[]={0};
    CHECK(cases("",none,0)==0);
    lie_qwen35_pieces p={0};
    CHECK(lie_qwen35_split("\xff",1,&p)==LIE_OK && p.bytes==1 && (unsigned char)p.text[0]==255);
    lie_qwen35_pieces_close(&p);
    CHECK(lie_qwen35_split("\xc0\x80",2,&p)==LIE_OK && p.bytes==2 && !memcmp(p.text,"\xc0\x80",2));
    lie_qwen35_pieces_close(&p);
    CHECK(lie_qwen35_split(NULL,1,&p)==LIE_INVALID);
    CHECK(lie_qwen35_split("",32*1024*1024+1,&p)==LIE_RESOURCE_LIMIT);
    CHECK(lie_qwen35_split(NULL,0,&p)==LIE_OK && p.count==0);
    lie_qwen35_pieces_close(&p);
    puts("Qwen35 NFC, Unicode split, contraction, whitespace and bounds pass");
    return 0;
}
