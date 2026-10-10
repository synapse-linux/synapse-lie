/* SPDX-License-Identifier: MIT */
/* Byte contracts only: no tokenizer, model or GPU. */
#include "lie/prompt.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static void expect(lie_prompt_description d,const lie_prompt_segment *want,size_t n){
    lie_prompt_segment out[16];memset(out,0xa5,sizeof(out));size_t count=987;
    assert(lie_prompt_plan(&d,out,16,&count)==LIE_PROMPT_OK&&count==n);
    for(size_t i=0;i<n;++i){assert(out[i].offset==want[i].offset);
        assert(out[i].bytes==want[i].bytes&&out[i].parse_special==want[i].parse_special);}
}
static void refusal(lie_prompt_description d){
    lie_prompt_segment out[16],saved[16];memset(out,0xa5,sizeof(out));memcpy(saved,out,sizeof(out));
    size_t count=987;assert(lie_prompt_plan(&d,out,16,&count)==LIE_PROMPT_INVALID);
    assert(count==987&&!memcmp(out,saved,sizeof(out)));
}
static void ranges(void){
    const char text[]="<s>hello<x>world</s>";
    lie_prompt_span span={3,13};lie_prompt_special marker={"<x>",3};
    lie_prompt_description d;lie_prompt_description_init(&d);
    d.text=text;d.bytes=strlen(text);d.end=d.bytes;d.content=&span;d.content_count=1;
    d.specials=&marker;d.special_count=1;
    const lie_prompt_segment full[]={{0,3,true},{3,13,false},{16,4,true}};expect(d,full,3);
    lie_prompt_segment out[3],saved[3];memset(out,0xcd,sizeof(out));memcpy(saved,out,sizeof(out));
    size_t n=0;assert(lie_prompt_plan(&d,out,2,&n)==LIE_PROMPT_BUFFER_SMALL&&n==3);
    assert(!memcmp(out,saved,sizeof(out)));
    assert(lie_prompt_plan(&d,NULL,0,&n)==LIE_PROMPT_BUFFER_SMALL&&n==3);
    d.begin=4;d.end=15;expect(d,(lie_prompt_segment[]){{4,11,false}},1);
    d.begin=3;d.end=10;expect(d,(lie_prompt_segment[]){{3,7,true}},1); /* partial marker */
    d.begin=d.end=8;expect(d,NULL,0);
    d.begin=0;d.end=d.bytes;d.special_count=0;expect(d,(lie_prompt_segment[]){{0,20,true}},1);
    d.special_count=1;marker=(lie_prompt_special){"not-present",11};expect(d,(lie_prompt_segment[]){{0,20,true}},1);
    marker=(lie_prompt_special){"<x>",3};d.abi_version++;refusal(d);d.abi_version--;
    d.begin=d.end+1;refusal(d);d.begin=0;
    d.end=d.bytes+1;refusal(d);d.end=d.bytes;
    span.bytes=SIZE_MAX;refusal(d);span.bytes=13;
    span.offset=SIZE_MAX;refusal(d);span.offset=3;
    span.bytes=0;refusal(d);span.bytes=13;
    lie_prompt_span overlaps[]={{3,13},{4,1}};d.content=overlaps;d.content_count=2;refusal(d);
    d.content=&span;d.content_count=LIE_PROMPT_MAX_SPANS+1;refusal(d);d.content_count=1;
    d.special_count=LIE_PROMPT_MAX_SPECIALS+1;refusal(d);d.special_count=1;
    marker.bytes=0;refusal(d);marker.bytes=LIE_PROMPT_MAX_SPECIAL_BYTES+1;refusal(d);
    marker.bytes=3;marker.text=NULL;refusal(d);
    lie_prompt_description_init(&d);expect(d,NULL,0);
}
static void literal_and_history(void){
    const char text[]="<s>first message</s><s>literal<x></s>";
    lie_prompt_span spans[]={{3,13},{22,10}};
    /* Derive the later content offset from its unique content, independently
     * of the intended whole preceding frame. No splitting of ordinary text. */
    spans[1].offset=(size_t)(strstr(text,"literal")-text);
    lie_prompt_special specials[]={{"<x>",3},{"<x",2},{"<x>",3}};
    lie_prompt_description d;lie_prompt_description_init(&d);
    d.text=text;d.bytes=strlen(text);d.end=d.bytes;d.content=spans;d.content_count=2;
    d.specials=specials;d.special_count=3;
    const size_t cut=spans[1].offset;
    expect(d,(lie_prompt_segment[]){{0,cut,true},{cut,10,false},{cut+10,4,true}},3);
    const char binary[]={'a',0,'<','x','>','b'};spans[0]=(lie_prompt_span){0,sizeof(binary)};
    d.text=binary;d.bytes=d.end=sizeof(binary);d.content_count=1;
    expect(d,(lie_prompt_segment[]){{0,sizeof(binary),false}},1);
    /* Adjacent content remains independently typed; UTF-8 spellings are bytes. */
    const char utf8[]="｜end｜｜end｜";const size_t width=(sizeof(utf8)-1)/2;
    specials[0]=(lie_prompt_special){utf8,width};spans[0]=(lie_prompt_span){0,width};
    spans[1]=(lie_prompt_span){width,width};d.text=utf8;d.bytes=d.end=sizeof(utf8)-1;
    d.content_count=2;d.special_count=1;
    expect(d,(lie_prompt_segment[]){{0,width,false},{width,width,false}},2);
}
int main(void){ranges();literal_and_history();puts("Shared C17 literal prompt range/refusal contracts PASS (NOT-INFERENCE)");}
