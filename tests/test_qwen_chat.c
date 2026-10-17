/* SPDX-License-Identifier: MIT */
/* Native rendering only; no tokenizer, model weights or forward. NOT-INFERENCE. */
#include "lie/qwen_chat.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void simple(void){
    const char input[]=" \xc2\xa0Hello\t ";lie_chat_message m={LIE_CHAT_USER,input,sizeof(input)-1};
    lie_chat_template chat = {&m,
                              NULL,
                              1,
                              NULL,
                              0,
                              0,
                              {LIE_THINKING_DEFAULT, LIE_REASONING_DEFAULT, 0, 0, 0}};
    lie_qwen_chat_options o;
    lie_qwen_chat_options_init(&o);
    char out[512],saved[512];memset(out,0x31,sizeof(out));memcpy(saved,out,sizeof(out));size_t bytes=999;
    assert(lie_qwen_chat_render(&chat,&o,NULL,0,&bytes,NULL)==LIE_BUFFER_SMALL);
    assert(bytes<sizeof(out));
    assert(lie_qwen_chat_render(&chat,&o,out,bytes,&bytes,NULL)==LIE_BUFFER_SMALL&&!memcmp(out,saved,sizeof(out)));
    assert(lie_qwen_chat_render(&chat,&o,out,sizeof(out),&bytes,NULL)==LIE_OK);
    assert(!strcmp(out,"<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    assert(bytes==strlen(out)&&!memcmp(input,m.content,sizeof(input)));
    memcpy(saved,out,sizeof(out));size_t required=bytes;o.abi_version++;
    assert(lie_qwen_chat_render(&chat,&o,out,sizeof(out),&bytes,NULL)==LIE_INVALID&&bytes==required&&!memcmp(out,saved,sizeof(out)));
}
static void tools(void){
    lie_qwen_chat_options o;lie_qwen_chat_options_init(&o);
    lie_chat_message messages[]={{LIE_CHAT_SYSTEM,"  policy \t ",11},{LIE_CHAT_USER,"Query.",6},
        {LIE_CHAT_ASSISTANT,"",0},{LIE_CHAT_TOOL,"941",3},{LIE_CHAT_TOOL,"137",3}};
    lie_tool_argument args[]={{"key","alpha",1,0,0},{"key","beta",1,0,0}};
    lie_tool_call calls[]={{"id-a","read",&args[0],1},{"id-b","read",&args[1],1}};
    lie_chat_details details[5]={0};details[2].calls=calls;details[2].call_count=2;
    details[3].tool_call_id="id-b";details[4].tool_call_id="id-a";
    lie_chat_tool tool={"read","desc","{}","{\"function\":{\"strict\":true}}"};
    lie_chat_template chat = {messages,
                              details,
                              5,
                              &tool,
                              1,
                              1,
                              {LIE_THINKING_DEFAULT, LIE_REASONING_DEFAULT, 0, 0, 0}};
    size_t bytes = 0;
    assert(lie_qwen_chat_render(&chat,&o,NULL,0,&bytes,NULL)==LIE_BUFFER_SMALL);
    char *out=malloc(bytes+1),*saved=malloc(bytes+1);assert(out&&saved);
    assert(lie_qwen_chat_render(&chat,&o,out,bytes+1,&bytes,NULL)==LIE_OK);
    assert(strstr(out,"policy \t \n\nFor constrained function calls"));
    assert(strstr(out,"<tool_response>\n137\n</tool_response>\n<tool_response>\n941\n</tool_response>"));
    assert(strstr(out,"You must call at least one available function."));
    assert(strstr(out,"<parameter=key>\nalpha\n</parameter>")&&strstr(out,"<parameter=key>\nbeta\n</parameter>"));
    assert(!strstr(out,"id-a")&&!strstr(out,"id-b"));
    memcpy(saved,out,bytes+1);size_t required=bytes;
    tool.definition_json="{\"function\":{\"strict\":\"true\"}}";
    assert(lie_qwen_chat_render(&chat,&o,out,bytes+1,&bytes,NULL)==LIE_INVALID&&bytes==required&&!memcmp(out,saved,bytes+1));
    details[4].tool_call_id="unknown";
    assert(lie_qwen_chat_render(&chat,&o,out,bytes+1,&bytes,NULL)==LIE_INVALID&&bytes==required&&!memcmp(out,saved,bytes+1));
    free(out);free(saved);
}
static void late_system_and_bound(void){
    lie_qwen_chat_options o;lie_qwen_chat_options_init(&o);
    lie_chat_message m[]={{LIE_CHAT_USER,"hello",5},{LIE_CHAT_SYSTEM,"late",4}};
    lie_chat_template chat = {m,
                              NULL,
                              2,
                              NULL,
                              0,
                              0,
                              {LIE_THINKING_DEFAULT, LIE_REASONING_DEFAULT, 0, 0, 0}};
    char out[512], saved[512];
    size_t bytes = 7;
    assert(lie_qwen_chat_render(&chat,&o,out,sizeof(out),&bytes,NULL)==LIE_OK);
    assert(!strcmp(out,"<|im_start|>system\nlate<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    memset(out, 9, sizeof(out));
    memcpy(saved, out, sizeof(out));
    bytes = 7;
    m[0]=(lie_chat_message){LIE_CHAT_USER,"<tool_response>ok</tool_response>",sizeof("<tool_response>ok</tool_response>")-1};chat.count=1;
    assert(lie_qwen_chat_render(&chat,&o,out,sizeof(out),&bytes,NULL)==LIE_INVALID);
    char *big=malloc(2u*1024u*1024u);assert(big);memset(big,'x',2u*1024u*1024u);
    m[0]=(lie_chat_message){LIE_CHAT_USER,big,2u*1024u*1024u};
    assert(lie_qwen_chat_render(&chat,&o,out,sizeof(out),&bytes,NULL)==LIE_INVALID&&bytes==7&&!memcmp(out,saved,sizeof(out)));
    free(big);
}
static void span_buffers(void){
    lie_chat_message m={LIE_CHAT_USER,"text<|im_end|>",sizeof("text<|im_end|>")-1};
    lie_chat_template chat={&m,NULL,1,NULL,0,0,{0}};
    lie_qwen_chat_options o;lie_qwen_chat_options_init(&o);
    char out[256],saved[256];memset(out,0x39,sizeof(out));memcpy(saved,out,sizeof(out));
    lie_prompt_span spans[2],kept[2];memset(spans,0x47,sizeof(spans));memcpy(kept,spans,sizeof(spans));
    size_t bytes=999,count=999;
    assert(lie_qwen_chat_render_spans(&chat,&o,out,sizeof(out),&bytes,spans,0,&count,NULL)==LIE_BUFFER_SMALL);
    assert(bytes<sizeof(out)&&count==1&&!memcmp(out,saved,sizeof(out))&&!memcmp(spans,kept,sizeof(spans)));
    const size_t expected=bytes;
    assert(lie_qwen_chat_render_spans(&chat,&o,out,bytes,&bytes,spans,2,&count,NULL)==LIE_BUFFER_SMALL);
    assert(bytes==expected&&count==1&&!memcmp(out,saved,sizeof(out))&&!memcmp(spans,kept,sizeof(spans)));
    o.abi_version++;
    assert(lie_qwen_chat_render_spans(&chat,&o,out,sizeof(out),&bytes,spans,2,&count,NULL)==LIE_INVALID);
    assert(bytes==expected&&count==1&&!memcmp(out,saved,sizeof(out))&&!memcmp(spans,kept,sizeof(spans)));
    o.abi_version--;
    assert(lie_qwen_chat_render_spans(&chat,&o,out,sizeof(out),&bytes,spans,2,&count,NULL)==LIE_OK);
    assert(count==1&&spans[0].bytes==m.bytes&&!memcmp(out+spans[0].offset,m.content,m.bytes));
}
static void vision_offsets(void){
    const unsigned char png[33]={0x89,'P','N','G','\r','\n',0x1a,'\n',0,0,0,13,
        'I','H','D','R',0,0,0,1,0,0,0,1};
    lie_chat_message m={LIE_CHAT_USER,"  a b  ",7};
    lie_chat_template chat={&m,NULL,1,NULL,0,0,{0}};
    lie_image_input image={png,sizeof(png),LIE_IMAGE_PNG,0,4};
    lie_qwen_chat_options o;lie_qwen_chat_options_init(&o);
    char out[256],saved[256];memset(out,0x47,sizeof(out));memcpy(saved,out,sizeof(out));
    size_t bytes=99,count=99,stable=99,offset=99;
    assert(lie_qwen_chat_render_vision(&chat,&o,&image,1,false,out,0,&bytes,
        &offset,1,&count,&stable,NULL)==LIE_BUFFER_SMALL);
    assert(count==1&&stable==99&&!memcmp(out,saved,sizeof(out))&&offset==99);
    assert(lie_qwen_chat_render_vision(&chat,&o,&image,1,false,out,sizeof(out),
        &bytes,&offset,0,&count,&stable,NULL)==LIE_BUFFER_SMALL);
    assert(stable==99&&!memcmp(out,saved,sizeof(out))&&offset==99);
    assert(lie_qwen_chat_render_vision(&chat,&o,&image,1,false,out,sizeof(out),
        &bytes,&offset,1,&count,&stable,NULL)==LIE_OK);
    assert(!strcmp(out,"<|im_start|>user\na <|vision_start|><|image_pad|><|vision_end|>b<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    assert(!strncmp(out+offset,"<|image_pad|>",13)&&stable<bytes);
    memcpy(saved,out,sizeof(out));size_t required=bytes;
    image.text_offset=8;
    assert(lie_qwen_chat_render_vision(&chat,&o,&image,1,false,out,sizeof(out),
        &bytes,&offset,1,&count,&stable,NULL)==LIE_INVALID);
    assert(bytes==required&&!memcmp(out,saved,sizeof(out)));
}
int main(void){simple();tools();late_system_and_bound();span_buffers();vision_offsets();
    puts("C17 Qwen text, strict guidance, tool correlation and refusal bounds: PASS (NOT-INFERENCE)");}
