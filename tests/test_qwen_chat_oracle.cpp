// SPDX-License-Identifier: MIT
// Independent pristine renderer, CPU only. Never opens a GGUF, model or GPU.
#include "lie/qwen_chat.h"
#include "gufo_chat.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
static unsigned cases=0;
static void media_order() {
  lie_chat_message m[]={{LIE_CHAT_USER,"image",5},{LIE_CHAT_SYSTEM,"late",4},
      {LIE_CHAT_ASSISTANT,"answer",6},{LIE_CHAT_SYSTEM,"last",4}};
  lie_chat_template input{m,nullptr,4,nullptr,0,0,{}};
  auto chat=lie_gufo::translate_chat(input);assert(chat);
  auto bytes=std::make_shared<const std::vector<uint8_t>>(std::initializer_list<uint8_t>{1,2,3});
  chat->messages[0].images.push_back({2,bytes});
  assert(lie_gufo::order_tool_results(*chat,input));
  assert(chat->messages[0].content=="late"&&chat->messages[1].content=="last");
  assert(chat->messages[2].content=="image"&&chat->messages[3].content=="answer");
  assert(chat->messages[2].images.size()==1&&chat->messages[2].images[0].offset==2&&chat->messages[2].images[0].bytes==bytes);
  assert(chat->messages[0].images.empty()&&chat->messages[1].images.empty()&&chat->messages[3].images.empty());
}
static void compare_one(const lie_chat_template &input, uint32_t context) {
  auto reference = lie_gufo::translate_chat(input);
  std::optional<std::string> expected;
  std::string why;
  if (reference && lie_gufo::order_tool_results(*reference, input) &&
      lie_gufo::guide_constrained_tools(*reference, input.require_tool_call != 0)) {
    gufo::tokenization::ChatTemplateOptions options;
    lie_gufo::reasoning_options(options, input);
    options.require_tool_call = input.require_tool_call != 0;
    options.max_output_bytes =
        gufo::tokenization::RenderedPromptBoundBytes(context);
    expected = gufo::tokenization::QwenChatTemplate::Render(
        reference->messages, reference->tools, options, &why);
  }
  lie_qwen_chat_options native;
  lie_qwen_chat_options_init(&native);
  native.tool_format = LIE_TOOL_FORMAT_JSON; // Exact legacy-format rendering arm.
  native.context_tokens = context;
  size_t bytes = 987;
  lie_error error{};
  lie_status rc =
      lie_qwen_chat_render(&input, &native, nullptr, 0, &bytes, &error);
  if (!expected) {
    if (rc != LIE_INVALID) {
      std::cerr << "Refusal mismatch in case " << cases << ": " << error.message
                << " vs " << why << '\n';
      std::abort();
    }
    assert(bytes == 987);
  } else {
    if (rc != LIE_BUFFER_SMALL || bytes != expected->size()) {
      std::cerr << "Size mismatch in case " << cases << ": " << bytes << " vs "
                << expected->size() << ", " << error.message << '\n';
      std::abort();
    }
    std::vector<char> output(bytes + 1, '!');
    assert(lie_qwen_chat_render(&input, &native, output.data(), output.size(),
                                &bytes, &error) == LIE_OK);
    std::string actual(output.data(), bytes);
    if (actual != *expected) {
      size_t offset = 0;
      while (offset < actual.size() && offset < expected->size() &&
             actual[offset] == (*expected)[offset])
        ++offset;
      std::cerr << "Byte mismatch in case " << cases << " at " << offset
                << "\nC17: " << actual.substr(offset, 300)
                << "\nPristine: " << expected->substr(offset, 300) << '\n';
      std::abort();
    }
    assert(output[bytes] == 0);
    size_t span_count=0,span_bytes=0;
    assert(lie_qwen_chat_render_spans(&input,&native,nullptr,0,&span_bytes,
        nullptr,0,&span_count,&error)==LIE_BUFFER_SMALL&&span_bytes==bytes);
    std::vector<lie_prompt_span> spans(span_count);
    assert(lie_qwen_chat_render_spans(&input,&native,output.data(),output.size(),&span_bytes,
        spans.data(),spans.size(),&span_count,&error)==LIE_OK);
    assert(std::string(output.data(),span_bytes)==*expected);
    size_t span_end=0;
    for(auto span:spans){assert(span.bytes&&span.offset>=span_end&&span.offset+span.bytes<=bytes);
      span_end=span.offset+span.bytes;}
  }
  ++cases;
}
static void compare(const lie_chat_template &source, uint32_t context = 4096) {
  for (auto mode : {LIE_THINKING_OFF, LIE_THINKING_ON})
    for (auto effort :
         {LIE_REASONING_LOW, LIE_REASONING_MEDIUM, LIE_REASONING_XHIGH})
      for (unsigned discard : {0u, 1u}) {
        auto input = source;
        input.reasoning = {mode, effort, discard, 0, 0};
        compare_one(input, context);
      }
}
static void plain(){
    const char *whitespace[]={""," ","\t\r\n","\x1c\x1d\x1e\x1f","\xc2\x85","\xc2\xa0","\xe1\x9a\x80",
        "\xe2\x80\x80","\xe2\x80\x81","\xe2\x80\x82","\xe2\x80\x83","\xe2\x80\x84","\xe2\x80\x85",
        "\xe2\x80\x86","\xe2\x80\x87","\xe2\x80\x88","\xe2\x80\x89","\xe2\x80\x8a","\xe2\x80\xa8",
        "\xe2\x80\xa9","\xe2\x80\xaf","\xe2\x81\x9f","\xe3\x80\x80","\xe2\x80\x8b","\xef\xbb\xbf",
        "\xc2","\xff","\xe2\x80"};
    for(const char *a:whitespace)for(const char *b:whitespace){
        std::string content=std::string(a)+"hello cafè 🙂"+b;
        lie_chat_message m{LIE_CHAT_USER,content.data(),content.size()};
        compare({&m, nullptr, 1, nullptr, 0, 0, {}});
    }
    const char content[]={' ','x',0,'y',' '};lie_chat_message m{LIE_CHAT_USER,content,sizeof(content)};
    compare({&m, nullptr, 1, nullptr, 0, 0, {}});
    m = {LIE_CHAT_USER, "", 0};
    compare({&m, nullptr, 1, nullptr, 0, 0, {}});
    m={LIE_CHAT_USER,"<tool_response>ok</tool_response>",sizeof("<tool_response>ok</tool_response>")-1};
    compare({&m, nullptr, 1, nullptr, 0, 0, {}});
    lie_chat_message no_user{LIE_CHAT_ASSISTANT, "answer", 6};
    compare({&no_user, nullptr, 1, nullptr, 0, 0, {}});
    lie_chat_message late[]={{LIE_CHAT_USER,"query",5},{LIE_CHAT_SYSTEM,"late",4}};
    compare({late, nullptr, 2, nullptr, 0, 0, {}});
    std::string large(1024*1024,'x');m={LIE_CHAT_USER,large.data(),large.size()};
    compare({&m, nullptr, 1, nullptr, 0, 0, {}});
    compare({&m, nullptr, 1, nullptr, 0, 0, {}}, 262144);
}
static void tools(){
    const char *system[]={"","  ","  policy \t ","\xc2\xa0policy\xe3\x80\x80"};
    const char *definitions[]={"","{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{}}}",
        "{\"function\":{\"strict\":true}}","{\"function\":{\"strict\":false}}","{\"function\":{\"strict\":null}}",
        "{\"function\":{\"strict\":\"true\"}}","{","{\"function\":{\"description\":\"strict:true, \\\"quoted\\\":x\"}}"};
    for(const char *s:system)for(const char *d:definitions)for(unsigned required=0;required<2;++required){
        lie_chat_message messages[]={{LIE_CHAT_SYSTEM,s,std::strlen(s)},{LIE_CHAT_SYSTEM," second ",8},
            {LIE_CHAT_USER,"query",5},{LIE_CHAT_ASSISTANT," answer ",8},{LIE_CHAT_TOOL," 941 ",5},
            {LIE_CHAT_TOOL," 137 ",5},{LIE_CHAT_USER,"continue",8}};
        lie_tool_argument a[]={{"key","alpha",1,0,0},{"key","beta",1,0,0},{"nested","{\"x\":1,\"s\":\"a:b,c\"}",0,0,0}};
        lie_tool_call calls[]={{"id-a","read",a,1},{"id-b","read",a+1,2}};
        lie_chat_details details[7]{};
        details[3].reasoning_content = "  Check café 🙂 carefully.\n  ";
        details[3].calls = calls;
        details[3].call_count = 2;
        details[4].tool_call_id="id-b";details[5].tool_call_id="id-a";
        lie_chat_tool tool{"read","quote \" newline\n", "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}}}",d};
        compare({messages, details, 7, &tool, 1, required, {}});
        // Strict guidance inserts a virtual system when the first message is user.
        compare({messages + 2, details + 2, 5, &tool, 1, required, {}});
        // Identical content with late system messages, including a system
        // between tool results. Metadata remains at its original index.
        const size_t permutation[]={2,0,3,4,1,5,6};
        lie_chat_message late[7];lie_chat_details late_details[7];
        for(size_t i=0;i<7;++i){late[i]=messages[permutation[i]];late_details[i]=details[permutation[i]];}
        compare({late,late_details,7,&tool,1,required,{}});
    }
}
static void vision(){
    const unsigned char png[33]={0x89,'P','N','G','\r','\n',0x1a,'\n',0,0,0,13,
        'I','H','D','R',0,0,0,1,0,0,0,1};
    const auto bytes=std::make_shared<const std::vector<uint8_t>>(png,png+sizeof(png));
    const char user[]="  before  after  ";
    lie_chat_message messages[]={{LIE_CHAT_SYSTEM,"Policy",6},
        {LIE_CHAT_USER,user,sizeof(user)-1},
        {LIE_CHAT_ASSISTANT," Prior reply ",13},
        {LIE_CHAT_USER," new image ",11}};
    lie_image_input images[]={{png,sizeof(png),LIE_IMAGE_PNG,1,9},
        {png,sizeof(png),LIE_IMAGE_PNG,1,9},
        {png,sizeof(png),LIE_IMAGE_PNG,3,1}};
    lie_chat_template input{messages,nullptr,4,nullptr,0,0,{}};
    lie_chat_tool tool{"read","Read one item","{}",
        "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"strict\":true}}"};
    for(bool current_assistant:{false,true})for(bool guided:{false,true})for(bool named:{false,true})
      for(auto mode:{LIE_THINKING_OFF,LIE_THINKING_ON})
      for(unsigned discard:{0u,1u}){
        input.count=current_assistant?3:4;
        const size_t image_count=current_assistant?2:3;
        input.tools=guided?&tool:nullptr;
        input.tool_count=guided?1:0;
        input.require_tool_call=guided?1:0;
        input.reasoning={mode,LIE_REASONING_XHIGH,discard,0,0};
        auto reference=lie_gufo::translate_chat(input);assert(reference);
        for(size_t i=0;i<image_count;++i)
            reference->messages[images[i].message_index].images.push_back({images[i].text_offset,bytes});
        assert(lie_gufo::order_tool_results(*reference,input));
        assert(lie_gufo::guide_constrained_tools(*reference,guided,false));
        gufo::tokenization::ChatTemplateOptions options;
        lie_gufo::reasoning_options(options,input);
        options.add_vision_id=named;
        options.require_tool_call=guided;
        std::string why;
        std::vector<size_t> expected_offsets;
        size_t expected_prefix=0;
        auto expected=gufo::tokenization::QwenChatTemplate::Render(
            reference->messages,reference->tools,options,&why,&expected_offsets,&expected_prefix);
        assert(expected);
        lie_qwen_chat_options native;lie_qwen_chat_options_init(&native);
        if(guided)native.tool_format=LIE_TOOL_FORMAT_JSON;
        size_t length=777,offset_count=777,prefix=777;lie_error error{};
        assert(lie_qwen_chat_render_vision(&input,&native,images,image_count,named,nullptr,0,
            &length,nullptr,0,&offset_count,&prefix,&error)==LIE_BUFFER_SMALL);
        assert(length==expected->size()&&offset_count==expected_offsets.size()&&prefix==777);
        std::vector<char> rendered(length+1,'!');std::vector<size_t> offsets(offset_count);
        assert(lie_qwen_chat_render_vision(&input,&native,images,image_count,named,
            rendered.data(),rendered.size(),&length,offsets.data(),offsets.size(),
            &offset_count,&prefix,&error)==LIE_OK);
        if(std::string(rendered.data(),length)!=*expected||offsets!=expected_offsets||
           prefix!=expected_prefix){
            std::cerr<<"Vision rendering mismatch: "<<error.message<<"\n";
            std::abort();
        }
        ++cases;
      }
}
int main(){media_order();plain();tools();vision();std::cout<<"Pristine Qwen/C17 byte and refusal parity: "<<cases<<" cases PASS (NOT-INFERENCE)\n";}
