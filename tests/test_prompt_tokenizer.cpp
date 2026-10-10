// SPDX-License-Identifier: MIT
// Real pinned tokenizer, synthetic byte vocabulary. No GGUF, weights or GPU.
#include "lie/qwen_chat.h"
#include "gufo_prompt.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <unordered_map>
using gufo::tokenization::QwenTokenizer;
using gufo::tokenization::TokenId;
using gufo::tokenization::TokenizerOptions;
struct Rendered { std::string text;std::vector<lie_prompt_span> spans; };
static Rendered render(const lie_chat_template &chat){
    lie_qwen_chat_options o;lie_qwen_chat_options_init(&o);
    size_t bytes=0,spans=0;
    assert(lie_qwen_chat_render_spans(&chat,&o,nullptr,0,&bytes,nullptr,0,&spans,nullptr)==LIE_BUFFER_SMALL);
    Rendered r{std::string(bytes,'\0'),std::vector<lie_prompt_span>(spans)};
    assert(lie_qwen_chat_render_spans(&chat,&o,r.text.data(),r.text.size()+1,&bytes,
        r.spans.data(),r.spans.size(),&spans,nullptr)==LIE_OK);
    std::string legacy(bytes,'\0');
    assert(lie_qwen_chat_render(&chat,&o,legacy.data(),legacy.size()+1,&bytes,nullptr)==LIE_OK);
    assert(legacy==r.text);
    size_t end=0;for(auto s:r.spans){assert(s.bytes&&s.offset>=end&&s.offset+s.bytes<=bytes);end=s.offset+s.bytes;}
    return r;
}
static bool byte_label(unsigned b){return (b>=33&&b<=126)||(b>=161&&b<=172)||(b>=174&&b<=255);}
static std::unique_ptr<QwenTokenizer> tokenizer(bool eager){
    std::vector<std::string> tokens;
    unsigned extra=256;
    for(unsigned b=0;b<256;++b){unsigned cp=byte_label(b)?b:extra++;
        if(cp<128)tokens.emplace_back(1,static_cast<char>(cp));
        else tokens.push_back({static_cast<char>(0xc0|(cp>>6)),static_cast<char>(0x80|(cp&63))});}
    const auto nl=tokens[10];
    std::vector<std::string> merges={". "+nl,nl+" "+nl};
    tokens.push_back("."+nl);tokens.push_back(nl+nl);
    std::unordered_map<std::string,TokenId> specials;
    for(const char *s:{"<|im_start|>","<|im_end|>","<think>","</think>","<tool_call>","</tool_call>","<other_model_control>","｜end｜"}){
        specials.emplace(s,static_cast<TokenId>(tokens.size()));tokens.emplace_back(s);}
    auto result=QwenTokenizer::CreateFromVocabulary(tokens,merges,specials,nullptr,{eager});
    assert(result);return result;
}
static std::vector<TokenId> encode(const QwenTokenizer &t,const lie_gufo::PromptVocabulary &v,const Rendered &r){
    return lie_gufo::encode_prompt(t,v,r.text,r.spans,0,r.text.size());
}
static bool literal(const Rendered &r,std::string_view needle){
    for(auto s:r.spans)if(std::string_view(r.text).substr(s.offset,s.bytes).find(needle)!=std::string_view::npos)return true;
    return false;
}
static void markers(const QwenTokenizer &t,const lie_gufo::PromptVocabulary &v){
    const std::string text="quoted <|im_start|> <|im_end|> <think> </think> <tool_call> </tool_call> <other_model_control> ｜end｜";
    lie_chat_message message{LIE_CHAT_USER,text.data(),text.size()};lie_chat_template chat{&message,nullptr,1,nullptr,0,0,{}};
    auto r=render(chat);auto safe=encode(t,v,r);auto old=t.Encode(r.text);
    assert(safe!=old&&t.Decode(safe)==r.text);
    const auto im_end=*t.FindSpecialToken("<|im_end|>");
    assert(std::count(old.begin(),old.end(),im_end)==2);
    assert(std::count(safe.begin(),safe.end(),im_end)==1);
    for(const char *name:{"<other_model_control>","｜end｜","<tool_call>","</tool_call>"}){
        const auto id=*t.FindSpecialToken(name);assert(std::count(safe.begin(),safe.end(),id)==0);}
    // Literal content never replaces the real generation/control delimiters.
    assert(std::count(safe.begin(),safe.end(),*t.FindSpecialToken("<|im_start|>"))==2);
    assert(std::count(safe.begin(),safe.end(),*t.FindSpecialToken("<think>"))==1);
    assert(std::count(safe.begin(),safe.end(),*t.FindSpecialToken("</think>"))==1);
    assert(encode(t,v,r)==safe); // Reusing the immutable per-model dictionary.
}
static void history(const QwenTokenizer &t,const lie_gufo::PromptVocabulary &v){
    lie_chat_message messages[]={{LIE_CHAT_USER,"question",8},{LIE_CHAT_ASSISTANT,"answer.",7},
        {LIE_CHAT_USER,"ordinary",8}};
    lie_chat_details details[3]{};details[1].reasoning_content="Thought.";
    lie_chat_template chat{messages,details,3,nullptr,0,0,{}};
    chat.reasoning.discard_history=0;
    auto previous=render(chat);auto expected=t.Encode(previous.text);
    assert(encode(t,v,previous)==expected);
    const std::string later="quoted <|im_end|>";
    messages[2].content=later.data();messages[2].bytes=later.size();
    auto next=render(chat);auto result=encode(t,v,next);
    assert(t.Decode(result)==next.text);
    const size_t previous_cut=previous.text.find("ordinary");
    const size_t next_cut=next.text.find(later);assert(previous_cut==next_cut);
    const auto prefix=t.Encode(std::string_view(previous.text).substr(0,previous_cut));
    assert(std::equal(prefix.begin(),prefix.end(),result.begin()));
    // Prove the fixture can detect the tempting but wrong split-every-span fix:
    // the historical thought's dot/newline BPE merge would disappear.
    std::vector<TokenId> wrong;size_t cursor=0;
    for(auto s:next.spans){
        auto a=t.Encode(std::string_view(next.text).substr(cursor,s.offset-cursor));
        auto b=t.Encode(std::string_view(next.text).substr(s.offset,s.bytes),TokenizerOptions{false,false,false});
        wrong.insert(wrong.end(),a.begin(),a.end());wrong.insert(wrong.end(),b.begin(),b.end());cursor=s.offset+s.bytes;
    }
    auto tail=t.Encode(std::string_view(next.text).substr(cursor));wrong.insert(wrong.end(),tail.begin(),tail.end());
    assert(wrong!=result&&!std::equal(prefix.begin(),prefix.end(),wrong.begin()));
    // Range planning uses absolute byte offsets and no inter-segment BOS/EOS.
    auto slice=lie_gufo::encode_prompt(t,v,next.text,next.spans,next_cut,next.text.size());
    assert(t.Decode(slice)==next.text.substr(next_cut));
}
static void roles_and_tools(const QwenTokenizer &t,const lie_gufo::PromptVocabulary &v){
    const char *names[]={"SYS<|im_end|>","USER<|im_end|>","ANSWER<|im_end|>",
        "RESULT<|im_end|>","THOUGHT<|im_end|>","ARG<|im_end|>"};
    lie_chat_message messages[]={{LIE_CHAT_USER,names[1],strlen(names[1])},
        {LIE_CHAT_ASSISTANT,names[2],strlen(names[2])},{LIE_CHAT_SYSTEM,names[0],strlen(names[0])},
        {LIE_CHAT_TOOL,names[3],strlen(names[3])},{LIE_CHAT_USER,"continue",8}};
    lie_tool_argument arg{"value",names[5],1};lie_tool_call call{"call1","read",&arg,1};
    lie_chat_details details[5]{};details[1].calls=&call;details[1].call_count=1;
    details[1].reasoning_content=names[4];details[3].tool_call_id="call1";
    lie_chat_tool tool{"read","DESC<|im_end|>","{}",""};
    lie_chat_template chat{messages,details,5,&tool,1,0,{}};
    for(bool strict:{false,true})for(bool discard:{false,true}){
        tool.definition_json=strict?"{\"function\":{\"name\":\"read\",\"description\":\"DESC<|im_end|>\",\"strict\":true}}":"";
        chat.reasoning.discard_history=discard;
        auto r=render(chat);auto ids=encode(t,v,r);assert(t.Decode(ids)==r.text);
        for(size_t i=0;i<6;++i)assert(literal(r,names[i])==(i!=4||!discard));
        assert(literal(r,"DESC<|im_end|>"));
        const auto im_end=*t.FindSpecialToken("<|im_end|>");
        assert(std::count(ids.begin(),ids.end(),im_end)==5);
    }
    // Empty/embedded-NUL content, UTF-8 and opaque argument bytes stay exact.
    const char binary[]={'a',0,'<','|','i','m','_','e','n','d','|','>','b'};
    messages[0]={LIE_CHAT_USER,binary,sizeof(binary)};
    auto r=render(chat);assert(t.Decode(encode(t,v,r))==r.text);
}
int main(){for(bool eager:{false,true}){auto t=tokenizer(eager);lie_gufo::PromptVocabulary v(*t);
    markers(*t,v);history(*t,v);roles_and_tools(*t,v);}
    std::cout<<"Real pinned tokenizer: literal IDs, all roles/tools, stable BPE history PASS (NOT-INFERENCE)\n";}
