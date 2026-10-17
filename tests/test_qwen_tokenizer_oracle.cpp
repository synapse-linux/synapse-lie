/* SPDX-License-Identifier: MIT */
/* CPU-only independent oracle from hash-pinned pristine Gufo source. */
#include "lie/qwen_tokenizer.h"
#include "lie/qwen_chat.h"
#include "lie/dry.h"
#include "gufo_prompt.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include <array>
#include <cstdio>
#include <random>
#include <string>
#include <string_view>
#include <vector>

struct DryOracleContext {
    const lie_qwen_tokenizer *native{};
    const gufo::tokenization::QwenTokenizer *oracle{};
    std::string piece;
};
static int dry_piece(void *raw,uint32_t id,const char **out,size_t *bytes) {
    auto &c=*static_cast<DryOracleContext *>(raw);
    if (c.native) {
        lie_error error{};size_t n=0;
        auto status=lie_qwen_token_text(c.native,static_cast<int32_t>(id),nullptr,0,&n,&error);
        if (status!=LIE_OK && status!=LIE_BUFFER_SMALL) return 1;
        c.piece.resize(n);
        if (lie_qwen_token_text(c.native,static_cast<int32_t>(id),c.piece.data(),n,&n,&error)!=LIE_OK) return 1;
    } else c.piece=c.oracle->DecodeTokenCopy(id);
    *out=c.piece.data();*bytes=c.piece.size();return 0;
}
static int dry_tail(void *raw,const char *text,size_t bytes,uint32_t *out,size_t capacity,size_t *used) {
    auto &c=*static_cast<DryOracleContext *>(raw);
    if (c.native) {
        lie_error error{};size_t count=0;
        auto status=lie_qwen_tokenize(c.native,text,bytes,0,nullptr,0,&count,&error);
        if (status!=LIE_OK && status!=LIE_BUFFER_SMALL) return 1;
        std::vector<int32_t> ids(count);
        if (lie_qwen_tokenize(c.native,text,bytes,0,ids.data(),count,&count,&error)!=LIE_OK) return 1;
        *used=std::min(capacity,count);
        for(size_t i=0;i<*used;++i)out[i]=static_cast<uint32_t>(ids[i]);
    } else {
        auto ids=c.oracle->Encode(std::string_view(text,bytes),{false,false,false});
        *used=std::min(capacity,ids.size());
        for(size_t i=0;i<*used;++i)out[i]=ids[i];
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc!=2 && argc!=3) return 2;
    lie_error error{};
    lie_gguf_catalog *catalog=nullptr;
    lie_qwen_tokenizer *native=nullptr;
    if (lie_gguf_catalog_open(argv[1],&catalog,&error)!=LIE_OK ||
        lie_qwen_tokenizer_open(catalog,&native,&error)!=LIE_OK) {
        std::fprintf(stderr,"C tokenizer open: %s\n",error.message);
        return 1;
    }
    lie_gguf_catalog_close(&catalog);
    std::string why;
    /* Gufo's pinned parser predates original Q2's MXFP4 tensor type. An
     * optional second path supplies the exact tokenizer metadata in a
     * one-dummy-tensor catalog; C still opens the original sparse mirror. */
    auto reader=gufo::core::GgufReader::OpenFile(argc==3?argv[2]:argv[1],&why);
    if (!reader) { std::fprintf(stderr,"Gufo GGUF: %s\n",why.c_str()); return 1; }
    auto oracle=gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader,&why);
    if (!oracle) { std::fprintf(stderr,"Gufo tokenizer: %s\n",why.c_str()); return 1; }
    if (lie_qwen_tokenizer_vocab_size(native)!=oracle->GetVocabSize()) {
        std::fputs("Vocabulary size mismatch\n",stderr);
        return 1;
    }
    if (lie_qwen_tokenizer_eos_id(native)!=
        static_cast<int32_t>(oracle->GetEosTokenId())) {
        std::fputs("EOS ID mismatch\n",stderr);
        return 1;
    }
    gufo::tokenization::TokenizerOptions default_options;
    if (!default_options.parse_special_tokens) {
        std::fputs("Gufo default special-token policy changed\n",stderr);
        return 1;
    }
    std::array<char,65536> token_text{};
    std::size_t stop_count=0;
    for (std::size_t id=0;id<oracle->GetVocabSize();++id) {
        if (lie_qwen_token_is_control(native,static_cast<int32_t>(id)) != oracle->IsSpecialToken(static_cast<uint32_t>(id))) {
            std::fprintf(stderr,"Control-token mismatch at ID %zu\n",id);
            return 1;
        }
        bool native_stop=lie_qwen_token_is_stop(native,static_cast<int32_t>(id));
        if (native_stop) ++stop_count;
        if (native_stop !=
            oracle->IsStopToken(static_cast<gufo::tokenization::TokenId>(id))) {
            std::fprintf(stderr,"Stop-token mismatch at ID %zu\n",id);
            return 1;
        }
        size_t bytes=0;
        auto expected=oracle->DecodeTokenCopy(static_cast<gufo::tokenization::TokenId>(id));
        if (lie_qwen_token_text(native,static_cast<int32_t>(id),token_text.data(),
                                token_text.size(),&bytes,&error)!=LIE_OK ||
            bytes!=expected.size() ||
            std::string_view(token_text.data(),bytes)!=expected) {
            std::fprintf(stderr,"Token text mismatch at ID %zu: %s\n",id,error.message);
            return 1;
        }
    }
    const std::array<std::string_view,15> samples={
        "", "abc", "abab", "I'M  123\r\n汉语!", "e\xcc\x81 café 🙂!",
        "<|im_start|>abc<|foo|><think>", "abc<|im_start|>abc",
        " can’t 're ३۴۵\n", "  a\r\n\t b  ", std::string_view("a\0b",3),
        "<|unknown|><think>abc", "x<|foo|>y<|im_start|>z",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nCiao, perché? 🙂<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>assistant<|channel|>analysis\n<think>Reasoning</think><|im_end|>\n<|im_start|>assistant\nDone.<|im_end|>",
        "<|im_start|>assistant\n<tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"é\"}}</tool_call><|im_end|>"
    };
    std::vector<std::string> generated;
    std::mt19937 rng(53);
    constexpr std::string_view alphabet="abc ABC123 !?'\r\n\t";
    for (int case_id=0;case_id<64;++case_id) {
        std::string sample;
        for (int i=0;i<96;++i) sample+=alphabet[rng()%alphabet.size()];
        if (case_id%4==0) sample+="<|foo|>e\xcc\x81🙂";
        generated.push_back(std::move(sample));
    }
    for (int parse_special=0;parse_special<=1;++parse_special) {
        gufo::tokenization::TokenizerOptions options;
        options.parse_special_tokens=parse_special!=0;
        for (auto sample:samples) {
            auto expected=oracle->Encode(sample,options);
            size_t need=0;
            lie_status status=lie_qwen_tokenize(native,sample.data(),sample.size(),
                                                  parse_special,nullptr,0,&need,&error);
            if (status!=(expected.empty()?LIE_OK:LIE_BUFFER_SMALL) || need!=expected.size()) {
                std::fprintf(stderr,"Token count mismatch, sample bytes=%zu special=%d: %s\n",
                             sample.size(),parse_special,error.message);
                return 1;
            }
            std::vector<int32_t> ids(need);
            status=lie_qwen_tokenize(native,sample.data(),sample.size(),parse_special,
                                      ids.data(),ids.size(),&need,&error);
            if (status!=LIE_OK) return 1;
            for (size_t i=0;i<need;++i) if ((uint32_t)ids[i]!=expected[i]) {
                std::fprintf(stderr,"Token ID mismatch, sample bytes=%zu special=%d token=%zu C=%d Gufo=%u\n",
                             sample.size(),parse_special,i,ids[i],expected[i]);
                return 1;
            }
            int32_t *owned=nullptr;size_t owned_count=0;
            status=lie_qwen_tokenize_alloc(native,sample.data(),sample.size(),parse_special,
                                           &owned,&owned_count,&error);
            if(status!=LIE_OK || owned_count!=expected.size()) {
                std::fprintf(stderr,"Owned token count mismatch, sample bytes=%zu special=%d: %s\n",
                             sample.size(),parse_special,error.message);
                lie_qwen_token_ids_free(&owned);return 1;
            }
            for(size_t i=0;i<owned_count;++i) if((uint32_t)owned[i]!=expected[i]) {
                std::fprintf(stderr,"Owned token ID mismatch, sample bytes=%zu special=%d token=%zu\n",
                             sample.size(),parse_special,i);
                lie_qwen_token_ids_free(&owned);return 1;
            }
            lie_qwen_token_ids_free(&owned);
        }
        for (size_t case_id=0;case_id<generated.size();++case_id) {
            const auto& sample=generated[case_id];
            auto expected=oracle->Encode(sample,options);
            std::vector<int32_t> ids(sample.size()*4);
            size_t need=0;
            if (lie_qwen_tokenize(native,sample.data(),sample.size(),parse_special,
                                  ids.data(),ids.size(),&need,&error)!=LIE_OK ||
                need!=expected.size()) {
                std::fprintf(stderr,"Generated sample count mismatch: %s\n",error.message);
                return 1;
            }
            for (size_t i=0;i<need;++i) if ((uint32_t)ids[i]!=expected[i]) {
                std::fprintf(stderr,"Generated sample ID mismatch case=%zu index=%zu\n",
                             case_id,i);
                return 1;
            }
        }
    }
    // Raw token suffixes used while compiling Unicode DRY breakers may begin
    // inside a UTF-8 sequence. Compare the pinned behavior rather than assume
    // that every tokenizer call originates from a valid HTTP string.
    const std::array<std::string,6> fragments={std::string("\xff",1),std::string("\xc0\x80",2),
        std::string("\xed\xa0\x80",3),std::string("x\x80y",3),std::string("\xe2",1),std::string("\xf0\x9f",2)};
    for (const auto &text:fragments) {
        std::vector<gufo::tokenization::TokenId> expected;
        bool rejected=false;
        try {expected=oracle->Encode(text,{false,false,false});} catch(const std::exception &) {rejected=true;}
        lie_error diagnostic{};size_t count=0;
        auto status=lie_qwen_tokenize(native,text.data(),text.size(),0,nullptr,0,&count,&diagnostic);
        if (rejected) {if(status==LIE_OK || status==LIE_BUFFER_SMALL)return 1;continue;}
        if ((status!=LIE_OK && status!=LIE_BUFFER_SMALL) || count!=expected.size()) {
            std::fprintf(stderr,"Raw suffix mismatch bytes=%zu C-status=%d C-count=%zu oracle=%zu\n",text.size(),status,count,expected.size());return 1;
        }
        std::vector<int32_t> actual(count);
        if (lie_qwen_tokenize(native,text.data(),text.size(),0,actual.data(),count,&count,&diagnostic)!=LIE_OK)return 1;
        for(size_t i=0;i<count;++i)if(static_cast<uint32_t>(actual[i])!=expected[i])return 1;
    }
    const char *breakers[]={"\n",":","\"","*","🙂"};
    DryOracleContext native_dry{native,nullptr,{}},oracle_dry{nullptr,oracle.get(),{}};
    lie_dry_breaker *actual_breakers=nullptr,*expected_breakers=nullptr;
    size_t actual_count=0,expected_count=0;
    auto actual_status=lie_dry_compile_breakers(lie_qwen_tokenizer_vocab_size(native),breakers,5,
        dry_piece,dry_tail,&native_dry,8u*1024u*1024u,&actual_breakers,&actual_count);
    auto expected_status=lie_dry_compile_breakers(lie_qwen_tokenizer_vocab_size(native),breakers,5,
        dry_piece,dry_tail,&oracle_dry,8u*1024u*1024u,&expected_breakers,&expected_count);
    if(actual_status!=expected_status || actual_count!=expected_count) {
        std::fprintf(stderr,"DRY vocabulary/breaker mismatch C=%d/%zu oracle=%d/%zu\n",actual_status,actual_count,expected_status,expected_count);return 1;
    }
    for(size_t i=0;i<actual_count;++i) {
        const auto &a=actual_breakers[i],&b=expected_breakers[i];
        if(a.head!=b.head || a.tail_count!=b.tail_count)return 1;
        for(size_t j=0;j<a.tail_count;++j)if(a.tail[j]!=b.tail[j])return 1;
    }
    lie_dry_breakers_free(actual_breakers);lie_dry_breakers_free(expected_breakers);
    /* Exercise the composed native text path on real GGUF tokenizer metadata.
     * The renderer has its own independent pristine-template oracle. */
    gufo::tokenization::TokenizerOptions rendered_options;
    rendered_options.parse_special_tokens=true;
    lie_gufo::PromptVocabulary prompt_vocabulary(*oracle);
    auto compare_chat=[&](const lie_chat_template &conversation,uint32_t context,
                          size_t minimum_tokens)->bool {
        lie_qwen_chat_options chat_options{};
        lie_qwen_chat_options_init(&chat_options);
        chat_options.context_tokens=context;
        size_t bytes=0;
        if (lie_qwen_chat_render(&conversation,&chat_options,nullptr,0,&bytes,&error)!=LIE_BUFFER_SMALL)
            return false;
        std::vector<char> rendered(bytes+1);
        if (lie_qwen_chat_render(&conversation,&chat_options,rendered.data(),rendered.size(),
                                 &bytes,&error)!=LIE_OK)
            return false;
        auto expected=oracle->Encode(std::string_view(rendered.data(),bytes),rendered_options);
        if (expected.size()<minimum_tokens) {
            std::fprintf(stderr,"Rendered chat too short for requested oracle gate: %zu\n",
                         expected.size());
            return false;
        }
        std::vector<int32_t> actual(expected.size());
        size_t count=0;
        if (lie_qwen_tokenize(native,rendered.data(),bytes,1,actual.data(),actual.size(),
                              &count,&error)!=LIE_OK || count!=expected.size()) {
            std::fprintf(stderr,"Rendered chat token count mismatch: %s\n",error.message);
            return false;
        }
        for (size_t i=0;i<count;++i) if ((uint32_t)actual[i]!=expected[i]) {
            std::fprintf(stderr,"Rendered chat token ID mismatch at %zu\n",i);
            return false;
        }
        size_t spans_count=0;
        if (lie_qwen_chat_render_spans(&conversation,&chat_options,nullptr,0,&bytes,
                                       nullptr,0,&spans_count,&error)!=LIE_BUFFER_SMALL)
            return false;
        std::vector<lie_prompt_span> spans(spans_count);
        if (lie_qwen_chat_render_spans(&conversation,&chat_options,rendered.data(),rendered.size(),
                                       &bytes,spans.data(),spans.size(),&spans_count,&error)!=LIE_OK)
            return false;
        auto safe=lie_gufo::encode_prompt(*oracle,prompt_vocabulary,
            std::string_view(rendered.data(),bytes),spans,0,bytes);
        std::vector<int32_t> planned(safe.size());
        if (lie_qwen_tokenize_prompt(native,rendered.data(),bytes,spans.data(),spans_count,
                                     0,bytes,planned.data(),planned.size(),&count,&error)!=LIE_OK || count!=safe.size()) {
            std::fprintf(stderr,"Literal prompt token count mismatch: %s\n",error.message);
            return false;
        }
        for (size_t i=0;i<count;++i) if (static_cast<uint32_t>(planned[i])!=safe[i]) {
            std::fprintf(stderr,"Literal prompt token mismatch at %zu\n",i);
            return false;
        }
        return true;
    };
    auto compare_rendered=[&](std::string_view user,uint32_t context,size_t minimum)->bool {
        lie_chat_message message{LIE_CHAT_USER,user.data(),user.size()};
        lie_chat_template conversation{&message,nullptr,1,nullptr,0,0,{}};
        return compare_chat(conversation,context,minimum);
    };
    const char *role_text[]={"SYS<|im_end|>","USER é<|im_end|>","ANSWER<|im_end|>",
        "RESULT🙂<|im_end|>","THOUGHT<|im_end|>","ARG<|im_end|>"};
    lie_chat_message history[]={{LIE_CHAT_USER,role_text[1],std::char_traits<char>::length(role_text[1])},
        {LIE_CHAT_ASSISTANT,role_text[2],std::char_traits<char>::length(role_text[2])},
        {LIE_CHAT_SYSTEM,role_text[0],std::char_traits<char>::length(role_text[0])},
        {LIE_CHAT_TOOL,role_text[3],std::char_traits<char>::length(role_text[3])},
        {LIE_CHAT_USER,"continue",8}};
    lie_tool_argument argument{"value",role_text[5],1,5,std::char_traits<char>::length(role_text[5])};
    lie_tool_call call{"call1","read",&argument,1};
    lie_chat_details details[5]{};details[1].calls=&call;details[1].call_count=1;
    details[1].reasoning_content=role_text[4];details[3].tool_call_id="call1";
    lie_chat_tool tool{"read","DESC<|im_end|>","{}",""};
    lie_chat_template conversation{history,details,5,&tool,1,0,{}};
    for(bool strict:{false,true})for(bool discard:{false,true}) {
        tool.definition_json=strict?"{\"function\":{\"name\":\"read\",\"description\":\"DESC<|im_end|>\",\"strict\":true}}":"";
        conversation.reasoning.discard_history=discard;
        if(!compare_chat(conversation,8192,1))return 1;
    }
    if (!compare_rendered("Ciao, perché? 🙂 <|im_start|>\n",8192,1))
        return 1;
    std::string long_user;
    for (int i=0;i<512;++i)
        long_user+="Chapter 0123456789: explain cache and attention, then verify each step.\n";
    long_user+="<|im_start|> is literal user text at the end.";
    if (!compare_rendered(long_user,131072,4096))
        return 1;
    /* The adapter validates forced reasoning closure by decoding every token
     * in this sequence. Check the whole composition against the pinned oracle. */
    constexpr std::string_view close_marker="</think>";
    auto close_ids=oracle->Encode(close_marker,rendered_options);
    std::vector<int32_t> native_close(close_ids.size());
    size_t close_count=0;
    if (lie_qwen_tokenize(native,close_marker.data(),close_marker.size(),1,
                          native_close.data(),native_close.size(),&close_count,&error)!=LIE_OK ||
        close_count!=close_ids.size() || close_count==0) {
        std::fprintf(stderr,"Reasoning close token count mismatch: %s\n",error.message);
        return 1;
    }
    std::string close_text;
    for (size_t i=0;i<close_count;++i) {
        if ((uint32_t)native_close[i]!=close_ids[i]) {
            std::fprintf(stderr,"Reasoning close token ID mismatch at %zu\n",i);
            return 1;
        }
        size_t part_bytes=0;
        if (lie_qwen_token_text(native,native_close[i],token_text.data(),token_text.size(),
                                &part_bytes,&error)!=LIE_OK) {
            std::fprintf(stderr,"Reasoning close decode failed: %s\n",error.message);
            return 1;
        }
        close_text.append(token_text.data(),part_bytes);
    }
    if (close_text!=close_marker) {
        std::fputs("Reasoning close text mismatch\n",stderr);
        return 1;
    }
    lie_qwen_tokenizer_close(&native);
    std::printf("Qwen35 token IDs and %zu stop IDs match pristine Gufo on GGUF tokenizer metadata\n",
                stop_count);
    return 0;
}
