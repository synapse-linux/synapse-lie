// SPDX-License-Identifier: MIT
// HOST NOT-INFERENCE: actual renderer -> constraint binding -> sampler -> parser.
#include "gufo_tool_constraints.hpp"
#include "lie/qwen_chat.h"
#include "lie/output.h"
#include "src/core/sampling.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
using namespace gufo::sampling;
static const char schema[] = R"({"type":"object","additionalProperties":false,"properties":{"path":{"type":"string","enum":["fixture.txt"]}},"required":["path"]})";
static const char strict[] = R"({"function":{"strict":true}})";
static const char loose[] = R"({"function":{"strict":false}})";
static bool accepts(const std::shared_ptr<const JsonConstraint>& p, const std::string& text) {
  auto state = p->Start(); for (unsigned char c : text) state = p->Advance(state, c);
  return p->Complete(state);
}
static size_t cases, draws;
static void roundtrip(lie_chat_tool tool, bool required, const std::string& native,
                      const std::string& json, const std::string& arguments,
                      bool native_possible) {
  lie_tool_format_plan plan; lie_tool_format_plan_init(&plan); lie_error e{};
  assert(lie_gufo::select_tool_format(&tool, 1, required, lie_qwen_tool_syntax(), &plan, &e) == LIE_OK);
  const bool use_native = LIE_C17_SAMPLING && native_possible;
  assert((plan.format == LIE_TOOL_FORMAT_NATIVE) == use_native);
  lie_chat_message m{LIE_CHAT_USER,"call read",9};
  lie_chat_template c{&m,nullptr,1,&tool,1,required,{}};
  lie_qwen_chat_options o; lie_qwen_chat_options_init(&o);
#if !LIE_C17_SAMPLING
  o.tool_format = LIE_TOOL_FORMAT_JSON;
#endif
  size_t n = 0;
  assert(lie_qwen_chat_render(&c,&o,nullptr,0,&n,&e) == LIE_BUFFER_SMALL);
  std::string prompt(n, '\0');
  assert(lie_qwen_chat_render(&c,&o,prompt.data(),prompt.size()+1,&n,&e) == LIE_OK);
  assert((prompt.find("For constrained function calls, use the JSON form") != std::string::npos) == !use_native);
  lie_generation_constraints constraints{}; constraints.tools=&tool;constraints.tool_count=1;
  constraints.required=required;
  const auto grammar = lie_gufo::generation_grammar(constraints, lie_qwen_tool_syntax());
  const auto& expected = use_native ? native : json; assert(accepts(grammar, expected));
  if (required) assert(!accepts(grammar,"ordinary text"));
  auto token_constraint=std::make_shared<TokenConstraint>();token_constraint->grammar=grammar;
  token_constraint->vocabulary=std::make_shared<ConstraintVocabulary>(257,[](uint32_t id){
    return ConstraintVocabulary::Piece{id < 256 ? std::string(1, static_cast<char>(id)) : "", id==256};
  });
  SamplingConfig config; config.seed=77;config.constraint=token_constraint;SamplerState sampler(config);
  std::string generated;
  for (unsigned char byte : expected) {
    const auto allowed=sampler.SamplingObservationAllowed();
    assert((*allowed)[byte]);std::vector<float> logits(257,-1000);logits[byte]=10;
    for(size_t i=0;i<allowed->size();++i)if(!(*allowed)[i])logits[i]=100;
    auto token=sampler.Sample(logits);assert(token==byte);sampler.Accept(token);generated+=static_cast<char>(token);++draws;
  }
  assert((*sampler.SamplingObservationAllowed())[256]);
  lie_output_policy policy{&tool,1,required?LIE_TOOLS_REQUIRED:LIE_TOOLS_AUTO,false,nullptr};
  lie_output_turn turn{};char error[256];
  assert(lie_output_parse(&policy,generated.data(),generated.size(),true,"host",&turn,error));
  assert(turn.count==1&&std::string(turn.calls[0].arguments_json)==arguments);lie_output_turn_clear(&turn);
  std::string prior;
  for(size_t i=0;i<=generated.size();++i){
    assert(lie_output_preview(&policy,generated.data(),i,"host",&turn));
    if(turn.count){std::string next=turn.calls[0].arguments_json;assert(next.starts_with(prior));prior=next;}
    lie_output_turn_clear(&turn);
  }
  assert(prior==arguments);++cases;
}
static void plain_reasoning_answer() {
  lie_generation_constraints c{};
  c.thinking = 1;
  assert(!lie_gufo::generation_grammar(c, lie_qwen_tool_syntax()));
  c.required_answer_close = "[[/reason]]";
#if LIE_C17_SAMPLING
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = lie_gufo::generation_grammar(c, lie_qwen_tool_syntax());
  const std::vector<ConstraintVocabulary::Piece> pieces = {
      {"thought</think>[[",false},{"/reason]]\n",false},{" \t\r\v\f",false},
      {"risposta",false},{"{}",false},{"\xc3\xa8",false},{"",true},{"<stop>",true}};
  constraint->vocabulary = std::make_shared<ConstraintVocabulary>(pieces.size(),
      [&](uint32_t id) { return pieces.at(id); });
  SamplingConfig config; config.seed=43; config.constraint=constraint; SamplerState sampler(config);
  for (unsigned token : {0u, 1u, 2u}) {
    auto mask = sampler.SamplingObservationAllowed();
    assert((*mask)[token] && !(*mask)[6] && !(*mask)[7]);
    sampler.Accept(token);
  }
  for (unsigned token : {3u, 4u, 5u}) {
    auto draft = sampler;
    draft.Accept(token);
    auto mask = draft.SamplingObservationAllowed();
    assert((*mask)[6] && (*mask)[7] && (*mask)[3] && (*mask)[5]);
    assert(!(*sampler.SamplingObservationAllowed())[6]);
  }
#else
  bool refused = false;
  try { (void)lie_gufo::generation_grammar(c, lie_qwen_tool_syntax()); }
  catch (const std::invalid_argument&) { refused = true; }
  assert(refused);
#endif
}
static void reasoning_object() {
#if LIE_C17_SAMPLING
  lie_generation_constraints c{};
  c.thinking = 1;
  c.format = LIE_FORMAT_JSON_OBJECT;
  c.required_answer_close = "[[/reason]]";
  auto grammar = lie_gufo::generation_grammar(c, lie_qwen_tool_syntax());
  const std::string prefix = "reason {ignored}[[/reason]]";
  assert(!accepts(grammar, prefix));
  assert(!accepts(grammar, prefix + "Here is the answer."));
  assert(accepts(grammar, prefix + "Here is the answer:\n{\"a\":[{},1]}\nDone."));
  assert(!accepts(grammar, prefix + "{bad} later {}"));
  assert(!accepts(grammar, prefix + "{\"a\":\"raw\nline\"}"));
  assert(accepts(grammar, prefix + "{\"a\":\"escaped\\nline\"}"));
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = grammar;
  const std::vector<ConstraintVocabulary::Piece> pieces{
      {"reason[[/", false}, {"reason]]text {\"key\":\"", false},
      {"a\nb", false}, {"a\\nb\"", false}, {"}", false},
      {" suffix", false}, {"", true}, {"<stop>", true}};
  constraint->vocabulary = std::make_shared<ConstraintVocabulary>(pieces.size(),
      [&](uint32_t i) { return pieces.at(i); });
  SamplingConfig config; config.constraint = constraint;
  SamplerState sampler(config);
  for (auto token : {0u, 1u}) {
    assert((*sampler.SamplingObservationAllowed())[token]);
    sampler.Accept(token);
  }
  auto mask = sampler.SamplingObservationAllowed();
  assert(!(*mask)[2] && (*mask)[3] && !(*mask)[6] && !(*mask)[7]);
  auto draft = sampler;
  draft.Accept(3);
  assert(!(*draft.SamplingObservationAllowed())[6] && (*draft.SamplingObservationAllowed())[4]);
  draft.Accept(4);
  auto done = draft.SamplingObservationAllowed();
  assert((*done)[5] && (*done)[6] && (*done)[7]);
  assert(!(*sampler.SamplingObservationAllowed())[6]);
#endif
}
int main(){
  reasoning_object();
  plain_reasoning_answer();
  const std::string native="<tool_call>\n<function=read>\n<parameter=path>\nfixture.txt\n</parameter>\n</function>\n</tool_call>";
  const std::string json=R"(<tool_call>{"name":"read","arguments":{"path":"fixture.txt"}}</tool_call>)";
  const std::string args=R"({"path":"fixture.txt"})";
  lie_chat_tool tool{"read","Read",schema,strict};
  roundtrip(tool,true,native,json,args,true);roundtrip(tool,false,native,json,args,true);
  tool.definition_json=loose;tool.parameters_json=R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})";
  roundtrip(tool,true,native,json,args,false);
  tool.definition_json=strict;
  tool.parameters_json=R"({"type":"object","properties":{"path":{"type":["string","null"]}},"additionalProperties":false,"required":["path"]})";
  roundtrip(tool,true,"",R"(<tool_call>{"name":"read","arguments":{"path":null}}</tool_call>)",R"({"path":null})",false);
  tool.parameters_json=R"({"$defs":{"args":{"type":"object","properties":{"path":{"type":"string","enum":["fixture.txt"]}},"additionalProperties":false,"required":["path"]}},"$ref":"#/$defs/args"})";
  roundtrip(tool,true,"",json,args,false);
  tool.parameters_json=schema;
  lie_generation_constraints c{};c.tools=&tool;c.tool_count=1;c.required=1;
  auto p=lie_gufo::generation_grammar(c,lie_qwen_tool_syntax());
  assert(!accepts(p,R"(<tool_call>{"name":"read","arguments":{"path":9}}</tool_call>)"));
  assert(!accepts(p,"<tool_call>\n<function=read>\n<parameter=path>\nwrong\n</parameter>\n</function>\n</tool_call>"));
  tool.parameters_json=R"({"type":"object","properties":{"path":{"type":"string","minLength":2,"maxLength":1}},"additionalProperties":false,"required":["path"]})";
  bool refused=false;try{(void)lie_gufo::generation_grammar(c,lie_qwen_tool_syntax());}catch(const std::invalid_argument&){refused=true;}assert(refused);
  tool.parameters_json=R"({"type":"object","properties":{"path":{"const":"\u0000"}},"required":["path"],"additionalProperties":false})";
  lie_tool_format_plan before; lie_tool_format_plan_init(&before); auto unchanged=before; lie_error error{};
  assert(lie_gufo::select_tool_format(&tool,1,true,lie_qwen_tool_syntax(),&before,&error)==LIE_UNSUPPORTED);
  assert(std::memcmp(&before,&unchanged,sizeof(before))==0);
  assert(std::string(error.message)=="tool schema contains unsupported U+0000");
  refused=false;try{(void)lie_gufo::generation_grammar(c,lie_qwen_tool_syntax());}catch(const std::invalid_argument&){refused=true;}assert(refused);
  // A non-strict peer selects JSON without weakening the strict tool's schema.
  lie_chat_tool mixed[]={{"read","Read",schema,strict},{"other","Other",R"({"type":"object"})",loose}};
  c.tools=mixed;c.tool_count=2;
  p=lie_gufo::generation_grammar(c,lie_qwen_tool_syntax());
  assert(accepts(p,json));
  assert(accepts(p,R"(<tool_call>{"name":"other","arguments":{"arbitrary":[1,true]}}</tool_call>)"));
  assert(!accepts(p,R"(<tool_call>{"name":"read","arguments":{"path":9}}</tool_call>)"));
  assert(!accepts(p,R"(<tool_call>{"name":"unknown","arguments":{}}</tool_call>)"));
  std::cout<<"Tool format round trips="<<cases<<" sampler draws="<<draws<<" C17="<<LIE_C17_SAMPLING<<" HOST NOT-INFERENCE\n";
}
