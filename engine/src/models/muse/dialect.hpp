#pragma once
// Muse Glimmer 1.5's chat language (serve/chat_dialect.hpp) and its tokenizer.
//   prompt   <|begin_of_text|> then messages <|start|>ROLE<|message|>...<|eot|>, then <|start|>assistant
//   reply    messages to recipients:  to=self<|message|> thinking,  to=user the answer,  to=commentary text shown while the model goes on working,  to=NAME a tool call
//            <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n</atem:invoke>\n</atem:function_calls>
//            <|eom|> ends a message and <|start|>assistant opens the next, <|eot|> ends the turn
// The creators' chat_template.jinja is the reference of the prompt, token for token.
#include <string>

#include "serve/chat_dialect.hpp"

namespace bfuzed::muse {
const ChatDialect& chat_dialect();

// The model's tokenizer.json (a Hugging Face file): vocabulary, merges, special tokens; checks that the control tokens the dialect writes are where it expects them.
bool load_tokenizer(const std::string& path, BpeTokenizer& tok, std::string& err);
// Where it lies when the command line names none: beside the model file.
std::string tokenizer_beside(const std::string& model_file);

}  // namespace bfuzed::muse
