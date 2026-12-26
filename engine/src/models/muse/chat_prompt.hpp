#pragma once
// Muse Glimmer's control tokens and the text of its prompts (chat_prompt.cpp).
#include <cstdint>
#include <string>
#include <vector>

#include "chat_format.hpp"
#include "models/muse/geometry.hpp"

namespace bfuzed::muse {
inline constexpr int32_t kBeginOfText = 200000, kStart = 200022, kMessage = 200023;                       // with kEndOfText, kEndOfMessage, kEndOfTurn (geometry.hpp)
inline constexpr int32_t kImageOpen = 200080, kImageClose = 200081, kPatch = 200092;                      // a picture: a kPatch per row between the two
inline constexpr int32_t kVideoOpen = 200082, kVideoClose = 200083, kVideoSeparator = 200087, kVideoPatch = 200091;

// Caller text as the prompt writes it: "<|" and the media words are broken, so that it cannot spell a control token.
std::string escaped_text(const std::string& s);
std::string header_text(const std::string& s);      // in a message's header: on one line
std::string attribute_text(const std::string& s);   // between quotes
// The body of a message to a tool; `arguments` is an object: strings as they are, everything else as JSON.
std::string call_text(const std::string& name, const Json& arguments);

// The whole prompt (chat_dialect.hpp: build_prompt, prompt_media). `strength`: the reasoning strength it names. `order` receives the media in the prompt's order: that alone needs neither the
// tokenizer nor the `layout` of their rows (both null).
bool write_prompt(const BpeTokenizer* tok, const std::vector<ChatMsg>& messages, const Json* tools, const ChatOptions& options, int strength, std::vector<int32_t>& ids, std::string& err,
                  std::vector<MediaRef>* order, const std::vector<MediaLayout>* layout, std::vector<MediaRun>* runs);

}  // namespace bfuzed::muse
