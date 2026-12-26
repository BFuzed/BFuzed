#pragma once
// Does this text come from the project? The catalogue of the models, the note about the newest release and the list of a package are signed (Ed25519, RFC 8032), and nothing in them is believed before their
// signature has been checked. This program can only check: the secret halves of the keys are with the project alone.
//
// A signed file is one JSON object of a fixed form, so that the text and its signature always arrive together and nobody has to agree on how JSON is written:
//   {"signed":\n<text>\n,"key":"<16 digits>","signature":"<128 digits>"}\n
// The signature covers a line that says what the text is, and the bytes of <text>: a catalogue can never pass for the list of a release.
#include <string>
#include <string_view>
#include <vector>

namespace bfuzed {
enum class Signature {
    Good,
    None,                                                     // not a signed file at all: what a network that asks for a login gives back, or half a file
    UnknownKey,                                               // signed with a key that this version does not know: it is too old for it
    Withdrawn,                                                // with a key that does not count any more
    Wrong,                                                    // the text is not the one that was signed
};

struct SignedText {
    std::string text;                                         // the text itself, JSON of its own; empty unless the signature is good
    std::string key;                                          // the key that signed it: the first 16 digits of its public half
};

inline constexpr std::string_view kSignedCatalog = "catalog", kSignedRelease = "release", kSignedPackage = "package";

// `what`: one of those above. `withdrawn`: keys that do not count any more.
Signature read_signed(std::string_view file, std::string_view what, const std::vector<std::string>& withdrawn, SignedText& out);
const char* words(Signature s);                               // behind "The catalog was not used: "

// A signed text may take a key out of use, but only an earlier one than its own: whoever steals the key in daily use can not lock out the spare one.
bool may_withdraw(std::string_view by, std::string_view key);

}  // namespace bfuzed
