#include "kv/kv_form.hpp"

#include <iterator>

namespace bfuzed {
namespace {
constexpr const char* kNames[] = {"bf16", "fp16", "fp8", "nvfp4", "int8", "bfuzed16", "int8-16", "int8-64", "int8-128", "int4", "int4-16", "int4-64", "int4-128"};
static_assert(std::size(kNames) == kKvForms);
// Two pairs have a name of their own, the bits of the keys and of the values
constexpr struct { const char* name; KvForm k, v; } kPairs[] = {{"bfuzed16/8", KvForm::Bfuzed16, KvForm::Int8}, {"bfuzed8/4", KvForm::Int8, KvForm::Int4}};

bool form_of(const std::string& given, KvForm& f) {
    const std::string name = given == "int8-32" ? "int8" : given == "int4-32" ? "int4" : given;      // the scale that these have anyway, said aloud
    for (int i = 0; i < kKvForms; ++i)
        if (name == kNames[i]) { f = static_cast<KvForm>(i); return true; }
    return false;
}

}  // namespace

bool parse_kv_forms(const std::string& text, KvForms& out) {
    for (const auto& p : kPairs)
        if (text == p.name) { out = {p.k, p.v}; return true; }
    const size_t cut = text.find('/');
    KvForms f;
    if (!form_of(text.substr(0, cut), f.k)) return false;
    f.v = f.k;
    if (cut != std::string::npos && !form_of(text.substr(cut + 1), f.v)) return false;
    out = f;
    return true;
}

std::string kv_forms_name(const KvForms& f) {
    for (const auto& p : kPairs)
        if (f == KvForms{p.k, p.v}) return p.name;
    const std::string k = kNames[static_cast<int>(f.k)];
    return f.k == f.v ? k : k + "/" + kNames[static_cast<int>(f.v)];
}

}  // namespace bfuzed
