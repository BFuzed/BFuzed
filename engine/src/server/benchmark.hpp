#pragma once
// The benchmark: three requests that say how fast a model is on this computer (a chat, code, a long prompt), and the runs there have been.
//
// The texts are made up by rule, so that they are the same on every computer and in every version. Each is asked twice. Once with another first line than ever before, because a prompt that was read already would
// be found in the prompt cache: that tells how fast it is read. And once as it always is, with the same seed: then the model writes the same reply each time, and its speed can be compared to the token.
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "util/json_out.hpp"

namespace bfuzed {
inline constexpr const char* kBenchmarkSteps[] = {"chat", "code", "long"};

struct BenchmarkSize {                                        // of one request, in tokens
    int prompt = 0;                                           // about
    int output = 0;                                           // at most
};
// So much that its figures are steady, and so little that all three together take about twenty seconds, also on a slow computer. `prefill`, `output`: tokens a second as far as they are known by now; `context` of
// the model; `last`: of the run before, which is taken again as long as it fits about: the same request gives figures that can be compared.
BenchmarkSize benchmark_size(std::string_view step, double prefill, double output, int context, BenchmarkSize last = {});
double benchmark_seconds(BenchmarkSize s, double prefill, double output);                    // that it takes, about
std::string benchmark_prompt(std::string_view step, int tokens, uint64_t number);            // `number`: stands in the first line

struct BenchmarkRow {
    BenchmarkSize size;
    int prompt = 0, output = 0;                               // tokens there really were
    double prefill = 0.0;                                     // tokens a second
    double first = 0.0;                                       // seconds until the first token
    double speed = 0.0;                                       // tokens a second behind it
};
struct BenchmarkRun {
    struct Set { std::string title, text; };                  // "KV cache type", "BFuzed16"
    double at = 0.0;                                          // seconds since 1970
    std::string level, name;                                  // "qwen4-35b/BFuzed6.59", "Qwen 4 35B 6.59"
    double loaded_seconds = 0.0;                              // that the load took; 0: not known
    std::map<std::string, BenchmarkRow> rows;                 // by step
    std::map<std::string, Set> set;                           // with what it ran, by the key of the setting
    std::string disturbed;                                    // why it cannot be compared; empty: nothing was in the way
    std::string id() const;                                   // "r1798221998"
};
JsonObject to_json(const BenchmarkRow& r);                    // {"prefill", "first", "output"}: as the topic has it
// What was different in `run`, compared with `than`: "KV cache type INT8 instead of BFuzed16".
std::vector<std::string> different(const BenchmarkRun& run, const BenchmarkRun& than);

class BenchmarkRuns {
public:
    explicit BenchmarkRuns(std::string file) : file_(std::move(file)) {}
    void read(std::string& note);                             // note: a sentence for the user when the file is damaged
    bool add(BenchmarkRun r, std::string& err);               // the last ten of each level are kept
    std::vector<BenchmarkRun> of(const std::string& level) const;                            // the newest first
    double speed(const std::string& level) const;             // tokens a second of the newest chat that nothing disturbed, else of the newest; 0: there is none

private:
    const std::string file_;
    mutable std::mutex mu_;
    std::vector<BenchmarkRun> runs_;                          // the newest first
};

}  // namespace bfuzed
