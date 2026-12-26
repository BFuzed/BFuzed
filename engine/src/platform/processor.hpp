#pragma once
// The processor of this computer, by the system's word.
#include <string>

namespace bfuzed {
struct ProcessorFacts {
    std::string name;                                         // "Intel(R) Core(TM) i7-14700K"; empty: not told
    int cores = 0, threads = 0;                               // 0: not told
    std::string vectors;                                      // "AVX2", "AVX-512": the widest that the system lets programs use; empty: neither
};
ProcessorFacts processor_facts();

}  // namespace bfuzed
