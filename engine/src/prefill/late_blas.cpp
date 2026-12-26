// Linux: the two libraries of the matrix products (cuBLAS, cuBLASLt) come with the first call of one of their functions, as the linker does it on Windows (CMakeLists.txt, /DELAYLOAD). They are half a gigabyte
// on the drive and more than a hundred megabytes of a process that has them; the program is not linked with them, and what only asks what the cards have or what a model would take never needs them.
//
// Every function of theirs that this program calls is here under its own name and hands the call on. Another one would not link: it has to be added.
#ifndef _WIN32
#include <cublasLt.h>
#include <cublas_v2.h>
#include <dlfcn.h>

#include <string>

#include "util/console.hpp"

namespace {
void* library(const char* name) {
    void* const lib = dlopen((std::string(name) + ".so." + std::to_string(CUDART_VERSION / 1000)).c_str(), RTLD_NOW | RTLD_LOCAL);       // beside the program (its RUNPATH), then where the system looks
    if (!lib) bfuzed::console::problem("%s cannot be loaded: %s\n", bfuzed::console::ours(name), dlerror());
    return lib;
}
void* blas(const char* function) {
    static void* const lib = library("libcublas");
    return lib ? dlsym(lib, function) : nullptr;
}
void* light(const char* function) {
    static void* const lib = library("libcublasLt");
    return lib ? dlsym(lib, function) : nullptr;
}

}  // namespace

// The names are macros for the versions of the functions ("cublasCreate" is cublasCreate_v2), so the text is made in a second step.
#define BFUZED_TEXT_OF(name) #name
#define BFUZED_TEXT(name) BFUZED_TEXT_OF(name)
#define BFUZED_LATE(from, name, parameters, arguments)                                                          \
    extern "C" __attribute__((visibility("hidden"))) cublasStatus_t name parameters {                           \
        static const auto real = reinterpret_cast<cublasStatus_t (*) parameters>(from(BFUZED_TEXT(name)));      \
        return real ? real arguments : CUBLAS_STATUS_NOT_INITIALIZED;                                           \
    }

BFUZED_LATE(blas, cublasCreate, (cublasHandle_t* h), (h))
BFUZED_LATE(blas, cublasDestroy, (cublasHandle_t h), (h))
BFUZED_LATE(blas, cublasSetStream, (cublasHandle_t h, cudaStream_t s), (h, s))
BFUZED_LATE(blas, cublasSetWorkspace, (cublasHandle_t h, void* at, size_t bytes), (h, at, bytes))
BFUZED_LATE(blas, cublasGemmEx,
            (cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void* alpha, const void* a, cudaDataType at, int lda, const void* b, cudaDataType bt, int ldb, const void* beta,
             void* c, cudaDataType ct, int ldc, cublasComputeType_t compute, cublasGemmAlgo_t algo),
            (h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc, compute, algo))

BFUZED_LATE(light, cublasLtCreate, (cublasLtHandle_t* h), (h))
BFUZED_LATE(light, cublasLtDestroy, (cublasLtHandle_t h), (h))
BFUZED_LATE(light, cublasLtMatmul,
            (cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void* alpha, const void* a, cublasLtMatrixLayout_t ad, const void* b, cublasLtMatrixLayout_t bd, const void* beta, const void* c, cublasLtMatrixLayout_t cd,
             void* out, cublasLtMatrixLayout_t od, const cublasLtMatmulAlgo_t* algo, void* workspace, size_t bytes, cudaStream_t s),
            (h, d, alpha, a, ad, b, bd, beta, c, cd, out, od, algo, workspace, bytes, s))
BFUZED_LATE(light, cublasLtMatmulAlgoConfigGetAttribute, (const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t what, void* to, size_t bytes, size_t* written), (algo, what, to, bytes, written))
BFUZED_LATE(light, cublasLtMatmulAlgoGetHeuristic,
            (cublasLtHandle_t h, cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t ad, cublasLtMatrixLayout_t bd, cublasLtMatrixLayout_t cd, cublasLtMatrixLayout_t od, cublasLtMatmulPreference_t preference, int most,
             cublasLtMatmulHeuristicResult_t out[], int* found),
            (h, d, ad, bd, cd, od, preference, most, out, found))
BFUZED_LATE(light, cublasLtMatmulDescCreate, (cublasLtMatmulDesc_t* d, cublasComputeType_t compute, cudaDataType_t scale), (d, compute, scale))
BFUZED_LATE(light, cublasLtMatmulDescDestroy, (cublasLtMatmulDesc_t d), (d))
BFUZED_LATE(light, cublasLtMatmulDescSetAttribute, (cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t what, const void* value, size_t bytes), (d, what, value, bytes))
BFUZED_LATE(light, cublasLtMatmulPreferenceCreate, (cublasLtMatmulPreference_t* p), (p))
BFUZED_LATE(light, cublasLtMatmulPreferenceDestroy, (cublasLtMatmulPreference_t p), (p))
BFUZED_LATE(light, cublasLtMatmulPreferenceSetAttribute, (cublasLtMatmulPreference_t p, cublasLtMatmulPreferenceAttributes_t what, const void* value, size_t bytes), (p, what, value, bytes))
BFUZED_LATE(light, cublasLtMatrixLayoutCreate, (cublasLtMatrixLayout_t* l, cudaDataType type, uint64_t rows, uint64_t columns, int64_t ld), (l, type, rows, columns, ld))
BFUZED_LATE(light, cublasLtMatrixLayoutDestroy, (cublasLtMatrixLayout_t l), (l))
#endif
