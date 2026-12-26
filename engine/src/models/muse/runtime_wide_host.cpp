// The host side of the shared runtime at 64 rows: the sources of runtime/ compiled once more (runtime_wide.hpp).
#include "models/muse/runtime_wide.hpp"

#include <emmintrin.h>

#define BFUZED_SIZES_MUSE_WIDE
#define bfuzed bfuzed::muse::rt64
#include "runtime/controller.cpp"
#include "runtime/guarded_accept.cpp"
#include "runtime/prompt_lookup.cpp"
