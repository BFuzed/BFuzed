// The host side of the shared runtime at Muse Glimmer's sizes: the sources of runtime/ compiled a second time (runtime.hpp).
#include "models/muse/runtime.hpp"

#include <emmintrin.h>

#define BFUZED_SIZES_MUSE
#define bfuzed bfuzed::muse::rt
#include "runtime/controller.cpp"
#include "runtime/guarded_accept.cpp"
#include "runtime/prompt_lookup.cpp"
