cmake_minimum_required(VERSION 3.24)
# The release version is set here (project(BFuzed VERSION x.y.z ...)); without a VERSION the binaries report "dev" (src/product.hpp).
project(BFuzed VERSION 1.1.0 LANGUAGES C CXX)
option(BFUZED_ENGINE "Build the engine, too. It needs the CUDA toolkit; without it there are the server and the front of the terminal" ON)
if(BFUZED_ENGINE)
    enable_language(CUDA)
elseif(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")                   # bfuzed.exe needs no file beside it
endif()
if(PROJECT_VERSION)
    add_compile_definitions(BFUZED_VERSION="${PROJECT_VERSION}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED BFUZED_CUDA_ARCHS)
    set(BFUZED_CUDA_ARCHS "86;89;120")
endif()
set(CMAKE_CUDA_ARCHITECTURES "${BFUZED_CUDA_ARCHS}")

# The programs and what they are made of:
#   bfuzed           what people start: the server with its page, and the front of the terminal. No CUDA in it.       src/main.cpp      + bfuzed_server + bfuzed_host
#   bfuzed-engine    everything that touches a card; started by bfuzed                                                  src/app/engine_main.cpp + bfuzed_core, bfuzed_dense, bfuzed_muse + bfuzed_host
#   bfuzed_host      a library of what both need: options, logs, files, HTTP, the engine's API with its queue and loop, tokenizers, grammars
#   bfuzed_server    a library of what only the server is: src/server
# A new file in one of the folders named here needs no edit. With BFUZED_ENGINE=OFF only bfuzed and its libraries are built: seconds, and no CUDA toolkit.
file(GLOB BFUZED_HOST_SRC CONFIGURE_DEPENDS
    src/config/*.cpp src/util/*.cpp src/platform/*.cpp src/grammar/*.cpp src/serve/*.cpp src/third_party/monocypher/*.c)
list(FILTER BFUZED_HOST_SRC EXCLUDE REGEX "/serve/(server_run|vision_service)\\.cpp$")
list(APPEND BFUZED_HOST_SRC
    src/app/cli.cpp src/app/commands.cpp src/chat_format.cpp src/model_file.cpp src/tokenizer.cpp
    src/cache/direct_file.cpp src/cache/file_reader.cpp src/cache/load_progress.cpp src/cache/range_reader.cpp src/cache/record_reader.cpp
    src/kv/kv_form.cpp src/lora/lora_adapter.cpp src/lora/lora_file.cpp src/lora/lora_gguf.cpp src/lora/lora_merge.cpp src/memory/group_memory.cpp src/memory/memory_contract.cpp src/memory/memory_now.cpp src/memory/ram_watch.cpp
    src/models/sampling.cpp src/models/muse/chat_prompt.cpp src/models/muse/chat_reply.cpp src/models/muse/dialect.cpp src/models/muse/tokenizer_split.cpp
    src/prefill/media_prompt.cpp src/vision/ffmpeg_api.cpp  src/vision/preprocess.cpp src/vision/video.cpp src/weights/f16sum.cpp)
list(TRANSFORM BFUZED_HOST_SRC REPLACE "^src/" "${CMAKE_CURRENT_SOURCE_DIR}/src/")
add_library(bfuzed_host STATIC ${BFUZED_HOST_SRC})
target_include_directories(bfuzed_host PUBLIC src)

# The server in parts, each a library of its own: bfuzed_server is what belongs to none of them.
file(GLOB BFUZED_SERVER_SRC CONFIGURE_DEPENDS src/server/*.cpp)
set(BFUZED_FILES_library   "library|model_files|model_fit")
set(BFUZED_FILES_downloads "download")
set(BFUZED_FILES_updates   "catalog|versions|update|package|release")
set(BFUZED_FILES_records   "statistics|backup|logs|errors|studio|awake|benchmark|hardware|reports")
set(BFUZED_FILES_access    "access|devices|secrets|who")
set(BFUZED_FILES_clients   "clients")
foreach(part library downloads updates records access clients)
    set(srcs ${BFUZED_SERVER_SRC})
    list(FILTER srcs INCLUDE REGEX "/server/(${BFUZED_FILES_${part}})[^/]*\.cpp$")
    if(srcs)
        list(REMOVE_ITEM BFUZED_SERVER_SRC ${srcs})
        add_library(bfuzed_${part} STATIC ${srcs})
        target_link_libraries(bfuzed_${part} PUBLIC bfuzed_host)
    endif()
endforeach()
add_library(bfuzed_server STATIC ${BFUZED_SERVER_SRC})
target_link_libraries(bfuzed_server PUBLIC bfuzed_host)
# Links `target` with these parts, whatever they need of each other.
function(bfuzed_link_parts target)
    set(there "")
    foreach(part ${ARGN})
        if(TARGET bfuzed_${part})
            list(APPEND there bfuzed_${part})
        endif()
    endforeach()
    if(NOT MSVC)                                             # link.exe looks for a name in every library, ld only in those that come later
        list(JOIN there "," there)
        set(there "$<LINK_GROUP:RESCAN,${there}>")
    endif()
    target_link_libraries(${target} PRIVATE ${there})
endfunction()

add_executable(bfuzed src/main.cpp src/app/report_command.cpp)
bfuzed_link_parts(bfuzed server library downloads updates records access clients)

if(MSVC)
    target_compile_options(bfuzed_host PUBLIC $<$<COMPILE_LANGUAGE:C,CXX>:/O2 /W3> $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
    target_compile_definitions(bfuzed_host PUBLIC _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(bfuzed_host PUBLIC ws2_32)
    # Application manifest: UTF-8 process code page (argv, narrow Win32 / CRT file APIs take UTF-8 paths in any language) + long paths.
    target_sources(bfuzed PRIVATE src/app/utf8.manifest src/app/bfuzed.rc)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Linux (gcc 13). Host code keeps the arithmetic the MSVC build has: no contraction of a * b + c into fused multiply-adds (the vision code
    # and the reference arithmetic name their FMAs explicitly), no strict-aliasing assumptions, IEEE semantics (never -ffast-math).
    target_compile_options(bfuzed_host PUBLIC $<$<COMPILE_LANGUAGE:C,CXX>:-O2 -ffp-contract=off -fno-strict-aliasing> $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>)
    find_package(Threads REQUIRED)
    target_link_libraries(bfuzed_host PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
    # The CPU vision encoder and the checksum use AVX2 / FMA / F16C / SSE4.2 intrinsics (MSVC takes them without flags; gcc needs the target).
    # The encoder picks its CPU path at run time (cpu_gemm_supported), the checksum needs SSE4.2 only.
    file(GLOB BFUZED_SIMD_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/vision/*.cpp)
    set_source_files_properties(${BFUZED_SIMD_SRC} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-msse4.2;-mpopcnt")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/weights/f16sum.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2")
endif()

if(BFUZED_ENGINE)

# The engine: module directories (globbed: a new file in a module directory needs no edit here), without what lies in bfuzed_host already
file(GLOB_RECURSE BFUZED_MODULE_SRC CONFIGURE_DEPENDS
    src/weights/*.cpp src/weights/*.cu src/window/*.cpp src/window/*.cu src/memory/*.cpp src/memory/*.cu
    src/cache/*.cpp src/cache/*.cu src/state/*.cpp src/state/*.cu src/kv/*.cpp src/kv/*.cu src/runtime/*.cpp src/runtime/*.cu
    src/draft/*.cpp src/draft/*.cu src/prefill/*.cpp src/prefill/*.cu src/models/qwen/*.cpp src/peer/*.cpp src/peer/*.cu src/lora/*.cpp src/vision/*.cpp src/vision/*.cu)
list(REMOVE_ITEM BFUZED_MODULE_SRC ${BFUZED_HOST_SRC})
add_library(bfuzed_core STATIC
    src/model_loader.cpp
    src/ple_reader.cpp
    src/ple_direct.cpp
    src/expert_cache.cpp
    src/engine.cpp
    src/engine_pipeline.cpp
    src/prefill_v2.cpp
    src/prefill_moe.cu
    src/prefill_gemm.cu
    src/prefill_gdn.cu
    src/serve/server_run.cpp
    src/serve/vision_service.cpp
    ${BFUZED_MODULE_SRC}
)
target_link_libraries(bfuzed_core PUBLIC bfuzed_host)
# The vision kernels' elementwise functions (src/vision/det_math.hpp: exp, tanh, erf from IEEE operations, shared with the CPU encoder) are compiled
# without fused multiply-add contraction, fast division or square root, or flush-to-zero, so they keep their reference results.
set_source_files_properties(src/vision/vision_kernels.cu PROPERTIES COMPILE_OPTIONS "-fmad=false;-prec-div=true;-prec-sqrt=true;-ftz=false")
set_target_properties(bfuzed_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS ON)

add_executable(bfuzed-engine src/app/engine_main.cpp)
target_link_libraries(bfuzed-engine PRIVATE bfuzed_core)
if(MSVC)
    target_sources(bfuzed-engine PRIVATE src/app/utf8.manifest src/app/bfuzed-engine.rc)
endif()

if(MSVC)
    target_compile_options(bfuzed_core PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=/O2,/EHsc>)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(bfuzed_core PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-O2,-ffp-contract=off,-fno-strict-aliasing>)
endif()

find_package(CUDAToolkit REQUIRED)
if(MSVC)
    target_link_libraries(bfuzed_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)
    # The two libraries of the matrix products take 115 MB of a process that has them, half a gigabyte of the drive is looked through at each start, and only a loaded model needs them: they come with the first call.
    target_link_options(bfuzed-engine PRIVATE "/DELAYLOAD:cublas64_${CUDAToolkit_VERSION_MAJOR}.dll" "/DELAYLOAD:cublasLt64_${CUDAToolkit_VERSION_MAJOR}.dll")
    target_link_libraries(bfuzed-engine PRIVATE delayimp)
else()
    target_link_libraries(bfuzed_core PUBLIC CUDA::cudart ${CMAKE_DL_LIBS})                # the same with ld: src/prefill/late_blas.cpp opens them with the first call
endif()

# The dense models. src/dense: storage, products, placement of any dense model; src/models/<model>: what belongs to one model. bfuzed_dense holds the kernels and needs nothing
# of the MoE engine. A new file in these folders needs no edit here.
file(GLOB BFUZED_DENSE_SRC CONFIGURE_DEPENDS src/dense/*.cpp src/dense/*.cu src/models/muse/kernels/*.cpp src/models/muse/kernels/*.cu)
file(GLOB BFUZED_MUSE_SRC CONFIGURE_DEPENDS src/models/muse/*.cpp src/models/muse/*.cu src/models/muse/vision/*.cpp src/models/muse/vision/*.cu)
list(REMOVE_ITEM BFUZED_MUSE_SRC ${BFUZED_HOST_SRC})
if(BFUZED_DENSE_SRC)
    add_library(bfuzed_dense STATIC ${BFUZED_DENSE_SRC})
    target_include_directories(bfuzed_dense PUBLIC src)
    set_target_properties(bfuzed_dense PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    if(MSVC)
        target_compile_options(bfuzed_dense PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3> $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=/O2,/EHsc>)
    else()
        target_compile_options(bfuzed_dense PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2 -ffp-contract=off -fno-strict-aliasing -Wno-unknown-pragmas>
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-O2,-ffp-contract=off,-fno-strict-aliasing>)
    endif()
    target_link_libraries(bfuzed_dense PUBLIC CUDA::cudart)
endif()
if(BFUZED_MUSE_SRC)
    add_library(bfuzed_muse STATIC ${BFUZED_MUSE_SRC})
    set_target_properties(bfuzed_muse PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    target_link_libraries(bfuzed_muse PUBLIC bfuzed_dense bfuzed_core)
    target_link_libraries(bfuzed-engine PRIVATE bfuzed_muse)
endif()

endif()  # BFUZED_ENGINE
