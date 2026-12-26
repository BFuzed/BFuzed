cmake_minimum_required(VERSION 3.24)
# BFuzed Studio, the application for Windows: a window, the tray, the mini window. It is a project of its own: nothing of the server or the engine needs it, and it needs no CUDA toolkit.
# The version is the product's, from the one place where it is set (engine/CMakeLists.txt).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/CMakeLists.txt" product REGEX "^project\\(BFuzed ")
if(NOT product MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
    message(FATAL_ERROR "engine/CMakeLists.txt names no version")
endif()
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")     # the program needs no file beside it
project(BFuzedStudio VERSION ${CMAKE_MATCH_1} LANGUAGES CXX RC)
if(NOT MSVC)
    message(FATAL_ERROR "BFuzed Studio is a program for Windows and is built with Visual Studio")
endif()
# WebView2: the header and the small library that finds the web view of Windows. One package of Microsoft (its licence: THIRD_PARTY_LICENSES.md), fetched once and checked.
set(WEBVIEW2_VERSION 1.0.4402.50)
set(BFUZED_WEBVIEW2 "$ENV{BFUZED_WEBVIEW2}" CACHE PATH "An unpacked Microsoft.Web.WebView2 package, for a build without internet")
if(NOT BFUZED_WEBVIEW2)
    set(BFUZED_WEBVIEW2_HERE "${CMAKE_CURRENT_BINARY_DIR}/webview2-${WEBVIEW2_VERSION}")
    if(NOT EXISTS "${BFUZED_WEBVIEW2_HERE}/LICENSE.txt")
        file(DOWNLOAD "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/${WEBVIEW2_VERSION}/microsoft.web.webview2.${WEBVIEW2_VERSION}.nupkg" "${BFUZED_WEBVIEW2_HERE}.zip"
             EXPECTED_HASH SHA256=ce932a5fc2e49a050839434eec3d31f8ff0b7cb8e2ffcc79cb541b256f4b1f2b TLS_VERIFY ON)
        file(ARCHIVE_EXTRACT INPUT "${BFUZED_WEBVIEW2_HERE}.zip" DESTINATION "${BFUZED_WEBVIEW2_HERE}")
    endif()
else()
    set(BFUZED_WEBVIEW2_HERE "${BFUZED_WEBVIEW2}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

configure_file(res/studio.rc.in studio.rc @ONLY)
configure_file(res/studio.manifest.in studio.manifest @ONLY)
file(GLOB sources CONFIGURE_DEPENDS src/*.cpp)
file(GLOB parts CONFIGURE_DEPENDS res/fonts/* res/icons/* res/pictures/*)
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/studio.rc" PROPERTIES OBJECT_DEPENDS "${parts};${CMAKE_CURRENT_SOURCE_DIR}/res/resource.h")

add_executable(BFuzedStudio WIN32 ${sources} "${CMAKE_CURRENT_BINARY_DIR}/studio.rc"
    # the same as the server has them: where everything lies, who listens where, what the cards hold, JSON
    ../engine/src/util/folders.cpp
    ../engine/src/platform/port.cpp
    ../engine/src/platform/cards_windows.cpp
    ../engine/src/grammar/json_value.cpp)
set_target_properties(BFuzedStudio PROPERTIES OUTPUT_NAME "BFuzed Studio")
target_include_directories(BFuzedStudio PRIVATE src res ../engine/src "${BFUZED_WEBVIEW2_HERE}/build/native/include")
target_compile_definitions(BFuzedStudio PRIVATE UNICODE _UNICODE _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS _WINSOCK_DEPRECATED_NO_WARNINGS BFUZED_VERSION="${PROJECT_VERSION}")
target_compile_options(BFuzedStudio PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /permissive- /EHsc /Gy /Gw /guard:cf>)
# DEPENDENTLOADFLAG: libraries come from Windows only, never from the folder the program lies in, which may be the one for downloads. UIAutomationCore is loaded when somebody asks for it.
target_link_options(BFuzedStudio PRIVATE /MANIFEST:EMBED /MANIFESTUAC:NO "/MANIFESTINPUT:${CMAKE_CURRENT_BINARY_DIR}/studio.manifest" /OPT:REF /OPT:ICF /guard:cf /CETCOMPAT /DEPENDENTLOADFLAG:0x800 /DELAYLOAD:UIAutomationCore.dll /DELAYLOAD:d3d11.dll)
target_link_libraries(BFuzedStudio PRIVATE "${BFUZED_WEBVIEW2_HERE}/build/native/x64/WebView2LoaderStatic.lib"
    d2d1 d3d11 dwrite dwmapi shell32 shlwapi ole32 oleaut32 runtimeobject uiautomationcore delayimp comctl32 wtsapi32 ws2_32 iphlpapi gdi32 user32 advapi32 version uxtheme)
