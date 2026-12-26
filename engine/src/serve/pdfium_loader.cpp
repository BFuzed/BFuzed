#include "pdfium_loader.hpp"

#include <string>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#include <cstdlib>
#endif

namespace bfuzed {
namespace {
struct LoaderState {
    std::mutex mu;
    std::string dir;
    bool attempted = false;
    bool ok = false;
    std::string reason;
    PdfiumApi api;
};

LoaderState& state() {
    static LoaderState s;
    return s;
}

// Binds every PDFium function the reader uses through `sym(name)`; false (with st.reason) when one is missing.
template <class Sym>
bool bind_symbols(LoaderState& st, const char* library_name, Sym sym) {
    PdfiumApi& api = st.api;
    std::string missing;
    auto need = [&](auto& slot, const char* name) {
        if (!missing.empty()) return;
        slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(sym(name));
        if (!slot) missing = name;
    };
    need(api.InitLibrary, "FPDF_InitLibrary");
    need(api.LoadMemDocument, "FPDF_LoadMemDocument");
    need(api.GetLastError, "FPDF_GetLastError");
    need(api.CloseDocument, "FPDF_CloseDocument");
    need(api.GetPageCount, "FPDF_GetPageCount");
    need(api.LoadPage, "FPDF_LoadPage");
    need(api.ClosePage, "FPDF_ClosePage");
    need(api.TextLoadPage, "FPDFText_LoadPage");
    need(api.TextCountChars, "FPDFText_CountChars");
    need(api.TextGetText, "FPDFText_GetText");
    need(api.TextClosePage, "FPDFText_ClosePage");
    need(api.PageCountObjects, "FPDFPage_CountObjects");
    need(api.PageGetObject, "FPDFPage_GetObject");
    need(api.ObjGetType, "FPDFPageObj_GetType");
    need(api.FormCountObjects, "FPDFFormObj_CountObjects");
    need(api.FormGetObject, "FPDFFormObj_GetObject");
    need(api.ImageGetPixelSize, "FPDFImageObj_GetImagePixelSize");
    need(api.ImageGetFilterCount, "FPDFImageObj_GetImageFilterCount");
    need(api.ImageGetFilter, "FPDFImageObj_GetImageFilter");
    need(api.ImageGetDataRaw, "FPDFImageObj_GetImageDataRaw");
    need(api.ImageGetBitmap, "FPDFImageObj_GetBitmap");
    need(api.BitmapGetBuffer, "FPDFBitmap_GetBuffer");
    need(api.BitmapGetWidth, "FPDFBitmap_GetWidth");
    need(api.BitmapGetHeight, "FPDFBitmap_GetHeight");
    need(api.BitmapGetStride, "FPDFBitmap_GetStride");
    need(api.BitmapGetFormat, "FPDFBitmap_GetFormat");
    need(api.BitmapDestroy, "FPDFBitmap_Destroy");
    if (!missing.empty()) {
        api = PdfiumApi();
        st.reason = "" + std::string(library_name) + " lacks " + missing;
        return false;
    }
    return true;
}

#ifdef _WIN32

std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return std::string();
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring absolute_folder(const std::wstring& folder) {
    std::wstring full(32768, L'\0');
    const DWORD n = GetFullPathNameW(folder.c_str(), static_cast<DWORD>(full.size()), full.data(), nullptr);
    full.resize(n > 0 && n < full.size() ? n : 0);
    if (full.empty()) full = folder;
    while (full.size() > 3 && (full.back() == L'\\' || full.back() == L'/')) full.pop_back();
    return full;
}

std::wstring executable_folder() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    path.resize(n < path.size() ? n : 0);
    const size_t cut = path.find_last_of(L"\\/");
    return cut == std::wstring::npos ? std::wstring() : path.substr(0, cut);
}

void load_library(LoaderState& st) {
    std::vector<std::wstring> folders;
    if (!st.dir.empty()) {
        const std::wstring dir = absolute_folder(widen(st.dir));
        folders.push_back(dir);
        folders.push_back(dir + L"\\bin");
    }
    const std::wstring exe = executable_folder();
    if (!exe.empty()) folders.push_back(exe);

    HMODULE lib = nullptr;
    for (const std::wstring& f : folders) {
        lib = LoadLibraryExW((f + L"\\pdfium.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (lib) break;
    }
    if (!lib) {
        std::string list;
        for (const std::wstring& f : folders) list += (list.empty() ? "'" : ", '") + narrow(f) + "'";
        st.reason = "pdfium.dll was not found (looked in " + (list.empty() ? std::string("no folder") : list) + "; name its folder with --pdfium-dir)";
        return;
    }
    std::wstring module_path(32768, L'\0');
    const DWORD pn = GetModuleFileNameW(lib, module_path.data(), static_cast<DWORD>(module_path.size()));
    module_path.resize(pn < module_path.size() ? pn : 0);
    PdfiumApi& api = st.api;
    api.path = narrow(module_path);

    if (!bind_symbols(st, "pdfium.dll", [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(lib, name)); })) return;
    api.InitLibrary();
    st.ok = true;
}

#else

void load_library(LoaderState& st) {
    std::vector<std::string> folders;
    if (!st.dir.empty()) {
        char* real = realpath(st.dir.c_str(), nullptr);
        const std::string dir = real ? std::string(real) : st.dir;
        if (real) std::free(real);
        folders.push_back(dir);
        folders.push_back(dir + "/lib");
    }
    char exe[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        std::string path(exe, static_cast<size_t>(n));
        const size_t cut = path.find_last_of('/');
        if (cut != std::string::npos) folders.push_back(path.substr(0, cut));
    }
    void* lib = nullptr;
    std::string loaded;
    for (const std::string& d : folders) {
        loaded = d + "/libpdfium.so";
        lib = dlopen(loaded.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (lib) break;
    }
    if (!lib) {
        lib = dlopen("libpdfium.so", RTLD_NOW | RTLD_LOCAL);   // the system's library folders
        loaded = "libpdfium.so";
    }
    if (!lib) {
        std::string list;
        for (const std::string& d : folders) list += (list.empty() ? "'" : ", '") + d + "'";
        st.reason = "libpdfium.so was not found (looked in " + (list.empty() ? std::string("no folder") : list) + " and the system library folders; name its folder with --pdfium-dir)";
        return;
    }
    st.api.path = loaded;
    if (!bind_symbols(st, "libpdfium.so", [&](const char* name) { return dlsym(lib, name); })) return;
    st.api.InitLibrary();
    st.ok = true;
}

#endif

}  // namespace

void set_pdfium_dir(const std::string& dir) {
    LoaderState& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.attempted) st.dir = dir;
}

const PdfiumApi* pdfium(std::string& why) {
    LoaderState& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.attempted) {
        st.attempted = true;
        load_library(st);
    }
    if (!st.ok) {
        why = st.reason;
        return nullptr;
    }
    return &st.api;
}

std::mutex& pdfium_lock() {
    static std::mutex m;
    return m;
}

}  // namespace bfuzed
