#pragma once
// Finds and loads pdfium.dll at run time and resolves the C functions of PDFium's public API that the document reader uses.
// The prototypes below are those of PDFium's public headers (fpdfview.h, fpdf_text.h, fpdf_edit.h); the handles are opaque pointers.
#include <mutex>
#include <string>

namespace bfuzed {
struct PdfiumApi {
    using Doc = void*;
    using Page = void*;
    using TextPage = void*;
    using PageObject = void*;
    using Bitmap = void*;

    void (*InitLibrary)() = nullptr;
    Doc (*LoadMemDocument)(const void* data, int size, const char* password) = nullptr;
    unsigned long (*GetLastError)() = nullptr;
    void (*CloseDocument)(Doc) = nullptr;
    int (*GetPageCount)(Doc) = nullptr;
    Page (*LoadPage)(Doc, int index) = nullptr;
    void (*ClosePage)(Page) = nullptr;
    TextPage (*TextLoadPage)(Page) = nullptr;
    int (*TextCountChars)(TextPage) = nullptr;
    int (*TextGetText)(TextPage, int start, int count, unsigned short* out) = nullptr;   // UTF-16 units written, terminator included
    void (*TextClosePage)(TextPage) = nullptr;
    int (*PageCountObjects)(Page) = nullptr;
    PageObject (*PageGetObject)(Page, int index) = nullptr;
    int (*ObjGetType)(PageObject) = nullptr;                                             // image 3, form 5
    int (*FormCountObjects)(PageObject) = nullptr;
    PageObject (*FormGetObject)(PageObject, unsigned long index) = nullptr;
    int (*ImageGetPixelSize)(PageObject, unsigned int* w, unsigned int* h) = nullptr;   // true = ok
    int (*ImageGetFilterCount)(PageObject) = nullptr;
    unsigned long (*ImageGetFilter)(PageObject, int index, void* buffer, unsigned long len) = nullptr;
    unsigned long (*ImageGetDataRaw)(PageObject, void* buffer, unsigned long len) = nullptr;   // null buffer: asks for the size
    Bitmap (*ImageGetBitmap)(PageObject) = nullptr;
    void* (*BitmapGetBuffer)(Bitmap) = nullptr;
    int (*BitmapGetWidth)(Bitmap) = nullptr;
    int (*BitmapGetHeight)(Bitmap) = nullptr;
    int (*BitmapGetStride)(Bitmap) = nullptr;
    int (*BitmapGetFormat)(Bitmap) = nullptr;                                            // 1 gray, 2 BGR, 3 BGRx, 4 BGRA
    void (*BitmapDestroy)(Bitmap) = nullptr;

    std::string path;   // the library file that was loaded (UTF-8)
};

// Names the folder to look in first (the value of --pdfium-dir; empty = only the executable's folder). Only the first load uses it.
void set_pdfium_dir(const std::string& dir);

// The loaded library, or null with the reason in `why`. The first call loads it (one attempt per process); the outcome is kept.
const PdfiumApi* pdfium(std::string& why);

// PDFium is not thread-safe: every use of it happens under this one mutex.
std::mutex& pdfium_lock();

}  // namespace bfuzed
