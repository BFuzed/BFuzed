#pragma once
// What the rules between settings (config/option_rules.hpp) have to know of the disks of this computer: whether FFmpeg and PDFium are there, how much room the prompt cache has. Nothing is loaded for it.
#include <string>

namespace bfuzed {
// The release of the FFmpeg libraries that the engine would find ("7"): in this folder, beside the engine, on the PATH (Linux: in the folders of the system). Empty: there is none.
std::string ffmpeg_release(const std::string& folder);
// Whether the engine would find PDFium: in this folder or beside itself.
bool pdfium_there(const std::string& folder);
int gpu_series(const std::string& name);                      // "RTX 5090": 50, "RTX 6000 Ada Generation": 40. 0: BFuzed does not run on it

struct DiskRoom { double free = -1, used = -1; std::string drive; };                              // GB of 2^30: free on the disk of this folder, and what lies in the folder. Negative: not known
DiskRoom disk_room(const std::string& folder);

}  // namespace bfuzed
