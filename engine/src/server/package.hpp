#pragma once
// A package of the program (.zip, .tar.gz) as an update reads it. Its last file, Program/<version>/package.json, is signed and lists all others: size, SHA-256, and where in the package the packed bytes of each one
// lie. So a version can be put together from the few parts of a package in which something differs, wherever they come from: fetched piece by piece from the page of the release, or read out of a package that
// somebody has brought along.
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "util/signature.hpp"

namespace bfuzed {
struct PackagePart {                                          // a stretch of the package that holds files which change together: "base", "engine", "studio" ...
    std::string id, sha256;
    uint64_t at = 0, bytes = 0;                               // in the package
};

struct PackageFile {
    std::string path, sha256, part;                           // path: from the root of the program's folder, with '/'
    uint64_t bytes = 0;
    uint64_t at = 0, packed = 0;                              // in its part
    bool deflated = true;                                     // else it lies there as it is
    std::vector<uint64_t> pieces;                             // of a large file: the packed sizes of pieces that can be unpacked one by one, each `piece` bytes long but the last; empty: it is one
    bool run = false;                                         // a program (Linux)
};

struct VersionNews {                                          // what a version has brought
    std::string version, date;
    std::vector<std::string> news;
};

struct PackageList {
    std::string version, date, system, edition;               // "windows-x64" / "linux-x64"; "windows", "studio", "linux"
    std::string from;                                         // the oldest version that can put this one in place by itself
    int needs_windows = 0;                                    // build number; 0: none
    std::string needs_glibc;                                  // empty: none
    std::vector<std::string> news;
    std::vector<VersionNews> history;                         // this version and those before it, the newest first
    uint64_t piece = 0;
    std::vector<PackagePart> parts;
    std::vector<PackageFile> files;
    std::string file;                                         // package.json as it came, with its signature
    const PackagePart* part(const std::string& id) const;
};

// The content of package.json to a list. False with `err`, a sentence for the user.
bool read_package_list(const std::string& file, const std::vector<std::string>& withdrawn, PackageList& out, std::string& err);
// Where the list lies, from the last bytes of a package (4 KB are enough). False: this is no package of the program.
struct ListPlace { uint64_t at = 0, packed = 0, bytes = 0; };
bool find_package_list(std::string_view end, ListPlace& where);
bool unpack_list(std::string_view packed, const ListPlace& where, std::string& file, std::string& err);
// The list of a package that lies on this computer.
bool open_package(const std::string& path, const std::vector<std::string>& withdrawn, PackageList& out, std::string& err);

// Files of the version that is here already, by their SHA-256: what a new version has in common with it does not have to be fetched.
using Known = std::map<std::string, std::string>;             // SHA-256 -> path on this computer
// The parts that are needed besides `known`, in the order of the package.
std::vector<std::string> parts_needed(const PackageList& l, const Known& known);
uint64_t unpacked_bytes(const PackageList& l, const Known& known);                            // room that the new version takes besides

struct PartPlace { std::string path; uint64_t at = 0; };      // where a part lies on this computer: a file of its own, or a stretch of a package
// Lays the version out in the folder `to`, as versions.hpp expects it: Program/<version>/... without its first two folders, the files of the root in top/, package.json. Every file is compared with the list, also those
// that are taken from `known`; everything is on the drive when it returns. Goes on where it was cut off. `progress`: 0 to 1; false ends it. Files of Models/ are the user's and are left out.
bool put_together(const PackageList& l, const Known& known, const std::map<std::string, PartPlace>& parts, const std::string& to, const std::function<bool(double)>& progress, std::string& err);

std::string this_system();                                    // "windows-x64", "linux-x64"
// What this computer lacks for it, as a sentence; empty: nothing.
std::string lacks(const PackageList& l);

}  // namespace bfuzed
