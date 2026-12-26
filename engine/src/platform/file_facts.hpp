#pragma once
// What the system knows about files, folders and drives, beyond std::filesystem: which data a name leads to, whether a file is still being written and how much of it is there, links, files that lie only in a
// cloud, and why something cannot be reached. Paths are UTF-8 and may be of any length.
//
// Every one of these may wait for a drive that sleeps or for a computer in the network that is gone, for a minute and more: they are called on threads that nobody waits for without an end.
#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace bfuzed::files {
enum class Trouble {
    None,
    NotThere,                                                 // the drive is there, the file or folder is not
    Away,                                                     // the drive is not connected, or has no disk in it
    NoAnswer,                                                 // the computer in the network does not answer
    NoRight,
    Held,                                                     // another program has it, and lets nobody in
    Full,
    Other,
};
Trouble last_trouble();                                       // of the last call of the system on this thread
std::string last_words();                                     // its words: "The process cannot access the file ... (32)"
// "error 32: The process cannot access the file ...", for the text of a failure: the number comes first, the clean copy of the log keeps it and leaves the words out (util/clean_text.hpp).
std::string system_error(const std::error_code& error);

// As the system wants a path: with the prefix for long ones where it needs one (Windows, from 248 characters on). For the calls of the system, and for a program that is started.
std::string for_system(const std::string& path);
// As a person typed, pasted or dragged it: without quotation marks and blanks around it, "file://" and "~/", with the separators of the system, without a last one, whole. Empty: this is no path.
// `from`: the folder that relative ones count from, on a command line current_folder(); without it they are no paths.
std::string understood(std::string_view typed, const std::string& from = {});
std::string current_folder();                                 // the one in which the program was started
std::string folder_of(const std::string& path);               // "D:\x" of "D:\x\y"; of a root itself: empty
std::string name_of(const std::string& path);
std::string join(const std::string& folder, const std::string& name);
bool same_path(const std::string& a, const std::string& b);   // as the system compares names: on Windows without case
bool inside(const std::string& path, const std::string& folder);                           // or the folder itself

// ---- files ----

struct DataId {                                               // the data itself: two names with the same one are one file
    uint64_t volume = 0;
    std::array<uint8_t, 16> id{};
    auto operator<=>(const DataId&) const = default;
    explicit operator bool() const { return volume != 0 || id != std::array<uint8_t, 16>{}; }
};

struct Facts {
    bool folder = false, file = false;
    bool read_only = false;
    bool cloud = false;                                       // only its name is here; whoever opens it fetches it
    uint64_t bytes = 0;
    uint64_t time = 0;                                        // of the last write; only for comparing
    uint32_t names = 1;                                       // that lead to this data
    DataId data;
};
Trouble facts(const std::string& path, Facts& out);           // of what the path leads to, links are followed
bool is_link(const std::string& path);                        // the last part of the path is one
// The first link on the way from `folder` (without it) to `path`; empty: there is none.
std::string link_between(const std::string& folder, const std::string& path);
std::string real_path(const std::string& path);               // where the links on the way lead to; empty: nowhere
double seconds_since(uint64_t time);                          // Facts::time, by the clock of this computer

struct Entry {
    std::string name;
    bool folder = false, link = false;
    bool hidden = false;                                      // or of the system, or its name begins with a dot
    bool cloud = false;
    uint64_t bytes = 0, time = 0;                             // of a link: not known (0)
};
Trouble list(const std::string& folder, std::vector<Entry>& out);

// Reads parts of a file. While it is open everybody else may go on reading, writing, renaming and deleting it.
class Reader {
public:
    Reader() = default;
    ~Reader() { close(); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    Trouble open(const std::string& path);                    // Held: a program that writes it lets nobody in
    bool read(uint64_t at, void* to, size_t n);
    void close();

private:
#ifdef _WIN32
    void* h_ = nullptr;
#else
    int fd_ = -1;
#endif
};

enum class Writer { Nobody, Somebody, Unknown };
Writer writer(const std::string& path);                       // is it open for writing somewhere?
// How many bytes of the file have really been written, from its beginning on. Copying takes all of the room first on Windows, so the size says nothing. Never waits for whoever holds the file.
uint64_t written(const std::string& path, uint64_t bytes);

// ---- what changes something ----

Trouble make_folder(const std::string& path);                 // with those above it. None as well when it is there
// Deletes exactly these files, all of them or none. Only names of files, never through a link; one that anybody has open stays (Held). `data`: what they have to be, so that nothing else goes that has taken the name
// meanwhile (empty ones are not compared). `which`: the one that is in the way.
Trouble erase(const std::vector<std::string>& paths, const std::vector<DataId>& data, std::string& which);
Trouble erase_empty(const std::string& folder);               // a folder with nothing in it; any other stays
// Another name on the same drive. A file that has the name already stays, and this one, too.
enum class Renamed { Yes, OtherDrive, Exists, No };
Renamed rename(const std::string& from, const std::string& to, Trouble& t);

// Reads or writes a file in large pieces around the cache of the system: what is read comes from the drive, and nothing else has to leave the memory for it. Places, lengths and the memory are multiples of 4,096;
// only the last piece may be shorter.
class RawFile {
public:
    static constexpr size_t kPiece = 8u << 20;

    RawFile() = default;
    ~RawFile() { close(); }
    RawFile(const RawFile&) = delete;
    RawFile& operator=(const RawFile&) = delete;
    Trouble open(const std::string& path);                    // for reading
    Trouble change(const std::string& path, bool fresh);      // for writing; `fresh`: a new one, else the one that is there
    bool read(uint64_t at, void* to, size_t n, size_t& got);  // got < n only at the end of the file
    bool write(uint64_t at, const void* from, size_t n);
    bool size(uint64_t bytes);                                // gives the file this length
    bool flush();                                             // all of it is on the drive
    void close();

    static uint8_t* memory(size_t n);                         // on a page of its own; null: there is none
    static void give_back(uint8_t* p);

private:
#ifdef _WIN32
    void* h_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// Shows a file, or a folder, in the file manager of this computer. False: there is none.
bool show(const std::string& path);

// ---- drives ----

struct Drive {
    std::string root;                                         // "D:\", "\\nas\ai\", "/media/x"
    std::string name;                                         // for people: "D:", "\\nas\ai", "/media/x"
    std::string system;                                       // "NTFS", "ext4"
    std::string id;                                           // tells it from another one with the same letter
    bool network = false;
    bool tells = true;                                        // of every change in its folders (another computer's changes may never be heard of)
    std::optional<uint64_t> free, total;
    uint64_t largest = 0;                                     // bytes a file may have at the most; 0: no limit that matters
};
std::string drive_root(const std::string& path);              // by the path alone; asks no drive on Windows, on Linux the table of the mounts
Trouble drive(const std::string& path, Drive& out);
bool on_another_computer(const std::string& path);            // by the path alone, as drive_root
enum class DriveKind { Unknown, Disk, Ssd, Nvme };
DriveKind drive_kind(const std::string& path);                // how fast it may be: turning, SSD, SSD on its own lanes
std::vector<std::string> drive_roots(bool here_only = false);                                // of this computer, without asking any of them; here_only: none that lies on another one

}  // namespace bfuzed::files
