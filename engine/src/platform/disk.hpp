#pragma once
// Files and drives for whoever writes large files and must not lose them: around the file cache, with their room taken at the start, given their name in one step. Paths are UTF-8, and may be longer than 260
// characters on Windows.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace bfuzed::disk {
enum class Trouble {
    None,
    NotThere,                                                 // the file or its folder
    DriveGone,                                                // unplugged, a network that is away, a device that fails
    Full,
    NoRight,                                                  // also a drive that is write-protected
    InUse,                                                    // another program holds the file
    Exists,
    TooLarge,                                                 // for the file system
    Name,                                                     // too long, or with characters that this system does not take
    Other,
};

struct Error {
    Trouble trouble = Trouble::None;
    std::string detail;                                       // the words of the system
    explicit operator bool() const { return trouble != Trouble::None; }
};

inline constexpr size_t kPage = 4096;                         // places, lengths and addresses of File::read and File::write are multiples of it

// Memory for them.
struct FreePages {
    void operator()(uint8_t* p) const;
};
using Pages = std::unique_ptr<uint8_t, FreePages>;
Pages pages(size_t bytes);                                    // empty: there is no memory

class File {
public:
    enum class Mode {
        Read,                                                 // others may do with it what they like
        Change,                                               // it is there; nobody else writes it meanwhile
        Create,                                               // it is not there yet
    };
    File() = default;
    ~File() { close(); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    // A link is not followed when the file is to be written: it could lead out of the folder.
    bool open(const std::string& path, Mode mode, Error& e);
    void close();
    bool is_open() const { return handle_ != kNone; }
    bool size(uint64_t& bytes, Error& e) const;
    bool set_size(uint64_t bytes, Error& e);                  // the file gets this size, and its room on the drive with it where the file system can do that
    bool write(uint64_t at, const void* data, size_t n, Error& e);
    bool read(uint64_t at, void* to, size_t n, size_t& got, Error& e) const;                  // `got` is less than n only at the end of the file
    bool flush(Error& e);                                     // what was written is on the drive, not only on its way

private:
    static constexpr intptr_t kNone = -1;
    intptr_t handle_ = kNone;
};

struct Drive {
    std::string root;                                         // "D:\", "/home"
    std::string id;                                           // the same for two paths on the same drive, whatever they are called
    std::string mark;                                         // of the drive itself: another one when another drive is there the next time. Empty: this file system does not tell
    std::string system;                                       // "NTFS", "ext4"
    bool network = false;
    uint64_t total = 0, free = 0;                             // for this user
    uint64_t largest_file = ~0ull;                            // that the file system can hold
};
// Of a path that need not be there yet: that of the nearest folder which is.
bool drive_of(const std::string& path, Drive& d, Error& e);

bool there(const std::string& path);                          // a file or a folder
bool file_info(const std::string& path, uint64_t& bytes, uint64_t& changed, Error& e);       // `changed`: a number that is another one after every change. False: it is no file
bool make_folder(const std::string& path, Error& e);          // with those above it
bool remove(const std::string& path, Error& e);               // one file; a link goes, never what it leads to. Not there: true
// `from` gets the name `to`, on the same drive, in one step. Without `replace` a file of that name stays and it is an error; with it that file gives way.
bool rename(const std::string& from, const std::string& to, bool replace, Error& e);
bool link(const std::string& there, const std::string& also, Error& e);                       // one more name for the same data
bool save(const std::string& path, std::string_view text, Error& e);                          // a small file, whole and on the drive, or the old one stays
bool load(const std::string& path, size_t most, std::string& text, Error& e);
bool append(const std::string& path, std::string_view text, Error& e);                        // and on to the drive

std::string full_path(const std::string& path);               // from the root, without "." and ".."
std::string join(const std::string& folder, const std::string& name);
std::string parent(const std::string& path);                  // the folder it lies in; that of a root is the root itself
size_t longest_path();                                        // characters of a full path that every program on this system can open

}  // namespace bfuzed::disk
