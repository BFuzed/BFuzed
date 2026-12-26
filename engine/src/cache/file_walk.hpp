#pragma once
// A model file, read by several threads at once: what a start waits for.
//
// WalkFile is one open file; any number of threads read from it, each with a Reader of its own that waits for its own reads. There are two ways:
//   kept     Through the memory that the system has to spare. What lies there from an earlier start comes from there: twice as fast as from a quick drive, twenty times as fast as from a slow one. The rest is
//            asked for in whole pieces and comes as fast as the drive gives it, and it stays there for the next start. That memory counts as free: whoever needs it gets it.
//   around   From the drive into the caller's memory and nowhere else: for a model whose weights lie in RAM themselves (they would be there twice), for a file that is too large to be kept, and to read
//            something again that was damaged in memory: opening a file in this way makes Windows forget what it holds of it. A file system that does not know this way gives the file through the memory.
//
// walk_file() goes over stretches of a file with several threads. Each reads the next piece into memory that the caller names, hands it to the caller at once (who takes its checksum, copies it to the card or in
// RAM), and goes on with another one: so the drive, the processor and the bus work at the same time, and the drive always has many reads to do.
//
// load_progress hears of every piece, and a start that nobody wants any more ends before the next one, or in the middle of a read that hangs: a drive that says nothing for two minutes counts as gone.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed {
class WalkFile {
public:
    static constexpr uint32_t kPage = 4096;

    WalkFile();
    ~WalkFile();
    WalkFile(const WalkFile&) = delete;
    WalkFile& operator=(const WalkFile&) = delete;
    bool open(const std::string& path, bool keep, std::string& err);
    uint64_t size() const;
    bool keeps() const;

    class Reader {
    public:
        explicit Reader(const WalkFile& f);
        ~Reader();
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;
        // Kept: the bytes are wanted soon. The system fetches what it does not have in one go. (Around the cache there is nothing to do.)
        void ask(uint64_t at, uint32_t bytes);
        // `bytes` from `at` on into `to`. Around the cache all three are whole pages. `got` is less at the end of the file only.
        bool read(uint64_t at, void* to, uint32_t bytes, uint32_t& got, std::string& err);

    private:
        struct Impl;
        std::unique_ptr<Impl> p_;
    };

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// The system fetches a file into its spare memory, on a thread of its own, so that whoever reads it later in the usual way does not wait for the drive. Nothing is said about a file that is not there. A folder: the
// files in it that are larger than a megabyte. Not from a drive that turns: two files at a time make it seek.
void fetch_ahead(const std::string& path);
// The same for the program's own file. Its kernels are in it, 75 MB, and the driver reads each of them where it is first used, in small runs that would stand behind the large ones of a model.
void fetch_program();

// Whether a start reads `path` through the memory (and leaves it there). Never without room for `bytes`, what it reads in all, beside `ram`, what it takes for itself. From a quick drive only when the file lies
// there already, or when so much memory holds nothing at all: what is full of other files has to be taken from them page by page, and that takes longer than the drive does.
bool worth_keeping(const std::string& path, uint64_t bytes, uint64_t ram);

struct FileStretch { uint64_t at = 0, bytes = 0; };
struct FilePiece {                                            // a run of wanted bytes
    uint64_t at = 0;
    uint32_t bytes = 0;
    const uint8_t* data = nullptr;
    int thread = 0;
};

constexpr uint32_t kWalkPiece = 8u << 20;                     // one read of the drive
constexpr uint32_t kWalkRoom = kWalkPiece + WalkFile::kPage;  // a piece that does not begin on a page takes one more
constexpr int kWalkThreads = 12;                              // 96 MB on their way: busy drives, and those with many channels, want that much

struct WalkHands {                                            // each is called by the thread it is about
    std::function<uint8_t*(int thread, std::string& err)> room;            // kWalkRoom bytes, on a page, for what the thread reads next; null: `err` says why not
    std::function<bool(const FilePiece& piece, std::string& err)> take;    // it is there, and stays as it is until the thread asks for room again. Between two calls of room there may be several
};
// Every byte of the stretches once, in about their order; they do not overlap. From a drive that turns two threads read, however many there may be. False with the first error of any thread; none of them works
// any more then.
bool walk_file(const std::string& path, bool keep, const std::vector<FileStretch>& stretch, int threads, const WalkHands& hands, std::string& err);

}  // namespace bfuzed
