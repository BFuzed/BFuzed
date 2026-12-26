#pragma once
// The one configuration of the engine: the command line, its checks and what follows from it.
//
//   parse_args(argc, argv, cfg, err)     the command line -> cfg
//   finalize_and_validate(cfg, err)      refuses values and combinations that make no sense, with a message, and fills cfg.derived
#include <cstdint>
#include <string>
#include <vector>

#include "kv/kv_form.hpp"
#include "memory/memory_contract.hpp"
#include "sampler.hpp"
#include "serve/thinking_budget.hpp"

namespace bfuzed::config {
// ---------------------------------------------------------------------------------------------------------------------
// Choices
// ---------------------------------------------------------------------------------------------------------------------

// The drafter of the speculative loop.
// Auto (the default of --spec) is a request, not a drafter: the start-up picks DFlash2 or None (config/spec_auto.hpp).
enum class DraftKind : uint8_t { None = 0, Mtp = 1, DFlash2 = 2, Auto = 3 };

// PLE reader (--ple-io).
enum class PleIoMode : uint8_t { Auto = 0, Mmap = 1, Direct = 2 };

// Scheduling of the decode feeder and PLE I/O threads (--host-priority).
enum class HostPriority : uint8_t { Normal = 0, Off = 1, High = 2 };

// What the process does. Exactly one (the parser refuses to combine them).
inline constexpr int kMostParallel = 64;                       // --parallel of the model family that takes the most

enum class RunMode : uint8_t {
    Generate = 0,            // --prompt, --prompt-file: one reply
    Chat = 1,                // --chat, and what the program does when nothing else is asked
    Serve = 2,               // --serve
    TokenizeOnly = 3,        // --tokenize-only
};

// Chat template controls
enum class Thinking : uint8_t { Unset = 0, Off = 1, On = 2 };
enum class ReasoningEffort : uint8_t { Unset = 0, Off = 1, Low = 2, High = 3, Xhigh = 4, Medium = 5 };   // the MoE model has no medium
const char* effort_name(ReasoningEffort e);                    // "" for Unset

// ---------------------------------------------------------------------------------------------------------------------
// Options (their names on the command line in the comments)
// ---------------------------------------------------------------------------------------------------------------------
// A path that the command line did not give is filled by parse_args. What belongs to a model lies beside its file, wherever that is.
struct Paths {
    std::string models_dir;              // --models-dir: holds one folder for each model (default Models, see default_path())
    std::string model;                   // --model <path|name> (default: the only model under models_dir)
    std::string model_sidecar;           // a checksum file for a model that carries none (empty = the model file itself, else <model>.f16sum)
    bool no_checksums = false;           // --no-checksums: ignore the checksums (no integrity check, no scrub)
    std::string ple;                     // --ple (default: the only *-PLE.bfuzed beside the model)
    std::string tokenizer;               // --tokenizer (default: tiktoken.model beside the model)
    std::string dflash;                  // --model-draft: the drafter's .safetensors file (default: the only *-DFlash2.safetensors beside the model)
    // What the model choice found when no usable --model path was given (check_input_files turns it into the start-up error).
    std::vector<std::string> model_choices;   // the model files found (several and no --model; --model <name> that matched several or none)
    bool model_ambiguous = false;        // model_choices holds several candidates and none was chosen: the start is refused (exit code 2)
    std::string model_search_dir;        // no model at all: the folder that was searched
    std::string model_name_given;        // --model <name> that is not a file and did not match exactly one model file
    std::string draft_vocab;             // the words the drafter guesses from: data/draft_vocab_32k.i32
    std::string generation_config;       // --generation-config (default data/generation_config.json; "none": no file): the sampling defaults
    bool generation_config_given = false; // it was named on the command line: a file that is not there is then an error
};

enum class FastMode { Auto, On, Off };
struct ModelConfig {
    int max_seq_len = 32768;              // --ctx-size
    bool max_seq_given = false;           // it was on the command line
    KvForms kv{KvForm::Bfuzed16, KvForm::Bfuzed16};      // --kv FORM or KEYS/VALUES (kv/kv_form.hpp), for both model families
    FastMode fast_decode = FastMode::Auto;               // --fast-decode auto|on|off: a reply's products in 8 bits, for Muse Glimmer's compressed files (auto: those of fewer than 5 bits, on cards of the series 30)
    std::vector<std::string> lora;        // --lora PATH[:SCALE] (repeatable): PEFT adapters merged into the weights
    std::string lora_cache_dir;           // --lora-cache-dir: where a merged pack for routed-expert adapters is kept (empty = next to the model)
    int prompt_hint = 0;                  // not a CLI option: prompt length known before init (0 = unknown). Set by the caller.
};

struct ExpertConfig {                     // exclusive VRAM / pinned-RAM tiers with frequency eviction, always
    MemSpec vram;                         // --vram <GB|P%>: ceiling on what the engine allocates on the card (unset = free minus a margin)
    MemSpec peer_vram;                    // --peer-vram <GB|P%>: ceiling on what the second GPU's expert tier takes on its card (unset = free minus a margin)
    MemSpec ram;                          // --ram <GB|P%>: ceiling on what the engine takes from host RAM (unset = available minus the reserve)
    MemSpec ram_reserve;                  // --ram-reserve <GB|P%>: RAM kept available for the system (unset = 5 % of the machine's RAM, 1.5 .. 8 GB)
    bool dynamic_ram = false;             // --dynamic-ram [on|off]: RAM chunks go back to the system when it runs short and come again when there is room
    bool dynamic_ram_given = false;       // it was on the command line; else: on, unless --ram names a size, which is then kept
    bool gives_ram_back() const { return dynamic_ram_given ? dynamic_ram : !ram.given; }
    bool dynamic_vram = false;            // --dynamic-vram [on|off]: the pool can give segments back to the driver and take them again
    std::string gpu;                      // --gpu auto | N | A,B (empty = auto); the second card is an expert tier
};

struct PrefillConfig {
    int chunk = 16384;                    // --batch-size N (max chunk tokens)
    FastMode fast = FastMode::Auto;       // --fast-prefill auto|on|off: a prompt's products in 8 bits, for Muse Glimmer's compressed files (auto: those of fewer than 5 bits)
};

struct PleConfig {
    size_t cache_rows = 1048576;          // --ple-cache-mb M (M * 4096 rows; 256 B per row)
    PleIoMode io = PleIoMode::Auto;       // --ple-io mmap|direct|auto
#ifdef _WIN32
    uint32_t inflight = 256;              // reads under way at once (1..1024)
#else
    uint32_t inflight = 1024;             // (Linux gets the more out of a drive the more of them there are)
#endif
};

struct LogConfig {
    bool verbose = false;                 // --verbose, or --log-level debug
    std::string level;                    // --log-level error|warning|info|debug: how much is shown in the terminal; empty: as usual
    bool record = false;                  // --log-file: the run is written to a file
    std::string file;                     // --log-file <path>; empty: a file of its own in the folder of the logs
    std::string folder;                   // --logs-dir (empty: logs beside the program)
};

// Integrity scrub (memory/integrity_scrub.hpp): while the engine runs, a CRC32C of the experts in RAM and on the card, the dense weights and the PLE row
// cache against the checksums of the model.
struct ScrubConfig {
    bool enabled = true;                  // --scrub on|off
    double ram_pass_s = 60.0;             // wall time one pass over the weights in RAM takes, in seconds [1, 600]
    int gpu_slices_per_s = 250;           // expert slots or dense slices on the card that are checked in a second [10, 20000]
    int gpu_blocks = 36;                  // thread blocks of one slice [1, 36] (wide and short: a long narrow slice holds SMs the decode needs)
};

struct HostConfig {
    HostPriority priority = HostPriority::Normal;   // --host-priority off|normal|high (never realtime)
};

// What the command line set of the sampling. The rest comes from the generation config file (file < flag < request).
struct SamplingGiven {
    bool temp = false, top_p = false, top_k = false, presence = false;                    // by an option of its own or by --sampling
    bool seed = false;                    // --seed: without it every reply draws its own
};

struct ServerConfig {
    std::string home;                     // --home: the folder that holds Models and UserData (empty: beside the program, util/folders.hpp)
    bool open = false;                    // --open: the interface opens in the browser as soon as the server is there
    long long owner = 0;                  // --owner: the process that this server belongs to; it ends in order when that one has gone (0: nobody)
    std::string host = "127.0.0.1";       // --host
    int port = 8816;                      // --port (1..65535)
    bool port_given = false;              // it was on the command line: no other one is taken in its place
    bool port_auto = false;               // --port auto: the next free one, without asking
    bool web = true;                      // --ui on|off: the interface; off: the server answers programs and its own API only
    std::string api_key;                  // --api-key / --api-key-file: empty = no authentication
    std::vector<std::string> cors_origins; // --cors-origins (repeatable)
    int parallel = 0;                     // --parallel auto|N (1..8; Muse Glimmer 1..64): requests decoded at once; 0 = auto (every slot: every ready request runs); 1 = the single-sequence path only
    int queue_max = 64;                   // --queue-max: requests that may wait for the engine (1..4096)
    bool metrics = false;                 // --metrics: serve /metrics
    bool client_sampling = true;          // --client-sampling use|ignore: whether the sampling values of a request count, or the server's for all of them
    std::string prompt_cache_dir;         // --prompt-cache-dir: the disk tier's folder (empty = a prompt_cache folder next to the executable)
    std::string ffmpeg_dir;               // --ffmpeg-dir: where video input looks for FFmpeg's shared libraries first (empty: the executable's folder, then PATH)
    std::string pdfium_dir;               // --pdfium-dir: where PDF documents look for pdfium.dll first (empty: the executable's folder)
    MemSpec prompt_cache_disk;            // --prompt-cache-disk <GB|P%>: the disk tier's size, P% of the drive's free space (not given = auto: the smaller of 5 GB and 5 % of it)
    bool prompt_cache_disk_off = false;   // --prompt-cache-disk 0: no disk tier
    int prompt_cache_min_tokens = 8192;   // --prompt-cache-min-tokens: shorter prompts are neither stored nor looked up (>= 512)
    MemSpec prompt_cache_ram;             // --prompt-cache-ram <GB|P%>: RAM the prompt cache's RAM tier may hold (not given = auto)
    bool prompt_cache_ram_off = false;    // --prompt-cache-ram 0: no RAM tier
    int prompt_cache_ram_min_tokens = 2048;   // --prompt-cache-ram-min-tokens: shorter prompts are neither kept in RAM nor looked up (>= 512)
    std::string embd_pooling;             // --pooling mean|last: how /v1/embeddings reduces the final hidden rows of an input; empty: nobody has chosen, the mean
    std::string vision = "off";           // --vision off|dynamic|cpu|<gpu index>: where pictures and videos are encoded (off: they are refused)
    int video_max_tokens = 12288;         // --video-max-tokens: merged tokens of one video over all its frames
    std::vector<std::string> image_url_hosts;   // --image-url-host HOST[:PORT] (repeatable): http(s) hosts a remote client may name
    std::vector<std::string> image_dirs;        // --image-dir DIR (repeatable): directories a remote client may name files under
    bool image_remote_only = false;       // --image-remote-only: every client counts as remote for image and video sources
    int reasoning_budget_tokens = 0;      // --reasoning-budget: the thinking budget of a request that names none (0: none; -1 on the command line)
    AnswerRoom answer_room;               // --answer-room auto|N: output tokens a thinking reply keeps for its answer
    std::string alias;                    // --alias: the model's name in the API (empty = the product's model name)
    int max_payload_mib = 0;              // --max-payload-mib: the largest request body (0 = the default, 64)
    bool behind_server = false;           // --behind-server: this process is the engine behind a server, which sends the client's address and does the CORS headers
};

struct PromptConfig {
    std::string text;                     // --prompt / --prompt-file
    bool given = false;                   // one of them was on the command line
    bool raw = false;                     // --raw: do not wrap in the chat template
};

struct GenerateConfig {
    int max_tokens = -1;                  // --max-tokens N (>= 0); -1: a reply runs until the model ends it or the context is full
};

struct ChatConfig {
    Thinking enable_thinking = Thinking::Unset;           // --reasoning on|off
    ReasoningEffort reasoning_effort = ReasoningEffort::Unset; // --reasoning-effort xhigh|high|low|off
    bool preserve_thinking = true;        // not a CLI option (chat template default)
    std::string system_prompt;            // --system-prompt
};

// The drafter
struct DraftConfig {
    DraftKind kind = DraftKind::Auto;     // --spec auto|none|mtp|dflash2
    int draft_vocab_size = 32768;         // --draft-vocab-size (0 = every word)
    int k_max = 7;                        // --draft-max 1..7: the most tokens it guesses at once
    int suffix_draft = 3;                 // --suffix-draft: prompt lookup beside the drafter, an earlier repeat of at least N tokens (0 = off)
};

// ---------------------------------------------------------------------------------------------------------------------
// Derived values. Filled ONLY by finalize_and_validate(). Engine code reads these, never the raw option/env.
// ---------------------------------------------------------------------------------------------------------------------
struct Derived {
    int spec_k_max = 7;                   // largest number of draft tokens in a window
    bool scrub_enabled = true;            // integrity scrub on (--scrub)
};

// ---------------------------------------------------------------------------------------------------------------------
// The one configuration
// ---------------------------------------------------------------------------------------------------------------------
struct EngineConfig {
    RunMode mode = RunMode::Generate;
    bool show_help_json = false;          // --help-json: the table of all options as JSON instead (config/option_table.hpp)
    bool show_help = false;               // --help / -h: print usage_text() and exit 0 (parse_args sets it, nothing else is validated)
    std::string help_word;                // --help <word>: the options that have to do with it; "all": every option
    bool show_version = false;            // --version: print the product name and version and exit 0
    std::string config_path;              // --config: a configuration file with the models to serve (main reads it; see config_file.hpp)
    std::vector<std::string> given;       // the options of the command line, as written

    Paths paths;
    ModelConfig model;
    ExpertConfig experts;
    PrefillConfig prefill;
    DraftConfig draft;
    PleConfig ple;
    HostConfig host;
    LogConfig log;
    ScrubConfig scrub;
    ServerConfig server;
    PromptConfig prompt;
    GenerateConfig gen;
    ChatConfig chat;
    SamplingParams sampling;              // --sampling preset, then --temp / --top-p / ... override it (--seed too)
    SamplingGiven sampling_given;         // what the command line set of it

    Derived derived;                      // filled by finalize_and_validate
};

// ---------------------------------------------------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------------------------------------------------

// The text of --help: one page; with "all" every option, with another word those that have to do with it.
std::string usage_text(const std::string& word = "");
std::string help_json();                    // --help-json: every option with all that is known of it (config/option_table.hpp)

// The directory of the running executable (no trailing separator); "." when it cannot be determined.
std::string exe_directory();

// The default location of an input file: `rel` (for example "Models") under the executable's directory, else under its
// parent directory (the source tree layout: engine/ next to models/ and data/). When neither exists the first candidate is returned,
// so that an error message names a concrete place.
std::string default_path(const std::string& rel);

// The model, PLE table and tokenizer (and, for a drafted run, the drafter files) must exist. False with a message that names the
// missing file and the option that sets it. When several models are there and none was chosen the message lists them
// (cfg.paths.model_ambiguous: the process exits with code 2).
bool check_input_files(const EngineConfig& cfg, std::string& err);

// What to say when the choice of the model did not end in one file: several are there and none was named, or the name fits several or none ("" = it did).
std::string model_choice_message(const Paths& p);

// Every model file in the Models folder and in the folders in it, by name.
struct ModelFile {
    std::string path;
    std::string name;                     // of the file
};

// The architecture the header of a model file names (bfuzed_format.hpp); the MoE model's for a file that cannot be read.
uint32_t file_arch(const std::string& path);

// The DFlash2 drafter is usable: its weights file is there and, with a reduced draft vocabulary, the vocabulary file, too.
// --spec auto turns drafting on only when this holds; --spec dflash2 refuses to start without it (check_input_files).
bool drafter_files_present(const EngineConfig& cfg);

// Where the checksums of a model are (a file named for them, else the model file itself when it carries them, else <model>.f16sum), or that there are none /
// they were turned off (--no-checksums): then the model loads without the integrity check and the scrub.
struct SidecarChoice {
    std::string path;            // what F16Sums::load reads: a .f16sum or the model file ("" when none)
    bool found = false;          // verify + scrub as usual
    bool off_by_flag = false;    // --no-checksums
};
SidecarChoice locate_sidecar(const std::string& model_path, const std::string& explicit_path, bool no_checksums);

// The one start-up line for a model without checksums ("" when they are in use).
std::string checksums_line(const std::string& model_path, const SidecarChoice& choice);

// The command line -> cfg, by whatever names its options are called (usual_words). False, with a message, on an unknown option, a missing or malformed value, or modes that exclude one another. Argument 0 is skipped.
bool parse_args(int argc, const char* const* argv, EngineConfig& cfg, std::string& err);

// Checks the values and what they mean together, and fills cfg.derived. False, with a message that names the option.
bool finalize_and_validate(EngineConfig& cfg, std::string& err);

// The checks of finalize_and_validate that mean the same for every model: addresses, prompt, sampling. For a model that does not run through it.
bool validate_shared(const EngineConfig& cfg, std::string& err);

}  // namespace bfuzed::config
