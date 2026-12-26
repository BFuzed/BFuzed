#include "config/option_table.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <sstream>

#include "bfuzed_format.hpp"
#include "kv/kv_form.hpp"
#include "product.hpp"
#include "util/console.hpp"
#include "util/json_out.hpp"

namespace bfuzed::config {
namespace {
// ---------------------------------------------------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------------------------------------------------

constexpr Choice kEffort[] = {{"off", "Off", nullptr, nullptr, Qwen}, {"low", "Low"}, {"medium", "Medium", nullptr, nullptr, Muse}, {"high", "High"}, {"xhigh", "Extra high"}, {"off", "Hidden", "It thinks all the same, as little as it can, and the reasoning is left out.", nullptr, Muse}};
constexpr Choice kRecommended[] = {{nullptr, "the model"}, {"none", "nothing"}};
constexpr Choice kContext[] = {{"8192", "8K"}, {"16384", "16K"}, {"32768", "32K"}, {"65536", "64K"}, {"131072", "128K"}, {"262144", "256K"}, {"524288", "512K"}, {"1048576", "1M"}};
constexpr Choice kKvTypes[] = {{"fp16", "FP16", "The most exact.", "100 %"}, {"bfuzed16", "BFuzed16", "Lossless: the model's own numbers.", "78 %"}, {"fp16/int8", "FP16/INT8", "As close as BFuzed16.", "77 %", Muse}, {"bfuzed16/8", "BFuzed16/8", "Very close, two thirds of the memory.", "66 %"}, {"int8", "INT8", "Half the memory, the fastest prefill.", "53 %"}, {"bfuzed8/4", "BFuzed8/4", "For long conversations with little memory.", "40 %", Qwen}, {"nvfp4", "NVFP4", "4-bit floating point.", "28 %", Qwen}, {"int4", "INT4", "The smallest.", "27 %", Qwen}, {"bfuzed8/4", "BFuzed8/4", "Not good for long conversations with this model.", "40 %", Muse}, {"nvfp4", "NVFP4", "Not good for long conversations with this model.", "28 %", Muse}, {"int4", "INT4", "Not good for long conversations with this model.", "27 %", Muse}};
constexpr Choice kKvForms[] = {{"fp16", "FP16"}, {"bfuzed16", "BFuzed16"}, {"int8", "INT8"}, {"nvfp4", "NVFP4"}, {"int4", "INT4"}};
constexpr Choice kSpec[] = {{nullptr, "Auto"}, {"dflash2", "DFlash2"}, {"mtp", "MTP", nullptr, nullptr, Qwen}, {"none", "Off"}};
constexpr Choice kLookup[] = {{"0", "Off"}, {"2", "from 2 tokens"}, {"3", "from 3 tokens"}, {"4", "from 4 tokens"}, {"6", "from 6 tokens"}, {"8", "from 8 tokens"}, {"16", "from 16 tokens"}, {"32", "from 32 tokens"}, {"64", "from 64 tokens"}};
constexpr Choice kFast[] = {{nullptr, "Auto"}, {"on", "On"}, {"off", "Off"}};
constexpr Choice kDraftWords[] = {{"32768", "the 32,768 most frequent"}, {"0", "all"}};
constexpr Choice kBatch[] = {{"1024", "1,024"}, {"2048", "2,048"}, {"4096", "4,096"}, {"8192", "8,192"}, {"16384", "16,384"}};
constexpr Choice kPriority[] = {{"off", "Off"}, {"normal", "Normal"}, {"high", "High"}};
constexpr Choice kEyes[] = {{"gpu", "GPU"}, {"second", "second GPU"}, {"cpu", "CPU"}};
constexpr Choice kIdle[] = {{"0", "Never"}, {"10", "After each request", "Waits 10 s, because agents ask again after every tool call."}, {"300", "After 5 min"}, {"900", "After 15 min"}, {"1800", "After 30 min"}, {"3600", "After 1 h"}, {"14400", "After 4 h"}};
constexpr Choice kWait[] = {{"60", "1 min"}, {"300", "5 min"}, {"600", "10 min"}, {"1800", "30 min"}, {"3600", "1 h"}};
constexpr Choice kPleReading[] = {{nullptr, "Auto"}, {"direct", "Direct"}, {"mmap", "Memory-mapped"}};
constexpr Choice kTheme[] = {{"system", "System"}, {"dark", "Dark"}, {"light", "Light"}};
constexpr Choice kMotion[] = {{"system", "System"}, {"less", "Less"}};
constexpr Choice kReports[] = {{"off", "Off"}, {"faults", "Errors only"}, {"all", "Errors and performance"}};
constexpr Choice kUnknown[] = {{"answer", "Answer with the loaded model"}, {"refuse", "Refuse (404)"}};
constexpr Choice kClients[] = {{"use", "Use it"}, {"ignore", "Ignore it"}};
constexpr Choice kPooling[] = {{"mean", "Mean of all tokens"}, {"last", "Last token"}};
constexpr Choice kShow[] = {{"tray", "Only the tray"}, {"window", "The window"}, {"mini", "The mini window"}};
constexpr Choice kClose[] = {{"tray", "Keep running in the tray"}, {"quit", "Quit"}};
constexpr Choice kClick[] = {{"window", "The window"}, {"mini", "The mini window"}};
constexpr Choice kGame[] = {{"pause", "Pause BFuzed"}, {"ask", "Ask me"}, {"nothing", "Do nothing"}};
constexpr Choice kMiniSize[] = {{"small", "Small"}, {"medium", "Medium"}, {"large", "Large"}};
constexpr Choice kOpacity[] = {{"100", "100 %"}, {"85", "85 %"}, {"70", "70 %"}, {"50", "50 %"}};
constexpr Choice kWindows[] = {{"one", "One at a time"}, {"both", "Both"}};
constexpr Choice kManage[] = {{"off", "Off"}, {"token", "With the admin token"}, {"open", "Without a token"}};
constexpr Choice kLoadAtStart[] = {{"nothing", "Load nothing"}, {"last", "Load the last model"}};
constexpr Choice kLoadThen[] = {{"nothing", "Nothing"}, {"last", "The last model"}};
constexpr Choice kThinking[] = {{nullptr, "Auto"}, {"on", "On"}, {"off", "Off"}};
constexpr Choice kLogLevels[] = {{"error", "Errors"}, {"warning", "Warnings"}, {"info", "Info"}, {"debug", "Everything"}};
constexpr Choice kSampling[] = {{"thinking", "thinking"}, {"nonthinking", "nonthinking"}, {"greedy", "greedy"}};

constexpr Option kOptions[] = {
    // ---- Generation
    {.key = "reasoning-effort", .scope = Scope::Model, .subject = "generation", .kind = Kind::Choice, .choices = kEffort, .standard = {"high", "xhigh"}, .section = "Prompt and reply", .arg = "<level>", .terminal = "how much the model reasons: off, low, medium [Muse], high, xhigh",
     .title = "Reasoning effort", .help = "How much the model thinks before it answers.",
     .more = "More effort answers hard questions better and takes longer. Qwen 4 35B knows Off, Low, High and Extra high; Muse Glimmer Low to Extra high. It always reasons: Off only lets it reason as little as it can and hides it. Requests that say it themselves keep their choice.",
     .find = "reasoning_effort, thinking, think, enable_thinking, reasoning"},
    {.key = "temp", .scope = Scope::Model, .subject = "generation", .kind = Kind::Number, .also = "--temperature", .low = 0, .high = 2, .step = 0.05, .slider = true, .standard = "1", .section = "Sampling", .arg = "<f>", .terminal = "temperature; 0 takes the likeliest token",
     .title = "Temperature", .help = "Lower is steadier, higher more varied. 0 always takes the likeliest token.",
     .more = "How freely the next token is drawn. 0 always takes the likeliest token, so the same prompt gives the same reply. Higher values bring more variety and more mistakes. Auto is what the model's makers recommend, 1.0 for both models. Requests that send their own temperature keep it.",
     .find = "temperature, creativity, randomness"},
    {.key = "max-tokens", .scope = Scope::Model, .subject = "generation", .kind = Kind::Count, .brief = "-n", .also = "--predict, --n-predict, --max-new-tokens", .low = 1, .high = 1048576, .unit = "tokens", .standard_text = "no limit", .section = "Prompt and reply", .arg = "<N>", .terminal = "longest reply in tokens, reasoning included",
     .title = "Max tokens", .help = "The longest reply, reasoning included.",
     .more = "A reply ends after this many tokens, finished or not. Auto: when the model ends it or the context is full. With reasoning a part of the limit is kept for the answer (Answer reserve). Requests that send their own limit keep it.",
     .find = "max_tokens, max_completion_tokens, num_predict, n_predict, max_new_tokens"},
    {.key = "system", .scope = Scope::Model, .subject = "generation", .kind = Kind::Long, .named = "system-prompt", .also = "--system, -sys", .standard_text = "none", .section = "Prompt and reply", .arg = "<text>", .terminal = "system prompt; on a server, for requests without one",
     .title = "System prompt", .help = "For requests that bring none of their own.",
     .more = "What the model reads before the conversation. Clients that send a system prompt of their own keep it; the terminal uses this one, too. Auto is none.",
     .find = "system prompt, system message, system-prompt, instructions"},
    {.key = "top-p", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Number, .low = 0.01, .high = 1, .step = 0.01, .slider = true, .standard = "0.95", .section = "Sampling", .arg = "<f>", .terminal = "keep the likeliest tokens that reach this share; 1: off",
     .title = "Top-p", .help = "Keeps the likeliest tokens that together reach this share. 1 is off.",
     .more = "Cuts off the tail of unlikely tokens: with 0.95 the next token comes from the likeliest ones that make up 95 % together. Lower is safer and plainer, 1 is off. It works on what Top-k and Min-p have left. Auto is what the model's makers recommend, 0.95.",
     .find = "top_p, nucleus sampling"},
    {.key = "top-k", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Count, .low = 0, .high = 1000, .standard = {"20", "64"}, .section = "Sampling", .arg = "<N>", .terminal = "keep this many of the likeliest tokens; 0: off",
     .title = "Top-k", .help = "Keeps this many of the likeliest tokens. 0 is off.",
     .more = "The next token is drawn from this many candidates. Lower is safer and plainer, 1 always takes the likeliest one, 0 is off. Auto is what the model's makers recommend: 20 for Qwen 4 35B, 64 for Muse Glimmer. The samplers under More samplers need a value from 1 to 64.",
     .find = "top_k"},
    {.key = "min-p", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Number, .low = 0, .high = 1, .step = 0.01, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "drop tokens below this share of the likeliest; 0: off",
     .title = "Min-p", .help = "Drops tokens below this share of the likeliest one. 0 is off.",
     .more = "Keeps tokens that are at least this share as likely as the best one: at 0.1 and a best token of 60 %, everything from 6 % up stays. When the model is sure few remain, when it hesitates many. Auto is 0: off.",
     .find = "min_p"},
    {.key = "seed", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Count, .brief = "-s", .low = 0, .high = 9007199254740991, .standard_text = "a new one for each reply", .section = "Sampling", .arg = "<N>", .terminal = "seed (default: -1, a new one for each reply)",
     .title = "Seed", .help = "The same seed gives the same reply to the same prompt.",
     .more = "Auto: a new seed for every request, named in the header X-Seed of its reply. A request can send its own.",
     .find = "random seed"},
    {.key = "reasoning-budget-tokens", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Count, .named = "reasoning-budget", .also = "--reasoning-budget-tokens, --thinking-budget", .low = 0, .high = 1048576, .unit = "tokens", .standard = "0", .standard_text = "no limit", .section = "Prompt and reply", .arg = "<N>", .terminal = "most tokens of reasoning; 0: no reasoning (default: -1, no limit)",
     .title = "Reasoning budget", .help = "After so many tokens reasoning ends and the answer begins.",
     .more = "At the limit the server closes the reasoning, and the model writes its answer. Lower answers sooner, sometimes worse. Auto sets no limit of its own; the answer reserve still keeps room for the answer. A request can send its own budget.",
     .find = "reasoning_budget, thinking_budget, budget_tokens, reasoning-budget"},
    {.key = "answer-room", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Count, .low = 0, .high = 1048576, .unit = "tokens", .standard_text = "a quarter of the limit", .section = "Prompt and reply", .arg = "auto|<N>", .terminal = "tokens of a limited reply that are kept for the answer",
     .title = "Answer reserve", .help = "Tokens of a limited reply that reasoning cannot use up.",
     .more = "Keeps room for the answer, so that reasoning does not fill the whole reply. Auto keeps a quarter of the longest possible reply, at least 512 tokens and at most half of it. 0 keeps nothing: a reply may then end before its answer has begun."},
    {.key = "presence-penalty", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Number, .low = -2, .high = 2, .step = 0.05, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "penalty for tokens that were used; 0: off",
     .title = "Presence penalty", .help = "Makes tokens that were used already less likely. 0 is off.",
     .more = "Lowers every token that already occurs in the reply by the same amount, however often it occurs. Higher brings in new words and topics, negative values favor repeating. Auto is 0: off. The prompt does not count, unless a penalty range is set.",
     .find = "presence_penalty"},
    {.key = "frequency-penalty", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Number, .low = -2, .high = 2, .step = 0.05, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "penalty that grows with every use; 0: off",
     .title = "Frequency penalty", .help = "The more often a token was used, the less likely it becomes. 0 is off.",
     .more = "Lowers a token by this amount for every time the reply has already used it. Higher fights repetition, but also hits words that have to be repeated. Auto is 0: off. The prompt does not count, unless a penalty range is set.",
     .find = "frequency_penalty"},
    {.key = "repetition-penalty", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Number, .named = "repeat-penalty", .also = "--repetition-penalty", .low = 0.5, .high = 2, .step = 0.01, .slider = true, .standard = "1", .section = "Sampling", .arg = "<f>", .terminal = "penalty for tokens of prompt and reply; 1: off",
     .title = "Repetition penalty", .help = "Above 1, tokens of prompt and reply become less likely. 1 is off.",
     .more = "Lowers the score of every token that occurs in the prompt or the reply. Above 1 fights loops, but names, code and numbers of the prompt become harder to repeat, too; below 1 favors repeating. Auto is 1: off.",
     .find = "repetition_penalty, repeat_penalty, rep_pen"},
    {.key = "penalty-last-n", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::Count, .named = "repeat-last-n", .also = "--penalty-last-n", .low = 0, .high = 4096, .unit = "tokens", .standard_text = "the whole text", .section = "Sampling", .arg = "<N>", .terminal = "tokens the penalties look back; 0: off (default: -1, all)",
     .title = "Penalty range", .help = "The three penalties look at the last tokens only.",
     .more = "Limits the three penalties to the last tokens of prompt and reply, so that a long conversation is not punished as a whole. Auto: the repetition penalty looks at prompt and reply, the other two at the reply. 0 switches all three off.",
     .find = "repeat_last_n, rep_pen_range, repetition_penalty_range, penalty_last_n, penalty range"},
    {.key = "generation-config", .scope = Scope::Model, .subject = "generation", .depth = Depth::More, .kind = Kind::File, .choices = kRecommended, .standard_text = "the model", .section = "Sampling", .arg = "<file>|none", .terminal = "recommended values from this generation_config.json, or none",
     .title = "Recommended values from", .help = "Where the Auto values above come from: the model, or a file.",
     .more = "The makers of a model recommend a temperature, a top-p and a top-k. A generation_config.json of your own takes their place. With nothing the temperature is 0, so every reply takes the likeliest token.",
     .find = "generation_config"},
    {.key = "typical", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .also = "--typical-p", .low = 0, .high = 1, .step = 0.01, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "typical sampling; 0 and 1: off",
     .title = "Typical-p", .help = "Keeps the tokens that are about as surprising as expected.",
     .more = "Locally typical sampling: keeps the tokens whose surprise is nearest to what the model expects on average, until they reach this share. Lower is stricter; 0 and 1 are off, Auto is 0. Top-k has to be 1 to 64 with it.",
     .find = "typical_p, typ_p, locally typical"},
    {.key = "tfs", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 1, .step = 0.01, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "tail-free sampling; 0 and 1: off",
     .title = "TFS", .help = "Tail-free sampling: cuts the tail where the probabilities flatten out.",
     .more = "Looks for the point where the probabilities stop falling quickly and drops what comes behind it. Lower cuts more; 0 and 1 are off, Auto is 0. Top-k has to be 1 to 64 with it.",
     .find = "tfs_z, tail free sampling"},
    {.key = "top-a", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 1, .step = 0.01, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "top-a sampling; 0: off",
     .title = "Top-a", .help = "Drops tokens by the square of the best one's probability.",
     .more = "Keeps tokens whose probability is at least this value times the square of the best token's: few when the model is sure, many when it hesitates. Higher is stricter, Auto is 0: off. Top-k has to be 1 to 64 with it.",
     .find = "top_a"},
    {.key = "xtc-probability", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 1, .step = 0.01, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "chance to skip the most obvious tokens; 0: off",
     .title = "XTC probability", .help = "How often the most obvious tokens are skipped.",
     .more = "For creative text. With this chance for each token, all tokens at or above the XTC threshold are dropped but the least likely of them, so the model leaves the most obvious path. Higher does so more often, Auto is 0: off. Top-k has to be 1 to 64 with it.",
     .find = "xtc_probability, xtc"},
    {.key = "xtc-threshold", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 0.5, .step = 0.01, .slider = true, .standard = "0.1", .section = "Sampling", .arg = "<f>", .terminal = "probability from which a token is obvious to XTC",
     .title = "XTC threshold", .help = "From which probability on XTC counts a token as obvious.",
     .more = "XTC drops the tokens at or above this probability but the least likely of them. Lower drops more; at 0.5 nothing is ever dropped, because two tokens would need half of the probability each. Auto is 0.1.",
     .find = "xtc_threshold"},
    {.key = "dynatemp-min", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 2, .step = 0.05, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "dynamic temperature where the model is sure",
     .title = "Dynamic temperature, min", .help = "The temperature where the model is sure.",
     .more = "Dynamic temperature replaces the fixed temperature by one between min and max for every token: near min when the model is sure of the next token, near max when it is undecided. It is on as soon as the two differ; with Auto both are 0. Top-k has to be 1 to 64 with it.",
     .find = "dynatemp_low, dynatemp_range, dynamic temperature"},
    {.key = "dynatemp-max", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 2, .step = 0.05, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "dynamic temperature where it is undecided",
     .title = "Dynamic temperature, max", .help = "The temperature where the model is undecided.",
     .more = "The upper end of the dynamic temperature. The more equally likely the next tokens are, the nearer the temperature comes to it. Dynamic temperature is on as soon as min and max differ. Top-k has to be 1 to 64 with it.",
     .find = "dynatemp_high, dynatemp_range, dynamic temperature"},
    {.key = "dynatemp-exponent", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .also = "--dynatemp-exp", .low = 0, .high = 5, .step = 0.1, .slider = true, .standard = "1", .section = "Sampling", .arg = "<f>", .terminal = "dynamic temperature, the curve between the two",
     .title = "Dynamic temperature, exponent", .help = "How the temperature rises between min and max.",
     .more = "Auto is 1, a straight line. Above 1 the temperature stays near min until the model is really undecided, below 1 it rises early.",
     .find = "dynatemp_exponent"},
    {.key = "smoothing-factor", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 0, .high = 10, .step = 0.05, .slider = true, .standard = "0", .section = "Sampling", .arg = "<f>", .terminal = "quadratic sampling; 0: off",
     .title = "Smoothing factor", .help = "Quadratic sampling: near alternatives gain, the tail loses.",
     .more = "Reshapes the probabilities along a curve below the best token: close alternatives become more likely, distant ones less. Higher keeps nearer to the best token. It is applied after the temperature. Auto is 0: off. Top-k has to be 1 to 64 with it.",
     .find = "smoothing_factor, quadratic sampling, smooth sampling"},
    {.key = "smoothing-curve", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Number, .low = 1, .high = 10, .step = 0.1, .slider = true, .standard = "1", .section = "Sampling", .arg = "<f>", .terminal = "how sharply smoothing cuts the tail",
     .title = "Smoothing curve", .help = "How sharply smoothing cuts the tail.",
     .more = "Auto is 1, the plain quadratic curve; higher values cut off the unlikely tail more sharply.",
     .find = "smoothing_curve"},
    {.key = "logit-bias", .scope = Scope::Model, .subject = "generation", .depth = Depth::Rare, .kind = Kind::Pairs, .low = -100, .high = 100, .standard_text = "none", .section = "Sampling", .arg = "<id:value,...>", .terminal = "make single tokens more or less likely, -100 to 100",
     .title = "Logit bias", .help = "Makes single tokens more or less likely, or bans them.",
     .more = "Pairs of token id and a value from -100 to 100 that is added to the score of this token at every step; -100 never lets it through. At most 300 pairs. The two models have different token ids, so a list only fits the model it was made for.",
     .find = "logit_bias, banned tokens, token bans"},
    // ---- Context and KV cache
    {.key = "max-seq", .scope = Scope::Model, .subject = "context", .kind = Kind::Steps, .named = "ctx-size", .brief = "-c", .also = "--max-seq, --context-length, --context-size, --max-model-len, --max-context", .reload = true, .low = 1024, .high = 1048576, .step = 1024, .unit = "tokens", .choices = kContext, .standard_text = {"up to 128K", "what fits, at least 32K"}, .section = "Prompt and reply", .arg = "<N>", .terminal = "context length in tokens, prompt and reply together",
     .title = "Context length", .help = "Prompt and reply together.",
     .more = "Longer holds longer conversations and documents. Each token takes VRAM: 17 KB with Qwen 4 35B, 10 KB with Muse Glimmer; only as a conversation grows. Auto is 128K for Qwen 4 35B, or 64K or 32K where the computer has too little RAM for more; for Muse Glimmer it is what fits beside the model, at least 32K. A request that does not fit is refused.",
     .find = "n_ctx, num_ctx, ctx-size, context window, max_model_len, max_position_embeddings"},
    {.key = "parallel", .scope = Scope::Model, .subject = "context", .kind = Kind::Count, .also = "-np, --max-num-seqs, --max-running-requests, --max-concurrency", .reload = true, .low = 1, .high = {8, 64}, .standard_text = {"8, or as many as fit", "64, or as many as fit"}, .section = "Server", .arg = "<N>", .terminal = "requests at once, up to 8, [Muse] 64",
     .title = "Parallel requests", .help = "Each one has its own KV cache. More are queued.",
     .more = "Requests that run together share the GPU: each is slower, all together are faster. The others wait in the queue. Auto starts as many as have room in VRAM, up to 8 with Qwen 4 35B and 64 with Muse Glimmer. A request always gets the tokens it would get alone.",
     .find = "n_parallel, np, num_parallel, max_num_seqs, slots, concurrent requests, concurrency"},
    {.key = "kv", .scope = Scope::Model, .subject = "context", .kind = Kind::List, .reload = true, .choices = kKvTypes, .foot = "Types below BFuzed16 can change replies, the smaller the more.", .standard = "bfuzed16", .section = "Memory", .arg = "<type>", .terminal = "KV cache type, from the largest to the smallest: fp16, bfuzed16, fp16/int8 [Muse], bfuzed16/8, int8, bfuzed8/4, nvfp4, int4; or <keys>/<values> (default: bfuzed16, lossless)",
     .title = "KV cache type", .help = "How conversations are stored. A smaller type leaves more VRAM to the model.",
     .more = "Smaller types fit longer conversations, or leave more VRAM to the model. Auto is BFuzed16, which keeps the model's own numbers without loss. Below it a reply can differ now and then, the smaller the type the more; with Muse Glimmer 4-bit types do so noticeably in long conversations.",
     .find = "cache-type-k, cache-type-v, KV quantization, k-v cache quantization"},
    {.key = "kv-apart", .scope = Scope::Model, .subject = "context", .depth = Depth::More, .kind = Kind::Apart, .reload = true, .choices = kKvForms, .standard_text = "together", .of = "kv",
     .title = "Keys and values apart", .help = "For those who want to choose both. Smaller blocks are more exact and larger.",
     .more = "Numbers of a block share one scale. It is there for INT8 and INT4."},
    // ---- Speed
    {.key = "spec", .scope = Scope::Model, .subject = "speed", .kind = Kind::Choice, .also = "--spec-type", .reload = true, .choices = kSpec, .standard_text = "DFlash2", .section = "Speed", .arg = "<mode>", .terminal = "a draft model guesses ahead, same output: auto, dflash2, mtp [Qwen], none",
     .title = "Speculative decoding", .help = "A small draft model guesses ahead. Same output, only faster.",
     .more = "The draft model proposes the next tokens, and the model checks them in one step. The reply is the same, token for token; it only comes faster, above all code and lists. Auto uses DFlash2 when its file is there, fits and helps. MTP is Qwen's own prediction head, slower than DFlash2.",
     .find = "speculative decoding, draft model, model-draft, MTP, EAGLE"},
    {.key = "suffix-draft", .scope = Scope::Model, .subject = "speed", .kind = Kind::Steps, .reload = true, .low = 2, .high = 64, .unit = "tokens", .zero = "Off", .choices = kLookup, .standard = "3", .section = "Speed", .arg = "<N>", .terminal = "reuse passages that repeat at least N tokens; 0: off",
     .title = "Prompt lookup", .help = "Reuses passages that repeat in the conversation, such as code that is edited.",
     .more = "When the end of the text repeats at least this many tokens of an earlier part, what followed there becomes the guess. Rewriting a file with a small change gets several times faster. Lower tries more often, 0 is off, Auto is 3. The reply stays the same.",
     .find = "prompt lookup decoding, ngram, lookup decoding, suffix decoding"},
    {.key = "fast-prefill", .scope = Scope::Model, .subject = "speed", .kind = Kind::Choice, .families = Muse, .reload = true, .choices = kFast, .section = "Speed", .arg = "auto|on|off", .terminal = "read prompts in 8 bits, about 1.5 times as fast",
     .title = "8-bit prefill", .help = "About 1.5 times as fast, slightly less exact.",
     .more = "The arithmetic of a prompt is done in 8 bits instead of 16; replies are computed as always. Auto does so for levels below 5 bits, where nobody can measure the difference. With larger levels it is a choice: the prompt sooner, or the reply as close to the model as the file allows."},
    {.key = "fast-decode", .scope = Scope::Model, .subject = "speed", .kind = Kind::Choice, .families = Muse, .reload = true, .choices = kFast, .section = "Speed", .arg = "auto|on|off", .terminal = "generate in 8 bits, faster on RTX 30",
     .title = "8-bit generation", .help = "Faster on RTX 30, slightly less exact.",
     .more = "On an RTX 3090 replies come 10 to 30 % sooner, on an RTX 5090 there is hardly a difference. Auto uses it for levels below 5 bits on the RTX 30 series. With larger levels replies become a little less exact."},
    {.key = "draft-max", .scope = Scope::Model, .subject = "speed", .depth = Depth::More, .kind = Kind::Count, .also = "--draft-tokens, --spec-draft-n-max", .families = Qwen, .reload = true, .low = 1, .high = 7, .unit = "tokens", .standard = "7", .section = "Speed", .arg = "<N>", .terminal = "most tokens guessed at once",
     .title = "Max draft tokens", .help = "Fewer when they rarely fit: BFuzed adjusts it while it runs.",
     .more = "The engine measures while it runs and guesses fewer tokens, or none, where that is faster. This only sets the upper end. Auto is 7, the most there is.",
     .find = "num_draft_tokens, n_draft, num_speculative_tokens"},
    {.key = "draft-vocab-size", .scope = Scope::Model, .subject = "speed", .depth = Depth::More, .kind = Kind::Choice, .families = Qwen, .reload = true, .choices = kDraftWords, .standard = "32768", .section = "Speed", .arg = "<N>", .terminal = "words the draft model can guess; 0: all",
     .title = "Draft vocabulary", .help = "All words: faster in Russian, Arabic, Korean and others. Takes 0.4 GB of VRAM.",
     .more = "Auto is the 32,768 most frequent ones. Languages whose words are rarely among them, such as Russian, Arabic or Korean, are guessed better with all words, which take 0.4 GB more VRAM. The reply stays the same either way."},
    {.key = "prefill", .scope = Scope::Model, .subject = "speed", .depth = Depth::More, .kind = Kind::Steps, .named = "batch-size", .brief = "-b", .also = "--prefill, -ub, --ubatch-size, --prefill-chunk", .families = Qwen, .reload = true, .low = 1024, .high = 16384, .step = 1024, .unit = "tokens", .choices = kBatch, .standard = "16384", .section = "Speed", .arg = "<N>", .terminal = "prompt tokens processed at once",
     .title = "Prefill batch size", .help = "Prompt tokens processed at once. Less takes less VRAM and makes the prefill of long prompts slower.",
     .more = "Larger steps read long prompts faster and borrow more VRAM from the model for that moment. The reply does not depend on it. Auto is 16,384, the most that helps; on small GPUs the engine takes smaller steps by itself.",
     .find = "n_batch, batch-size, ubatch, evaluation batch size, max_num_batched_tokens"},
    {.key = "host-priority", .scope = Scope::Model, .subject = "speed", .depth = Depth::More, .kind = Kind::Choice, .families = Qwen, .reload = true, .choices = kPriority, .standard = "normal", .section = "Speed", .arg = "off|normal|high", .terminal = "priority of the threads that feed the GPU",
     .title = "Thread priority", .help = "Of the threads that feed the GPU. High helps when other programs keep the CPU busy.",
     .more = "Auto is Normal: a little above other programs, and Windows does not slow them down to save power. High helps when other programs keep the CPU busy. Off leaves everything to the system.",
     .find = "prio, process priority"},
    // ---- Vision and documents
    {.key = "vision", .scope = Scope::Model, .subject = "vision", .kind = Kind::Switch, .reload = true, .standard = "off", .section = "Images, video and documents", .arg = "<mode>", .yes = "dynamic", .no = "off", .terminal = "accept images and video: off, dynamic, cpu [Qwen], or the place of a GPU in --gpu",
     .title = "Vision", .help = "Requests may contain images and video. Takes VRAM only while an image is read.",
     .more = "On reads them on the main GPU and borrows VRAM for that moment: up to 3.4 GB with Qwen 4 35B, 0.7 GB with Muse Glimmer. Some RAM is taken all the time. Qwen 4 35B can use the CPU instead, which is slow, or a second GPU. Video needs FFmpeg.",
     .find = "mmproj, multimodal, image input, vision encoder"},
    {.key = "pdfium-dir", .scope = Scope::Model, .subject = "vision", .kind = Kind::State, .reload = true, .section = "Images, video and documents", .arg = "<folder>", .terminal = "folder of the PDFium library, for PDF files (default: comes along)",
     .title = "Documents", .help = "PDF, Word, Excel, PowerPoint and text.",
     .more = "The library that reads PDF files comes with BFuzed. Another one can be chosen here. Scanned pages are images and need Vision as well.",
     .find = "pdf, PDFium, docx, xlsx"},
    {.key = "ffmpeg-dir", .scope = Scope::Model, .subject = "vision", .kind = Kind::State, .reload = true, .section = "Images, video and documents", .arg = "<folder>", .terminal = "folder of the FFmpeg libraries, for video (default: PATH)",
     .title = "Video", .help = "Needs FFmpeg, which is not part of BFuzed.",
     .more = "FFmpeg is a free collection of libraries that open video files. BFuzed does not bring it along. Any build with shared libraries of the versions 6 to 9 works, for example from ffmpeg.org. Looked for in this folder, beside the program, and on the PATH.",
     .find = "ffmpeg path, FFmpeg, mp4"},
    {.key = "vision-by", .scope = Scope::Model, .subject = "vision", .depth = Depth::More, .kind = Kind::Choice, .families = Qwen, .reload = true, .choices = kEyes, .standard = "gpu",
     .title = "Images are read by", .help = "CPU: slow, takes no VRAM."},
    {.key = "video-max-tokens", .scope = Scope::Model, .subject = "vision", .depth = Depth::More, .kind = Kind::Count, .families = Qwen, .reload = true, .low = 256, .high = 65536, .unit = "tokens", .standard = "12288", .section = "Images, video and documents", .arg = "<N>", .terminal = "most tokens of a video",
     .title = "Max video tokens", .help = "More shows the model more frames of the video.",
     .more = "A video is scaled down until it fits. More keeps more detail and takes more of the context. 12,288 is the value the model was made with.",
     .find = "video_max_tokens"},
    // ---- LoRA
    {.key = "lora", .scope = Scope::Model, .subject = "lora", .kind = Kind::Files, .also = "--lora-scaled", .families = Qwen, .reload = true, .standard_text = "none", .section = "Model", .arg = "<path>[:<scale>]", .terminal = "adapter merged into the weights at load time; repeatable",
     .title = "Adapters", .help = "Trained changes that are merged into the model when it loads.",
     .more = "One or several adapters, each with a strength (1 is as trained, 0.5 half of it). They count for every request. Most need BFuzed16, because compressed levels keep the tensors they change compressed. An adapter that changes the experts first writes a merged copy of the model.",
     .find = "lora-scaled, adapter, PEFT"},
    {.key = "lora-cache-dir", .scope = Scope::Model, .subject = "lora", .depth = Depth::More, .kind = Kind::Folder, .families = Qwen, .reload = true, .section = "Model", .arg = "<folder>", .terminal = "folder for the merged copies of a model",
     .title = "LoRA cache folder", .help = "Where the merged copy of the model is kept.",
     .more = "Written once for a set of adapters that change the experts, and used again at every later load. It may be deleted when the adapter is no longer used."},
    // ---- Loading and unloading
    {.key = "load-at-start", .scope = Scope::Computer, .subject = "loading", .kind = Kind::Level, .by_server = true, .choices = kLoadAtStart, .standard = "nothing", .section = "Loading", .arg = "nothing|last|<model>", .terminal = "what a server loads when it starts",
     .title = "When BFuzed starts", .help = "--model on the command line wins for this run.",
     .more = "With \"Load nothing\" the first request loads a model (when \"Load on request\" is on). A model can carry a preset: Qwen 4 35B BFuzed6.59 with Coding.",
     .find = "preload, autostart, default model"},
    {.key = "load-on-request", .scope = Scope::Computer, .subject = "loading", .kind = Kind::Switch, .by_server = true, .standard = "on", .section = "Loading", .arg = "on|off", .terminal = "a request loads the model it names, or the last one",
     .title = "Load on request", .help = "When no model is loaded, a request loads the one it names, or the last one.",
     .find = "JIT, JIT loading, autoload, on-demand loading"},
    {.key = "requests-change-model", .scope = Scope::Computer, .subject = "loading", .kind = Kind::Switch, .by_server = true, .standard = "on", .section = "Loading", .arg = "on|off", .terminal = "a request may change the loaded model",
     .title = "Requests may change the model", .help = "A request that names another downloaded model gets it when the running ones have finished. Off: the loaded model answers.",
     .find = "auto-evict, model swap"},
    {.key = "unload-after", .scope = Scope::Computer, .subject = "loading", .kind = Kind::Steps, .by_server = true, .low = 60, .high = 86400, .unit = "s", .choices = kIdle, .standard = "3600", .section = "Loading", .arg = "never|request|<time>", .terminal = "unload after this time without a request: never, request, 30m, 4h",
     .title = "Unload when idle", .help = "It loads again with the next request. Conversations are kept.",
     .more = "After this time without a request the model is unloaded, whoever loaded it; all of its VRAM and RAM are free then. Looking at BFuzed does not count as use. \"Keep loaded\" on the Dashboard keeps a model without changing this rule.",
     .find = "keep_alive, ttl, idle, sleep-idle-seconds"},
    {.key = "longest-wait", .scope = Scope::Computer, .subject = "loading", .depth = Depth::More, .kind = Kind::Steps, .by_server = true, .low = 10, .high = 7200, .unit = "s", .choices = kWait, .standard = "600", .section = "Loading", .arg = "<time>", .terminal = "longest wait of a request for a model, then 503",
     .title = "Longest wait for a model", .help = "Then a waiting request gets \"503, try again\".",
     .find = "timeout"},
    // ---- GPU and memory
    {.key = "gpu", .scope = Scope::Computer, .subject = "memory", .kind = Kind::List, .also = "--device", .reload = true, .section = "Memory", .arg = "<N[,N]>", .terminal = "one GPU or two, the main one first, numbered as in nvidia-smi",
     .title = "GPUs", .help = "Auto takes the fastest one, and a second one when it helps.",
     .more = "Auto takes the fastest one. A second one joins when the model does not fit on the first and two are faster; with Muse Glimmer also when both are equally fast, which reads long prompts about 1.7 times as fast. At most two are used, of the RTX 30, 40 and 50 series.",
     .find = "CUDA_VISIBLE_DEVICES, device, main-gpu, tensor-split, gpu-layers"},
    {.key = "vram", .scope = Scope::Computer, .subject = "memory", .kind = Kind::Size, .reload = true, .unit = "GB", .slider = true, .section = "Memory", .arg = "<GB|%>", .terminal = "VRAM limit",
     .title = "VRAM limit", .help = "The most BFuzed takes on this GPU.",
     .more = "Less leaves room for other programs; more of the model then lies in RAM, and replies are slower. Auto takes what is free when the model is loaded and leaves Windows the part it needs to stay fast. With two GPUs it counts for the main one (Muse Glimmer: for each).",
     .find = "gpu_memory_utilization, n-gpu-layers, ngl, gpu offload, num_gpu, n_gpu_layers, offload, gpu layers"},
    {.key = "dynamic-vram", .scope = Scope::Computer, .subject = "memory", .kind = Kind::Switch, .reload = true, .standard = {"off", "on"}, .section = "Memory", .arg = "[on|off]", .yes = "", .no = nullptr, .terminal = "give VRAM back when another program needs it",
     .title = "Dynamic VRAM", .help = "Gives VRAM back when another program needs it, and takes it again.",
     .more = "When less than 1.25 GB of VRAM is free, parts of the model move to RAM and come back when there is room. Replies stay the same and are slower for that time. It is also needed for freeing some VRAM by hand while the model goes on working."},
    {.key = "ram-reserve", .scope = Scope::Computer, .subject = "memory", .kind = Kind::Size, .reload = true, .unit = "GB", .section = "Memory", .arg = "<GB|%>", .terminal = "RAM that stays free for other programs",
     .title = "RAM reserve", .help = "Stays free for other programs.",
     .more = "The engine leaves it free when the model loads and gives RAM back when less is free. Auto is 5 % of the RAM, at least 1.5 and at most 8 GB, and gives way a little when the model does not fit. A value set by hand never gives way: then the load is refused.",
     .find = "ram reserve, memory margin"},
    {.key = "peer-vram", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Size, .families = Qwen, .reload = true, .unit = "GB", .section = "Memory", .arg = "<GB|%>", .terminal = "VRAM limit of the second GPU",
     .title = "VRAM limit, second GPU", .help = "The same for the second GPU.",
     .more = "The same as VRAM limit, for the second GPU, which holds and computes a part of the experts. Auto takes what is free there and leaves 0.6 GB.",
     .find = "tensor-split"},
    {.key = "ram", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Size, .families = Qwen, .reload = true, .unit = "GB", .standard_text = "none", .section = "Memory", .arg = "<GB|%>", .terminal = "RAM limit; turns --dynamic-ram off",
     .title = "RAM limit", .help = "The most RAM the model takes. Turns Dynamic RAM off.",
     .more = "In RAM lies what does not fit into VRAM, and copies that make it faster. What fits nowhere is read from the disk, which is much slower. Auto takes what is free but for the RAM reserve. A limit by hand turns Dynamic RAM off. The prompt cache in RAM comes on top.",
     .find = "ram limit, cpu memory, swap-space"},
    {.key = "dynamic-ram", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Switch, .families = Qwen, .reload = true, .section = "Memory", .arg = "[on|off]", .yes = "on", .no = "off", .terminal = "give RAM back when other programs need it (default: on)",
     .title = "Dynamic RAM", .help = "Gives RAM back when other programs need it.",
     .more = "When less than the RAM reserve is free, the engine first drops kept conversations, then parts of the model, which are read from the disk until there is room again. Replies stay the same and get slower meanwhile. On, unless a RAM limit is set by hand."},
    {.key = "ple-cache-mb", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Size, .families = Qwen, .reload = true, .low = 0, .high = 65536, .unit = "MB", .standard = "256", .section = "Memory", .arg = "<MB>", .terminal = "RAM for the PLE, in MB",
     .title = "PLE cache", .help = "RAM for the PLE. More means fewer reads from the disk.",
     .more = "The PLE is a table of 41 GB that stays on the disk; for every token a few rows of it are read. A larger cache reads less, which matters on a slow drive. Auto is 256 MB.",
     .find = "PLE, per-layer embeddings, engram, n-gram embedding"},
    {.key = "ple-io", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Choice, .families = Qwen, .reload = true, .choices = kPleReading, .standard_text = "direct", .section = "Memory", .arg = "auto|direct|mmap", .terminal = "how the PLE is read",
     .title = "PLE read mode", .help = "Memory-mapped can be faster with much free RAM.",
     .more = "Direct reads around the system's file cache and suits an SSD. Memory-mapped reads through it, which can be faster with much free RAM. Auto is direct, and memory-mapped where direct does not work.",
     .find = "mmap, no-mmap, direct io"},
    {.key = "prompt-cache-ram", .scope = Scope::Computer, .subject = "memory", .kind = Kind::Size, .part = "Prompt cache", .reload = true, .unit = "GB", .zero = "Off", .section = "Memory", .arg = "<GB|%>|0", .terminal = "RAM for kept conversations; 0: off",
     .title = "Prompt cache in RAM", .help = "Keeps conversations, so that the next message does not start from zero. Given back when other programs need it.",
     .more = "A conversation that is no longer kept is read again from its first token. Auto takes 10 % of the RAM, at most 8 GB, and only what is free above the RAM reserve; it gives RAM back when other programs need it. More keeps more and longer conversations, 0 is off.",
     .find = "prompt caching, cache-ram, context cache, prefix caching, slot-save"},
    {.key = "prompt-cache-disk", .scope = Scope::Computer, .subject = "memory", .kind = Kind::Size, .part = "Prompt cache", .reload = true, .unit = "GB", .zero = "Off", .section = "Memory", .arg = "<GB|%>|0", .terminal = "disk space for kept conversations; 0: off",
     .title = "Prompt cache on disk", .help = "Keeps them when the model is unloaded or the computer restarts.",
     .more = "Takes what has no room in RAM, and everything when the model is unloaded. Auto takes 5 % of the free space, at most 5 GB, and always leaves 4 GB free. 0 is off. The files hold your conversations as token ids: whoever can read the folder can read them.",
     .find = "prompt caching, slot-save-path, prefix caching"},
    {.key = "prompt-cache-ram-min-tokens", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Count, .part = "Prompt cache", .reload = true, .low = 512, .high = 16777216, .unit = "tokens", .standard = "2048", .section = "Memory", .arg = "<N>", .terminal = "shortest conversation kept in RAM, in tokens",
     .title = "Shortest conversation kept in RAM", .help = "Shorter conversations are not kept in RAM.",
     .more = "Reading a short prompt again is quicker than keeping it. Lower keeps short ones, too; higher saves RAM for the long ones. Auto is 2,048, 512 is the least."},
    {.key = "prompt-cache-min-tokens", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Count, .part = "Prompt cache", .reload = true, .low = 512, .high = 16777216, .unit = "tokens", .standard = "8192", .section = "Memory", .arg = "<N>", .terminal = "shortest conversation kept on disk, in tokens",
     .title = "Shortest conversation kept on disk", .help = "Shorter conversations are not kept on the disk.",
     .more = "Lower keeps more conversations across a restart and writes more to the disk; higher writes less. Auto is 8,192, 512 is the least."},
    {.key = "prompt-cache-dir", .scope = Scope::Computer, .subject = "memory", .depth = Depth::More, .kind = Kind::Folder, .part = "Prompt cache", .reload = true, .section = "Memory", .arg = "<folder>", .terminal = "folder for kept conversations",
     .title = "Prompt cache folder", .help = "Where conversations are kept on the disk.",
     .more = "A fast SSD is best. When a folder chosen by hand cannot be used, loading says so; when it is the usual one, only the disk cache is off.",
     .find = "cache dir"},
    // ---- Folders and downloads
    {.key = "downloads-at-once", .scope = Scope::Computer, .subject = "folders", .kind = Kind::Count, .part = "Downloads", .low = 1, .high = 3, .standard = "3",
     .title = "Downloads at the same time", .help = "The others wait in order."},
    {.key = "downloads-speed", .scope = Scope::Computer, .subject = "folders", .kind = Kind::Size, .part = "Downloads", .low = 1, .high = 10000, .unit = "MB/s", .zero = "Off", .standard_text = "off",
     .title = "Speed limit", .help = "For all downloads together, at once.",
     .find = "bandwidth, throttle"},
    {.key = "logs-dir", .scope = Scope::Computer, .subject = "folders", .depth = Depth::More, .kind = Kind::Folder, .by_server = true, .section = "Other", .arg = "<folder>", .terminal = "log folder (default: UserData/logs)",
     .title = "Log folder", .help = "Where logs and error files are kept.",
     .more = "Error files are always written there, with or without a log: what happened, with which model, and the last lines of the log.",
     .find = "log dir"},
    // ---- Appearance and notifications
    {.key = "theme", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Choice, .choices = kTheme, .standard = "dark",
     .title = "Theme",
     .find = "dark mode, light mode, colors"},
    {.key = "motion", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Choice, .choices = kMotion, .standard = "system",
     .title = "Motion",
     .find = "animations, reduced motion"},
    {.key = "notify-download", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "on",
     .title = "A download has finished",
     .find = "notification, toast"},
    {.key = "notify-download-trouble", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "on",
     .title = "A download needs you",
     .find = "notification, toast"},
    {.key = "notify-load-failed", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "on",
     .title = "A model did not load",
     .find = "notification, toast"},
    {.key = "notify-engine-stopped", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "on",
     .title = "The engine stopped",
     .find = "notification, toast"},
    {.key = "notify-update", .scope = Scope::Program, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "off",
     .title = "A new version is available",
     .find = "notification, toast"},
    {.key = "notify-loaded-again", .scope = Scope::Studio, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "off",
     .title = "A model is loaded again after a game",
     .find = "notification, toast"},
    {.key = "notify-game", .scope = Scope::Studio, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "on",
     .title = "Paused for a game or a heavy program",
     .find = "notification, toast"},
    {.key = "notify-shortcut", .scope = Scope::Studio, .subject = "appearance", .kind = Kind::Switch, .part = "Notifications", .standard = "on",
     .title = "Paused or resumed with the shortcut", .help = "Without a sound.",
     .find = "notification, toast"},
    // ---- Power
    {.key = "awake-replies", .scope = Scope::Program, .subject = "power", .kind = Kind::Switch, .by_server = true, .standard = "on", .section = "Other", .arg = "on|off", .terminal = "keep the computer awake while requests run",
     .title = "Keep the computer awake while requests run", .help = "The screen may turn off. Until 2 minutes after the last request, because agents pause between their steps.",
     .find = "sleep, standby, hibernate, caffeine"},
    {.key = "awake-downloads", .scope = Scope::Program, .subject = "power", .kind = Kind::Switch, .by_server = true, .standard = "on", .section = "Other", .arg = "on|off", .terminal = "keep the computer awake during downloads",
     .title = "Keep the computer awake during downloads", .help = "Until the last one has finished.",
     .find = "sleep, standby"},
    {.key = "awake-battery", .scope = Scope::Program, .subject = "power", .kind = Kind::Switch, .by_server = true, .standard = "off", .section = "Other", .arg = "on|off", .terminal = "both of them on battery, too",
     .title = "On battery, too", .help = "Off: on battery the computer sleeps as it is set in Windows.",
     .find = "laptop"},
    // ---- Checks and log
    {.key = "no-checksums", .scope = Scope::Program, .subject = "checks", .kind = Kind::Switch, .reload = true, .standard = "on", .section = "Model", .yes = nullptr, .no = "", .terminal = "do not check the weights against their checksums",
     .title = "Verify weights when loading", .help = "A damaged file is found before it is used.",
     .more = "Each part of the model file is compared with its checksum while it is read. It does not make loading measurably slower. Off, a damaged file gives wrong output without a sign.",
     .find = "no-check-tensors, checksum, sha256"},
    {.key = "scrub", .scope = Scope::Program, .subject = "checks", .kind = Kind::Switch, .reload = true, .standard = "on", .section = "Memory", .arg = "on|off", .terminal = "verify the weights in memory while requests run, repair a damaged one",
     .title = "Verify weights in memory", .help = "While requests run. A damaged one is repaired from the file.",
     .more = "Compares the weights in RAM and VRAM with the checksums of the model file, one pass in about a minute, and reads a damaged one from the file again. It finds errors of faulty or overclocked memory that would change replies unnoticed. It rests when no request runs.",
     .find = "memory check, checksum, bit flip"},
    {.key = "keep-log", .scope = Scope::Program, .subject = "checks", .kind = Kind::Switch, .part = "Log", .by_server = true, .standard = "on", .section = "Other", .arg = "on|off", .terminal = "keep a log of each run, 30 days, at most 200 MB",
     .title = "Keep the log", .help = "Questions and answers are never in it.",
     .more = "Every line with its time: start, memory plan, each request with its speed, each failure. A file for each run; kept for 30 days, at most 200 MB. Questions and answers are in no log, and keys are masked.",
     .find = "log-file, logging"},
    {.key = "verbose", .scope = Scope::Program, .subject = "checks", .kind = Kind::Switch, .brief = "-v", .also = "--log-verbose", .part = "Log", .standard = "off", .section = "Other", .yes = "", .no = nullptr, .terminal = "memory plan and measurements",
     .title = "Details in the terminal", .help = "In the window of the server, too: how the engine plans its memory, and what it measures. Activity shows it under Details.",
     .find = "verbose, log level, debug"},
    {.key = "statistics", .scope = Scope::Program, .subject = "checks", .kind = Kind::Switch, .part = "Log", .by_server = true, .standard = "on", .section = "Other", .arg = "on|off", .terminal = "keep tokens and speeds by hour, model and client",
     .title = "Keep statistics", .help = "Tokens and speeds by hour, model and client. Never what was asked.",
     .find = "usage, telemetry"},
    // ---- About
    {.key = "look-for-updates", .scope = Scope::Program, .subject = "about", .kind = Kind::Switch, .by_server = true, .standard = "on", .section = "Other", .arg = "on|off", .terminal = "look for new versions and models, once a day",
     .title = "Look for updates", .help = "New versions and new models, at the start and once a day. Nothing is fetched without your yes.",
     .find = "auto update, version, catalog, new models"},
    {.key = "reports", .scope = Scope::Program, .subject = "about", .kind = Kind::Choice, .part = "Reports", .by_server = true, .choices = kReports, .standard = "off", .section = "Other", .arg = "off|faults|all", .terminal = "send errors, or errors and performance, without names and texts",
     .title = "Help improve BFuzed", .help = "Reports of errors and speeds. Never a question, an answer, a name or a folder.",
     .more = "Errors only: what went wrong and what the engine did just before, at most five a day.\nErrors and performance: also one summary a day, with loads, speeds and memory; none while Keep statistics is off. For a GPU that is little known, now and then the log of a day, without names and folders.\nEverything that was sent can be read here, and deleted.",
     .find = "telemetry, analytics, privacy, phone home, crash report, diagnostics, usage data"},
    // ---- API
    {.key = "queue-max", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Count, .low = 1, .high = 4096, .unit = "requests", .standard = "64", .section = "Server", .arg = "<N>", .terminal = "requests that may wait",
     .title = "Queue size", .help = "One more gets \"503, try again\".",
     .more = "What goes beyond Parallel requests waits, first come, first served. One more than this many is turned away at once with 503, so that its client does not hang. Auto is 64.",
     .find = "max queue"},
    {.key = "max-payload-mib", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Count, .low = 1, .high = 65536, .unit = "MB", .standard = "64", .section = "Server", .arg = "<MB>", .terminal = "largest request, in MB",
     .title = "Max request size", .help = "Images and documents make requests large.",
     .more = "Images and documents that are sent inside a request are a third larger there than as a file. Auto is 64 MB.",
     .find = "client_max_body_size"},
    {.key = "unknown-models", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Choice, .by_server = true, .choices = kUnknown, .standard = "answer", .section = "Server", .arg = "answer|refuse", .terminal = "a request names an unknown model: answer with the loaded one, or refuse",
     .title = "Unknown model names", .help = "Many clients send a fixed name.",
     .find = "model not found, 404"},
    {.key = "client-sampling", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Choice, .choices = kClients, .standard = "use", .section = "Server", .arg = "use|ignore", .terminal = "use or ignore the sampling values of requests",
     .title = "Sampling sent by clients", .help = "Many programs send temperature 0 or 0.7 without being asked. Ignore: the settings here apply to all.",
     .find = "temperature sent by clients, override"},
    {.key = "metrics", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Switch, .standard = "off", .section = "Server", .yes = "", .no = nullptr, .terminal = "metrics for Prometheus at /metrics",
     .title = "Metrics", .help = "For Prometheus, at /metrics.",
     .more = "Requests, tokens, speeds, queue and memory for monitoring tools.",
     .find = "prometheus, grafana"},
    {.key = "embd-pooling", .scope = Scope::Model, .subject = "api", .depth = Depth::More, .kind = Kind::Choice, .named = "pooling", .also = "--embd-pooling", .reload = true, .choices = kPooling, .standard = "mean", .section = "Server", .arg = "mean|last", .terminal = "embeddings: the mean of all tokens, or the last one",
     .title = "Embedding pooling", .help = "How /v1/embeddings makes one vector of a text.",
     .more = "Mean of all tokens is the steadier one for search and for comparing texts. The last token's state is nearly as good for texts that end with a whole sentence, and much worse for texts that are cut in the middle of one. Vectors of one collection have to be made the same way, by the same model.",
     .find = "pooling, pooling type"},
    {.key = "alias", .scope = Scope::Model, .subject = "api", .depth = Depth::More, .kind = Kind::Text, .brief = "-a", .also = "--served-model-name, --model-id", .standard = {"Qwen 4 35B", "Muse Glimmer 1.5 30B"}, .section = "Server", .arg = "<name>", .terminal = "name of the model in the API",
     .title = "Model name", .help = "Shown to clients instead of the usual one.",
     .more = "What clients see in the list of models and send as \"model\". Any other name works as well: the loaded model answers.",
     .find = "served-model-name, model id"},
    {.key = "image-url-host", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Lines, .reload = true, .standard_text = "none", .section = "Images, video and documents", .arg = "<host>", .terminal = "host that other computers may have files loaded from; repeatable",
     .title = "Images by address", .help = "Hosts from which other computers may let the server load files.",
     .more = "A request can name an image, video or document by its web address. Programs on this computer may name any; programs on other computers only addresses on these hosts, else they send the file itself. One host a line, such as example.org or example.org:8080.",
     .find = "media domains, allowed-media-domains"},
    {.key = "image-dir", .scope = Scope::Program, .subject = "api", .depth = Depth::More, .kind = Kind::Lines, .reload = true, .standard_text = "none", .section = "Images, video and documents", .arg = "<folder>", .terminal = "folder that other computers may name files in; repeatable",
     .title = "Images from folders", .help = "Folders of this computer from which others may name files.",
     .more = "A request can name an image, video or document by its path on this computer. Programs on this computer may name any file; programs on other computers only files in these folders.",
     .find = "allowed-local-media-path, media path"},
    // ---- BFuzed Studio
    {.key = "autostart", .scope = Scope::Studio, .subject = "start", .kind = Kind::Switch, .standard = "off",
     .title = "Start with Windows", .help = "It waits until signing in is over before it reads a model.",
     .find = "startup, boot"},
    {.key = "autostart-show", .scope = Scope::Studio, .subject = "start", .kind = Kind::Choice, .choices = kShow, .standard = "tray",
     .title = "Show then"},
    {.key = "autostart-load", .scope = Scope::Studio, .subject = "start", .kind = Kind::Level, .choices = kLoadThen, .standard = "nothing",
     .title = "Load a model then", .help = "The first request loads one anyway."},
    {.key = "on-close", .scope = Scope::Studio, .subject = "start", .kind = Kind::Choice, .choices = kClose, .standard = "tray",
     .title = "When the window is closed",
     .find = "minimize to tray, exit"},
    {.key = "tray-click", .scope = Scope::Studio, .subject = "start", .kind = Kind::Choice, .choices = kClick, .standard = "window",
     .title = "A click on the tray icon opens"},
    {.key = "on-game", .scope = Scope::Studio, .subject = "games", .kind = Kind::Choice, .choices = kGame, .standard = "pause",
     .title = "When a game starts", .help = "Running replies finish, then the VRAM is free. The model comes back afterwards.",
     .more = "A game is what Steam, Epic, GOG, EA, Ubisoft, Battle.net or Xbox list as an installed game, and what is on your own list. A film or a presentation that fills the screen is never a reason.",
     .find = "gaming, game mode, free vram"},
    {.key = "game-reload", .scope = Scope::Studio, .subject = "games", .kind = Kind::Switch, .standard = "on",
     .title = "Load the model again afterwards", .help = "30 s after the last game is closed."},
    {.key = "game-downloads", .scope = Scope::Studio, .subject = "games", .kind = Kind::Switch, .standard = "on",
     .title = "Pause downloads, too", .help = "They go on when the game is closed."},
    {.key = "programs", .scope = Scope::Studio, .subject = "games", .kind = Kind::Programs, .part = "Programs", .standard_text = "the games found",
     .title = "Programs"},
    {.key = "shortcut", .scope = Scope::Studio, .subject = "games", .kind = Kind::Keys, .part = "Shortcut", .standard_text = "off",
     .title = "Pause and resume, from everywhere", .help = "One key for \"I need the GPU now\": running requests are cancelled, the same keys resume.",
     .find = "hotkey, panic key, global shortcut"},
    {.key = "shortcut-sound", .scope = Scope::Studio, .subject = "games", .kind = Kind::Switch, .part = "Shortcut", .standard = "on",
     .title = "A short sound", .help = "In a game nobody sees a notification."},
    {.key = "mini", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Switch, .standard = "off",
     .title = "Show it", .full = "Show the mini window", .help = "Small, on the desktop: in place of the main window, or beside it.",
     .find = "overlay, widget"},
    {.key = "mini-size", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Choice, .choices = kMiniSize, .standard = "medium",
     .title = "Size", .full = "Size of the mini window", .help = "Or pull one of its edges."},
    {.key = "mini-top", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Switch, .standard = "on",
     .title = "Always on top"},
    {.key = "mini-opacity", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Steps, .low = 20, .high = 100, .unit = "%", .choices = kOpacity, .standard = "100",
     .title = "Opacity", .help = "Full again under the pointer.",
     .find = "transparency"},
    {.key = "mini-fullscreen", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Switch, .standard = "on",
     .title = "Hide over full-screen apps"},
    {.key = "mini-snap", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Switch, .standard = "on",
     .title = "Snap to edges"},
    {.key = "mini-through", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Switch, .standard = "off",
     .title = "Click-through", .help = "Turn it off again in the tray."},
    {.key = "mini-main", .scope = Scope::Studio, .subject = "mini", .kind = Kind::Choice, .choices = kWindows, .standard = "one",
     .title = "Main window and mini window", .help = "One at a time: the one takes the place of the other."},
    // ---- Kept by the server beside the settings: they stand under API and Models
    {.key = "port", .scope = Scope::Server, .kind = Kind::Count, .restart = true, .low = 1, .high = 65535, .standard = "8816", .section = "Server", .arg = "<N|default|auto>", .terminal = "port, kept for the next starts; default: the usual one; auto: the next free one",
     .title = "Port", .help = "The number in the address of the server.",
     .more = "Clients have to use the same one: http://127.0.0.1:8816/v1. When another program has it already, take the next free one and change it in your clients. On Linux numbers below 1024 are for administrators only."},
    {.key = "host", .scope = Scope::Server, .kind = Kind::Text, .standard = "127.0.0.1", .section = "Server", .arg = "<address>", .terminal = "address to listen on; 0.0.0.0: every network",
     .title = "Network access", .help = "Who can reach the server.",
     .more = "This computer only: that is how it starts. Local network lets the devices in your network reach the server: with an API key, or without.",
     .find = "serve on local network, listen"},
    {.key = "api-key", .scope = Scope::Server, .kind = Kind::Secret, .section = "Server", .arg = "<key>", .terminal = "key that other computers must send",
     .title = "API key", .help = "Clients have to send this key.",
     .more = "Devices in your network put it into their field \"API key\" (Authorization: Bearer, or x-api-key). Programs on this computer go on without it, unless you say otherwise.",
     .find = "token, bearer"},
    {.key = "api-key-file", .scope = Scope::Terminal, .kind = Kind::File, .section = "Server", .arg = "<file>", .terminal = "that key from the first line of a file",
     .title = "API key file", .help = "Reads the API key from the first line of a file.",
     .more = "So the key does not show in the list of running programs. When --api-key is given as well, the one that comes later on the command line counts."},
    {.key = "api-key-local", .scope = Scope::Server, .kind = Kind::Switch, .by_server = true, .standard = "off", .section = "Server", .arg = "on|off", .terminal = "programs on this computer need the key, too",
     .title = "Programs on this computer need it, too", .help = "Off: only other devices need the API key."},
    {.key = "manage", .scope = Scope::Server, .kind = Kind::Choice, .by_server = true, .choices = kManage, .standard = "off", .section = "Server", .arg = "off|token|open", .terminal = "manage the server from other computers: no, with the admin token, or open",
     .title = "Manage from other devices", .help = "Off: other devices see the state and the API.",
     .find = "remote, admin token, phone"},
    {.key = "admin-token", .scope = Scope::Server, .kind = Kind::Secret, .by_server = true, .section = "Server", .arg = "<token>", .terminal = "token to manage the server from other computers",
     .title = "Admin token", .help = "Other devices manage the server with it.",
     .find = "remote, manage"},
    {.key = "admin-token-file", .scope = Scope::Terminal, .kind = Kind::File, .by_server = true, .section = "Server", .arg = "<file>", .terminal = "the admin token from the first line of a file",
     .title = "Admin token from a file"},
    {.key = "cors-origin", .scope = Scope::Server, .kind = Kind::Lines, .named = "cors-origins", .also = "--cors-origin, --allowed-origins", .section = "Server", .arg = "<origin,...|*>", .terminal = "websites that may use the server from the browser; *: all",
     .title = "Allow other websites", .help = "Off: only pages of this computer and browser extensions.",
     .more = "Needed for web apps on other addresses that call the API directly from the browser; programs do not need it. On, every page you open in your browser could use this model. A list of addresses is safer: https://example.org.",
     .find = "CORS, allowed origins"},
    {.key = "image-remote-only", .scope = Scope::Server, .kind = Kind::Switch, .by_server = true, .standard = "off", .section = "Server", .yes = "", .no = nullptr, .terminal = "behind a proxy: treat every client as another computer",
     .title = "Behind a proxy", .help = "Treats every client as another device.",
     .more = "For a server behind a proxy or a tunnel that does not say so itself: every request then seems to come from this computer. With this on, every client needs the API key, managing needs the admin token, on this computer as well, and images are loaded only from the addresses and folders that are allowed. Proxies and tunnels that say so are recognized without it.",
     .find = "reverse proxy, tunnel, forwarded"},
    {.key = "web", .scope = Scope::Terminal, .kind = Kind::Switch, .named = "ui", .also = "--web, --webui", .restart = true, .standard = "on", .section = "Server", .arg = "on|off", .terminal = "web interface",
     .title = "Interface", .help = "The interface at the address of the server."},
    {.key = "model", .scope = Scope::Terminal, .kind = Kind::Text, .brief = "-m", .also = "--model-path", .section = "Model", .arg = "<name|path>", .terminal = "model by name, level or path, e.g. qwen4-35b:6.59",
     .title = "Model", .help = "The model that is loaded.",
     .more = "In the terminal: its level (6.59), its file name or a path. With several models in the folder a chat needs it; a server starts without a model and lets you choose.",
     .find = "m, model path"},
    {.key = "models-dir", .scope = Scope::Server, .kind = Kind::Folder, .section = "Model", .arg = "<folder>", .terminal = "folder that models are looked for in (default: Models)",
     .title = "Models folder", .help = "Downloads go here.",
     .more = "Files are found in it at any depth and under any name: what a file is, its own header says. Your other folders are searched as well.",
     .find = "models directory"},
    {.key = "ple", .scope = Scope::Terminal, .kind = Kind::File, .families = Qwen, .section = "Model", .arg = "<file>", .terminal = "the PLE file, when it is not beside the model",
     .title = "PLE", .help = "The table of 41 GB that every level of Qwen 4 35B needs.",
     .more = "It is needed once, whatever levels you have. The model reads a few rows of it for every token, so it belongs on a fast SSD, which may be another one than that of the model.",
     .find = "PLE, per-layer embeddings"},
    {.key = "tokenizer", .scope = Scope::Terminal, .kind = Kind::File, .section = "Model", .arg = "<file>", .terminal = "the tokenizer, when it is not beside the model",
     .title = "Tokenizer", .help = "The file that turns text into tokens.",
     .more = "tiktoken.model for Qwen 4 35B, tokenizer.json for Muse Glimmer. Both come with the program and lie beside the model file. Choose it here only when it lies elsewhere.",
     .find = "vocab"},
    {.key = "dflash-path", .scope = Scope::Terminal, .kind = Kind::File, .named = "model-draft", .also = "--dflash-path, -md, --spec-draft-model, --draft-model", .section = "Model", .arg = "<file>", .terminal = "the draft model, when it is not beside the model",
     .title = "DFlash2 draft model", .help = "The small model that guesses ahead.",
     .more = "Optional: with it replies come faster, token for token the same. It is found by itself beside the model file; choose it here when it lies elsewhere.",
     .find = "draft model, model-draft, md"},
    {.key = "config", .scope = Scope::Terminal, .kind = Kind::File, .restart = true, .section = "Server", .arg = "<file>", .terminal = "models and options from a JSON file",
     .title = "Configuration file", .help = "Models and settings from a JSON file.",
     .more = "For a server that offers several models by name, loads them at their first request and unloads them when nobody uses them. Options on the command line win over the file, for every model.",
     .find = "models-preset, config.yaml"},
    // ---- Ways to use the program
    {.key = "prompt", .scope = Scope::Terminal, .kind = Kind::Text, .brief = "-p", .section = "Prompt and reply", .arg = "<text>", .terminal = "one prompt, one reply",
     .title = "Prompt", .help = "One question, one reply, then the program ends.",
     .more = "The answer goes to the standard output, everything else to the standard error, so it can be written to a file.",
     .find = "p"},
    {.key = "system-file", .scope = Scope::Terminal, .kind = Kind::File, .named = "system-prompt-file", .also = "--system-file, -sysf", .section = "Prompt and reply", .arg = "<file>", .terminal = "the system prompt from a file",
     .title = "System prompt from a file"},
    {.key = "prompt-file", .scope = Scope::Terminal, .kind = Kind::File, .brief = "-f", .also = "--file", .section = "Prompt and reply", .arg = "<file>", .terminal = "the prompt from a file",
     .title = "Prompt file", .help = "Reads the prompt from a file.",
     .more = "The same as --prompt with the text of a file.",
     .find = "f"},
    {.key = "chat", .scope = Scope::Terminal, .kind = Kind::Switch, .section = "Prompt and reply", .yes = "", .no = nullptr, .terminal = "chat in the terminal, the same as bfuzed run",
     .title = "Chat in the terminal", .help = "A chat in the terminal.",
     .more = "/reset starts anew, exit leaves.",
     .find = "run"},
    {.key = "raw", .scope = Scope::Terminal, .kind = Kind::Switch, .section = "Prompt and reply", .yes = "", .no = nullptr, .terminal = "no chat template, the text is continued as it is",
     .title = "Raw prompt", .help = "Takes the prompt without the chat template.",
     .more = "The text goes to the model as it is, to be continued. On a server /v1/completions does this.",
     .find = "completion, no chat template"},
    {.key = "tokenize-only", .scope = Scope::Terminal, .kind = Kind::Switch, .section = "Prompt and reply", .yes = "", .no = nullptr, .terminal = "print the token ids of the prompt and exit",
     .title = "Token ids only", .help = "Prints the token ids of the prompt and ends.",
     .more = "The model is not loaded.",
     .find = "tokenize"},
    {.key = "enable-thinking", .scope = Scope::Terminal, .kind = Kind::Choice, .named = "reasoning", .also = "--enable-thinking, -rea, --thinking", .choices = kThinking, .section = "Prompt and reply", .arg = "on|off|auto", .terminal = "reasoning on or off",
     .title = "Reasoning on or off", .help = "Turns reasoning on or off.",
     .more = "The switch other tools know, as a second name for Reasoning effort: off is Off, on is the effort the model has by itself.",
     .find = "enable_thinking, reasoning"},
    {.key = "sampling", .scope = Scope::Terminal, .kind = Kind::Choice, .choices = kSampling, .section = "Sampling", .arg = "<set>", .terminal = "a set of values: thinking, nonthinking or greedy",
     .title = "Sampling preset", .help = "Several sampling values under one name.",
     .more = "thinking: temperature 1.0, top-p 0.95, top-k 20. nonthinking: 0.7, 0.8, 20, presence penalty 1.5. greedy: temperature 0. Single values given by other options win over it, and so do those of a request.",
     .find = "preset"},
    {.key = "serve", .scope = Scope::Terminal, .kind = Kind::Switch, .restart = true, .section = "Server", .yes = "", .no = nullptr, .terminal = "start the server, the same as bfuzed serve",
     .title = "Server", .help = "Starts the server.",
     .more = "The API and the interface at one address. Without it, and without a question, the program is a chat in the terminal."},
    {.key = "open", .scope = Scope::Terminal, .kind = Kind::Switch, .restart = true, .section = "Server", .yes = "", .no = nullptr, .terminal = "start the server and open the web interface in the browser",
     .title = "Open the interface", .help = "Starts the server and opens the interface in the browser.",
     .more = "The same as --serve, with the browser. A double click on the program does it, too."},
    {.key = "home", .scope = Scope::Terminal, .kind = Kind::Folder, .restart = true, .section = "Other", .arg = "<folder>", .terminal = "folder that holds Models and UserData (default: beside the program)",
     .title = "Folder of the user", .help = "The folder that holds Models and UserData.",
     .more = "For a program folder that cannot be written to, or several servers on one computer, each with a folder of its own.",
     .find = "data dir"},
    {.key = "log-file", .scope = Scope::Terminal, .kind = Kind::File, .restart = true, .section = "Other", .arg = "[<file>]", .terminal = "write this run to a file, in the log folder or at this path",
     .title = "Log of this run", .help = "Writes this run to a file.",
     .more = "Every line with its time: start, memory plan, each request with its speed, each failure. Questions and answers are in no log, and keys are masked.",
     .find = "logging"},
    {.key = "log-level", .scope = Scope::Terminal, .kind = Kind::Choice, .restart = true, .choices = kLogLevels, .standard = "info", .section = "Other", .arg = "error|warning|info|debug", .terminal = "what the terminal shows; the log file keeps everything",
     .title = "Log level", .help = "How much is shown in the terminal.",
     .more = "error and warning leave the rest out, debug is the same as --verbose. The log file keeps everything, whatever is shown.",
     .find = "log level, quiet, silent"},
    {.key = "version", .scope = Scope::Terminal, .kind = Kind::Switch, .restart = true, .section = "Other", .yes = "", .no = nullptr, .terminal = "print the version",
     .title = "Version", .help = "Prints the version.",
     .more = "Name and version of the program."},
    {.key = "help", .scope = Scope::Terminal, .kind = Kind::Switch, .brief = "-h", .also = "--usage", .restart = true, .section = "Other", .arg = "[word|all]", .yes = "", .no = nullptr, .terminal = "search the options, or list all",
     .title = "Help", .help = "Prints the options.",
     .more = "A short list; docs/terminal.md and docs/settings.md have the details."},
    {.key = "help-json", .scope = Scope::Terminal, .kind = Kind::Switch, .restart = true, .yes = "", .no = nullptr,
     .title = "Options as JSON", .help = "The table of all options as JSON."},
    {.key = "behind-server", .scope = Scope::Terminal, .kind = Kind::Switch, .restart = true, .yes = "", .no = nullptr,
     .title = "Engine of a server", .help = "Used by the server to start its engine.",
     .more = "The process takes any free port of this computer, gets its key through the standard input and is spoken to by the server only."},
    {.key = "owner", .scope = Scope::Terminal, .kind = Kind::Count, .restart = true, .low = 1, .high = 4294967295, .arg = "<pid>",
     .title = "Owner", .help = "The server ends when this process has gone.",
     .more = "The number of a process; the server ends in order as soon as that one is no longer there."},
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Finding
// ---------------------------------------------------------------------------------------------------------------------
static std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

std::span<const Option> options() { return kOptions; }

const Option* option(std::string_view key) {
    for (const Option& o : kOptions)
        if (key == o.key) return &o;
    return nullptr;
}

const Option* option_named(std::string_view flag) {
    if (flag.size() < 3 || flag.substr(0, 2) != "--") return nullptr;
    for (const Option& o : kOptions)
        if (o.of == nullptr && flag.substr(2) == (o.named ? o.named : o.key)) return &o;
    return nullptr;
}

namespace {
bool among(const char* list, std::string_view name) {         // "--max-seq, --context-length"
    for (std::string_view rest = list ? list : ""; !rest.empty();) {
        const size_t end = std::min(rest.find(", "), rest.size());
        if (rest.substr(0, end) == name) return true;
        rest.remove_prefix(std::min(end + 2, rest.size()));
    }
    return false;
}

// Whether on and off are among its values: alone such an option means on, and --no-<option> off.
bool on_off(const Option& o) {
    if (o.kind == Kind::Switch) return o.yes && (o.arg || o.scope <= Scope::Server);
    return std::any_of(o.choices.begin(), o.choices.end(), [](const Choice& c) { return c.value && std::string_view(c.value) == "on"; });
}

struct Spelled {                                              // one word that names an option
    const Option* option = nullptr;                           // null: it names none
    std::string name;                                         // as it was typed, with '-' for '_'
    std::optional<std::string> value;                         // what stood behind '='
    bool off = false;                                         // --no-...
};
Spelled spelled(std::string_view word) {
    Spelled s;
    if (word.size() < 2 || word[0] != '-') return s;
    const size_t is = word.find('=');
    s.name = word.substr(0, is);
    if (is != std::string_view::npos) s.value = std::string(word.substr(is + 1));
    if (s.name.compare(0, 2, "--") == 0) std::replace(s.name.begin(), s.name.end(), '_', '-');
    const auto called = [](std::string_view name) -> const Option* {
        for (const Option& o : kOptions)
            if (o.section && !o.of && (name == o.flag() || (o.brief && name == o.brief) || among(o.also, name))) return &o;
        return nullptr;
    };
    s.option = called(s.name);
    if (!s.option && s.name.compare(0, 5, "--no-") == 0)
        if (const Option* const o = called("--" + s.name.substr(5)); o && on_off(*o)) s.option = o, s.off = true;
    return s;
}

}  // namespace

const Option* option_called(std::string_view name) { return spelled(name).option; }

std::vector<std::string> usual_words(const std::vector<std::string>& given) {
    // serve [model], run [model] ["prompt"], chat [model], and help [word], version, report [number]
    const std::string what = given.empty() ? "" : given[0];
    const bool starts = what == "serve" || what == "run" || what == "chat";
    std::vector<std::string> words = given, r, plain;         // plain: what stands there without an option, wherever it does
    if (what == "help" || what == "version") words[0] = "--" + what;
    if (what == "report") words[0] = "--send-report";
    if (starts) words.erase(words.begin());
    for (size_t i = 0; i < words.size(); ++i) {
        Spelled s = spelled(words[i]);
        if (!s.option) {
            const bool behind_unknown = i > 0 && words[i - 1].compare(0, 1, "-") == 0 && !spelled(words[i - 1]).option;                         // (perhaps its value)
            (starts && !words[i].empty() && words[i][0] != '-' && !behind_unknown ? plain : r).push_back(words[i]);
            continue;
        }
        const Option& o = *s.option;
        const std::string_view key = o.key;
        const std::string flag = o.flag(), next = i + 1 < words.size() ? words[i + 1] : "";
        const bool more = i + 1 < words.size() && !spelled(next).option;                       // (what stands behind an option is its value, whatever it looks like)
        r.push_back(flag);
        if (on_off(o)) {
            const auto small = [](std::string w) { for (char& c : w) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return w; };
            const auto plain = [&](const std::string& w) { return w == "on" || w == "off" || w == "auto"; };
            if (s.off) s.value = "off";
            else if (!s.value && more && (plain(small(next)) || (o.arg && o.arg[0] != '[' && next.compare(0, 1, "-") != 0))) s.value = words[++i];
            std::string w = s.value ? small(*s.value) : "on";
            if (key == "vision" && w == "on") w = o.yes;
            if (key == "enable-thinking") w = w == "1" || w == "true" ? "on" : w == "0" || w == "false" ? "off" : w;           // as it is said elsewhere
            if (o.kind != Kind::Switch || *o.yes || w != "on") r.push_back(w);
            continue;
        }
        if (o.arg && o.arg[0] != '[' && !s.value && more) s.value = words[++i];
        if (!s.value) continue;                               // alone, or its value is missing: the parser says so
        std::string v = *s.value;
        if (key == "max-seq" && v == "0") v = "auto";
        if ((key == "max-tokens" || key == "seed" || key == "penalty-last-n" || key == "parallel") && v == "-1") v = "auto";
        if (key == "spec" && v.compare(0, 6, "draft-") == 0) v.erase(0, 6);
        if (key == "reasoning-budget-tokens" && v == "0") {   // no reasoning, as elsewhere; under the name it had here first: no limit
            if (s.name == "--reasoning-budget-tokens") v = "-1";
            else r.back() = option("reasoning-effort")->flag(), v = "off";
        }
        if (key == "cors-origin") {                           // several with commas
            std::stringstream in(v);
            r.pop_back();
            for (std::string one; std::getline(in, one, ',');)
                if (one = trimmed(one); !one.empty()) r.insert(r.end(), {flag, one == "*" ? "any" : one});
            continue;
        }
        r.push_back(v);
    }
    if (!starts) return r;
    const auto has = [&](const char* flag) { return std::find(r.begin(), r.end(), flag) != r.end(); };
    std::vector<std::string> front;
    if (what != "run") front = {"--" + what};
    const bool a_prompt = what == "run" && !plain.empty() && (plain.size() > 1 || has("--model") || plain[0].find(' ') != std::string::npos);
    if (what == "run" && !a_prompt && !has("--prompt") && !has("--prompt-file")) front = {"--chat"};
    size_t next = 0;
    if (!plain.empty() && !has("--model") && !(a_prompt && plain.size() == 1)) front.insert(front.end(), {"--model", plain[next++]});
    if (a_prompt && next < plain.size()) front.insert(front.end(), {"--prompt", plain[next++]});
    front.insert(front.end(), plain.begin() + static_cast<std::ptrdiff_t>(next), plain.end());                          // more than that: the parser says that it does not know them
    front.insert(front.end(), r.begin(), r.end());
    return front;
}

std::string nearest_option(const std::string& given) {
    struct Other { const char *names, *here; };
    static constexpr Other kOthers[] = {
        {"-ngl, --n-gpu-layers, --gpu-layers, --gpu-memory-utilization, --mem-fraction-static", "--vram <GB>"},
        {"-ctk, -ctv, --cache-type-k, --cache-type-v, --kv-dtype", "--kv <type>"},
        {"-cram, --cache-ram", "--prompt-cache-ram <GB>"},
        {"-cdisk, --cache-disk, --slot-save-path", "--prompt-cache-dir <folder>"},
        {"--keep-alive, --keepalive, --ttl, --sleep-idle-seconds", "--unload-after <time>"},
        {"--main-gpu, -mg, --tensor-split, -ts, -dev", "--gpu <N[,N]>"},
        {"--mmproj", "--vision dynamic"},
        {"-hf, --hf-repo, pull", "bfuzed download <model>"},
        {"ps, list", "bfuzed status"},
        {"start", "bfuzed serve"}};
    std::string name = given.substr(0, given.find('='));
    if (name.compare(0, 2, "--") == 0) std::replace(name.begin(), name.end(), '_', '-');
    for (const Other& o : kOthers)
        if (among(o.names, name)) return o.here;
    const bool option = name.compare(0, 1, "-") == 0;
    if (name.size() < (option ? 5u : 4u) || (option && name[1] != '-')) return "";                                      // (a short one is near to everything)
    std::string best;
    size_t least = name.size() < (option ? 7u : 5u) ? 2 : 3;  // so many letters may differ, less one
    const auto look = [&](std::string_view b, const std::string& typed) {
        std::vector<size_t> row(b.size() + 1);
        for (size_t k = 0; k < row.size(); ++k) row[k] = k;
        for (size_t n = 1; n <= name.size(); ++n) {
            size_t corner = row[0]++;
            for (size_t k = 1; k <= b.size(); ++k) {
                const size_t up = row[k];
                row[k] = std::min({up + 1, row[k - 1] + 1, corner + (name[n - 1] == b[k - 1] ? 0 : 1)});
                corner = up;
            }
        }
        if (row.back() < least) least = row.back(), best = typed;
    };
    if (!option) {
        for (const char* const w : {"serve", "run", "chat", "status", "load", "unload", "pause", "resume", "download", "stop", "report", "version", "help"}) look(w, std::string("bfuzed ") + w);
        return best;
    }
    for (const Option& o : kOptions) {
        if (!o.section) continue;
        const std::string typed = o.flag() + (o.arg ? " " + std::string(o.arg) : "");
        look(o.flag(), typed);
        std::stringstream names(o.also ? o.also : "");
        for (std::string n; std::getline(names, n, ',');)
            if (n = trimmed(n); n.compare(0, 2, "--") == 0) look(n, typed);
    }
    return best;
}

const char* word(Scope s) { static constexpr const char* k[] = {"model", "computer", "program", "studio", "server", "terminal"}; return k[static_cast<int>(s)]; }
const char* word(Depth d) { static constexpr const char* k[] = {"front", "more", "rare"}; return k[static_cast<int>(d)]; }
const char* word(Kind x) {
    static constexpr const char* k[] = {"switch", "choice", "list", "level", "number", "count", "steps", "size", "text", "long", "folder", "file", "files", "keys", "pairs", "lines", "state", "apart", "programs", "secret"};
    return k[static_cast<int>(x)];
}

Family family_of(uint32_t arch) { return arch == kArchMuseGlimmer30b ? Muse : Qwen; }
Family family_of(std::string_view id) { return id == family_id(Qwen) ? Qwen : id == family_id(Muse) ? Muse : Both; }
const char* family_id(Family f) { return f == Muse ? "muse-30b" : "qwen4-35b"; }
const char* family_name(Family f) { return f == Muse ? kMuseModelAlias : kModelAlias; }

std::vector<const Choice*> choices_of(const Option& o, Family f) {
    std::vector<const Choice*> r;
    for (const Choice& c : o.choices)
        if (c.families & f) r.push_back(&c);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------------------------------------------------

namespace {
std::string number_text(double v) {                           // 0.7 and 1048576, never 0.69999999 or 1.04858e+06
    char b[48];
    if (v == std::floor(v) && std::fabs(v) <= 9007199254740992.0) {
        std::snprintf(b, sizeof(b), "%lld", static_cast<long long>(v));
        return b;
    }
    for (int digits = 6; digits <= 17; ++digits) {
        std::snprintf(b, sizeof(b), "%.*g", digits, v);
        if (std::fabs(std::strtod(b, nullptr) - v) <= 1e-12 * std::max(1.0, std::fabs(v))) break;
    }
    return b;
}

std::string grouped(double v) { return v == std::floor(v) && std::fabs(v) <= 9007199254740992.0 ? console::grouped(static_cast<long long>(v)) : number_text(v); }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_time(const Option& o) { return o.unit && std::string_view(o.unit) == "s"; }
bool counts_in_k(const Option& o) { return std::string_view(o.key) == "max-seq"; }          // 64K, 1M: only the context is spoken of like that

// "24", "24 GB", "1,048,576", "64K", "75 %", "30m", "4h": the number, and what stands behind it in small letters.
bool number_and_unit(const std::string& text, double& v, std::string& unit) {
    std::string digits, t = trimmed(text);
    size_t i = 0;
    if (i < t.size() && (t[i] == '-' || t[i] == '+')) digits += t[i++];
    for (; i < t.size() && (std::isdigit(static_cast<unsigned char>(t[i])) || t[i] == '.' || t[i] == ','); ++i) {
        if (t[i] != ',') { digits += t[i]; continue; }
        // a comma stands between groups of three digits
        if (i + 3 >= t.size() || !std::isdigit(static_cast<unsigned char>(t[i + 1])) || !std::isdigit(static_cast<unsigned char>(t[i + 2])) || !std::isdigit(static_cast<unsigned char>(t[i + 3]))) return false;
    }
    if (i < t.size() && (t[i] == 'e' || t[i] == 'E') && i + 1 < t.size() && (std::isdigit(static_cast<unsigned char>(t[i + 1])) || t[i + 1] == '-' || t[i + 1] == '+')) digits += t.substr(i), i = t.size();
    char* end = nullptr;
    v = std::strtod(digits.c_str(), &end);
    if (digits.empty() || *end || !std::isfinite(v)) return false;
    unit = lower(trimmed(t.substr(i)));
    return true;
}

bool time_from(const std::string& text, double& seconds) {
    const std::string t = lower(trimmed(text));
    if (t == "never") { seconds = 0; return true; }
    if (t == "request") { seconds = 10; return true; }
    std::string unit;
    if (!number_and_unit(t, seconds, unit)) return false;
    const double of = unit.empty() || unit == "s" || unit == "sec" || unit == "seconds" ? 1 : unit == "m" || unit == "min" || unit == "minutes" ? 60 : unit == "h" || unit == "hours" || unit == "hour" ? 3600 : 0;
    seconds *= of;
    return of != 0;
}
std::string time_word(double s) {                             // of the command line
    if (s == 0) return "never";
    return std::fmod(s, 3600) == 0 ? number_text(s / 3600) + "h" : std::fmod(s, 60) == 0 ? number_text(s / 60) + "m" : number_text(s) + "s";
}
std::string time_text(double s) { return std::fmod(s, 3600) == 0 && s > 0 ? number_text(s / 3600) + " h" : std::fmod(s, 60) == 0 && s > 0 ? number_text(s / 60) + " min" : number_text(s) + " s"; }

// A size as it is kept: a number in the unit of the option, or a share of the whole. False: it is none.
bool size_from(const Option& o, const std::string& text, Json& v) {
    double x = 0;
    std::string unit;
    if (!number_and_unit(text, x, unit) || x < 0) return false;
    if (unit == "%") {
        if (x <= 0 || x > 100 || std::string_view(o.unit) != "GB") return false;
        v = json_of(number_text(x) + "%");
        return true;
    }
    const std::string own = lower(o.unit);
    if (own == "gb") {
        if (unit == "mb" || unit == "mib" || unit == "m") x /= 1024;
        else if (unit == "tb" || unit == "tib" || unit == "t") x *= 1024;
        else if (!unit.empty() && unit != "gb" && unit != "gib" && unit != "g") return false;
    } else if (own == "mb") {
        if (unit == "gb" || unit == "gib" || unit == "g") x *= 1024;
        else if (!unit.empty() && unit != "mb" && unit != "mib" && unit != "m") return false;
    } else if (!unit.empty() && unit != own) {
        return false;
    }
    v = json_of(x);
    return true;
}

int vocab_of(Family f) { return f == Muse ? 202048 : 248320; }

bool pairs_from(const Json& given, Family f, Json& kept, std::string& err) {
    std::map<long long, double> all;
    const auto add = [&](const std::string& id, double bias) {
        char* end = nullptr;
        const long long n = std::strtoll(id.c_str(), &end, 10);
        if (id.empty() || *end || n < 0 || n >= vocab_of(f)) { err = "'" + id + "' is not the id of a token of " + family_name(f) + "."; return false; }
        if (!(bias >= -100 && bias <= 100)) { err = "-100 to 100 for each token."; return false; }
        all[n] = bias;
        return true;
    };
    if (given.type == Json::Obj) {
        for (const auto& [id, bias] : given.o)
            if (!add(id, bias.type == Json::Num ? std::strtod(bias.s.c_str(), nullptr) : 1e9)) return false;
    } else if (given.type == Json::Arr) {                    // [{"token": 1234, "value": -100}]
        for (const Json& one : given.a) {
            const Json *token = one.get("token"), *bias = one.get("value");
            if (!add(token ? token->s : "", bias && bias->type == Json::Num ? std::strtod(bias->s.c_str(), nullptr) : 1e9)) return false;
        }
    } else {
        std::stringstream in(given.s);
        for (std::string pair; std::getline(in, pair, ',');) {
            const size_t colon = pair.find(':');
            double bias = 0;
            std::string rest;
            if (colon == std::string::npos || !number_and_unit(pair.substr(colon + 1), bias, rest) || !rest.empty()) { err = "Pairs of token id and value, for example 1234:-100, 77:5."; return false; }
            if (!add(trimmed(pair.substr(0, colon)), bias)) return false;
        }
    }
    if (all.size() > 300) { err = "At most 300 tokens."; return false; }
    kept = Json();
    if (all.empty()) return true;
    kept.type = Json::Obj;
    for (const auto& [id, bias] : all) kept.o.emplace_back(std::to_string(id), json_of(bias));
    return true;
}

// The forms of the KV cache under their usual names.
bool kv_from(const std::string& text, Family f, Json& kept, std::string& err) {
    KvForms forms;
    if (!parse_kv_forms(lower(trimmed(text)), forms)) { err = "FP16, BFuzed16, BFuzed16/8, INT8, BFuzed8/4, NVFP4 or INT4, or a type for the keys and one for the values."; return false; }
    if (f == Qwen && forms.k != forms.v && (forms.k == KvForm::Fp16 || forms.v == KvForm::Fp16)) { err = "With Qwen 4 35B FP16 is for keys and values together only."; return false; }
    kept = json_of(kv_forms_name(forms));
    return true;
}

bool same_for_both(const Option& o) { return o.low.qwen == o.low.muse && o.high.qwen == o.high.muse; }

std::string bounds_text(const Option& o, Family f) {
    const auto say = [&](double v) { return is_time(o) ? time_text(v) : counts_in_k(o) ? value_text(o, f, json_of(v)) : grouped(v); };
    const bool unit = o.unit && !is_time(o) && !counts_in_k(o);
    const std::string more = std::string(unit ? std::string_view(o.unit) == "%" ? " %" : " " + std::string(o.unit) : "") + (same_for_both(o) ? "" : " with this model") + ".";
    return std::string(std::string_view(o.key) == "unload-after" ? "Never, after each request, or " : o.zero ? std::string(o.zero) + ", or " : "") + say(o.low.of(f)) + " to " + say(o.high.of(f)) + more;
}

bool number_ok(const Option& o, Family f, double& v, std::string& err) {
    if (std::string_view(o.key) == "seed" && (v != std::floor(v) || v < o.low.of(f) || v > o.high.of(f))) { err = "A whole number, 0 or larger."; return false; }
    const bool whole = o.kind != Kind::Number && o.kind != Kind::Size;
    if (whole && v != std::floor(v)) { err = "A whole number: " + bounds_text(o, f); return false; }
    if ((v < o.low.of(f) || v > o.high.of(f)) && !(v == 0 && o.zero) && !(is_time(o) && std::any_of(o.choices.begin(), o.choices.end(), [&](const Choice& c) { return std::strtod(c.value, nullptr) == v; }))) {
        err = bounds_text(o, f);
        return false;
    }
    if (!whole) v = std::round(v * 1e6) / 1e6;
    return true;
}

}  // namespace

Json json_of(bool v) { Json j; j.type = Json::Bool; j.b = v; return j; }
Json json_of(double v) { Json j; j.type = Json::Num; j.s = number_text(v); return j; }
Json json_of(const std::string& v) { Json j; j.type = Json::Str; j.s = v; return j; }

bool take_value(const Option& o, Family f, const Json& given, Json& kept, std::string& err) {
    kept = Json();
    if (given.type == Json::Null || (given.type == Json::Str && trimmed(given.s).empty())) return true;          // Auto
    const bool text = given.type == Json::Str, number = given.type == Json::Num;
    double v = number ? std::strtod(given.s.c_str(), nullptr) : 0;
    if (number && !std::isfinite(v)) { err = "Not a number."; return false; }
    switch (o.kind) {
        case Kind::Switch: {
            const std::string t = text ? lower(trimmed(given.s)) : "";
            if (given.type == Json::Bool) kept = given;
            else if (t == "on" || t == "true" || t == "off" || t == "false") kept = json_of(t == "on" || t == "true");
            else { err = "On or off."; return false; }
            return true;
        }
        case Kind::Choice: case Kind::List: {
            const std::string t = text ? trimmed(given.s) : number ? number_text(v) : "";
            if (std::string_view(o.key) == "kv") return kv_from(t, f, kept, err);
            const std::vector<const Choice*> all = choices_of(o, f);
            for (const Choice* c : all)
                if (c->value && t == c->value) { kept = json_of(t); return true; }
            if (t == "auto") return true;
            if (o.kind == Kind::List && !t.empty() && t.size() <= 300) {          // cards and models: only the computer knows which there are
                if (std::string_view(o.key) != "gpu") { kept = json_of(t); return true; }
                std::vector<std::string> cards;
                std::stringstream in(t);
                for (std::string c; std::getline(in, c, ',');) cards.push_back(trimmed(c));
                const bool ok = !cards.empty() && cards.size() <= 2 && std::all_of(cards.begin(), cards.end(), [](const std::string& c) { return !c.empty() && c.size() <= 3 && c.find_first_not_of("0123456789") == std::string::npos; }) &&
                                (cards.size() == 1 || cards[0] != cards[1]);
                if (!ok) { err = "One GPU or two, by their numbers: 0, or 0,1."; return false; }
                kept = json_of(cards.size() == 1 ? cards[0] : cards[0] + "," + cards[1]);
                return true;
            }
            err = "One of these: ";
            for (const Choice* c : all) err += std::string(c == all.front() ? "" : ", ") + c->title;
            err += ".";
            return false;
        }
        case Kind::Number: case Kind::Count: case Kind::Steps: {
            if (text) {
                std::string unit;
                if (is_time(o) ? !time_from(given.s, v) : !number_and_unit(given.s, v, unit)) { err = bounds_text(o, f); return false; }
                if (unit == "k" || unit == "m") v *= unit == "k" ? 1024 : 1048576;
                else if (!unit.empty() && !(o.unit && unit == lower(o.unit))) { err = bounds_text(o, f); return false; }
            } else if (!number) { err = bounds_text(o, f); return false; }
            if (!number_ok(o, f, v, err)) return false;
            kept = json_of(v);
            return true;
        }
        case Kind::Size: {
            if ((!text && !number) || !size_from(o, text ? given.s : number_text(v), kept)) { err = std::string("A size, for example ") + (std::string_view(o.unit) == "GB" ? "24 GB or 75 %." : std::string_view(o.unit) == "MB" ? "256 MB." : "10 MB/s."); return false; }
            if (kept.type == Json::Str) return true;
            v = std::strtod(kept.s.c_str(), nullptr);
            if (v == 0 && !o.zero && o.low.of(f) != 0) { err = "More than 0."; return false; }
            if (!number_ok(o, f, v, err)) return false;
            kept = json_of(v);
            return true;
        }
        case Kind::Pairs:
            if (!text && given.type != Json::Obj && given.type != Json::Arr) { err = "Pairs of token id and value."; return false; }
            return pairs_from(given, f, kept, err);
        case Kind::Lines: {
            std::vector<std::string> lines;
            if (given.type == Json::Arr) for (const Json& x : given.a) lines.push_back(x.type == Json::Str ? trimmed(x.s) : "");
            else { std::stringstream in(given.s); for (std::string l; std::getline(in, l);) lines.push_back(trimmed(l)); }
            for (const std::string& l : lines)
                if (!l.empty() && std::none_of(kept.a.begin(), kept.a.end(), [&](const Json& x) { return x.s == l; })) kept.type = Json::Arr, kept.a.push_back(json_of(l));
            return true;
        }
        case Kind::Files:
            if (given.type != Json::Arr) { err = "A list of files."; return false; }
            for (const Json& x : given.a) {
                const Json *path = x.type == Json::Obj ? x.get("path") : &x, *scale = x.type == Json::Obj ? x.get("scale") : nullptr, *on = x.type == Json::Obj ? x.get("on") : nullptr;
                const double s = scale && scale->type == Json::Num ? std::strtod(scale->s.c_str(), nullptr) : 1;
                if (!path || path->type != Json::Str || path->s.empty()) { err = "A list of files."; return false; }
                if (!(s >= 0 && s <= 2)) { err = "0 to 2 for the scale of an adapter."; return false; }
                Json one;
                one.type = Json::Obj;
                one.o = {{"path", *path}, {"scale", json_of(s)}, {"on", json_of(!on || on->type != Json::Bool || on->b)}};
                kept.type = Json::Arr;
                kept.a.push_back(one);
            }
            return true;
        case Kind::Programs: {
            Json all;
            for (const auto& [path, what] : given.o) {
                if (what.type == Json::Null) continue;
                if (path.empty() || path.size() > 32000 || what.type != Json::Str || (what.s != "pause" && what.s != "nothing")) { err = "Programs by their path, each with \"pause\" or \"nothing\"."; return false; }
                all.type = Json::Obj;
                all.o.emplace_back(path, what);
            }
            if (given.type != Json::Obj) { err = "Programs by their path."; return false; }
            kept = all;
            return true;
        }
        case Kind::Level: {
            const std::string t = text ? trimmed(given.s) : "";
            if (t.empty() || t.size() > 1000 || std::any_of(t.begin(), t.end(), [](unsigned char c) { return c < 32 || c == 127; })) { err = "\"nothing\", \"last\", or a model."; return false; }
            kept = json_of(t == "none" ? std::string("nothing") : t);
            return true;
        }
        case Kind::Folder: case Kind::File: case Kind::State: case Kind::Text: case Kind::Long: case Kind::Keys: case Kind::Secret: {
            if (!text) { err = "A text."; return false; }
            std::string t = o.kind == Kind::Long ? given.s : trimmed(given.s);
            const bool path = o.kind == Kind::Folder || o.kind == Kind::File || o.kind == Kind::State;
            if (path && t.size() > 1 && t.front() == '"' && t.back() == '"') t = t.substr(1, t.size() - 2);                 // as Windows copies a path
            const size_t most = o.kind == Kind::Long ? 200000 : path ? 32000 : 200;
            if (t.size() > most || std::any_of(t.begin(), t.end(), [&](unsigned char c) { return (c < 32 && !(o.kind == Kind::Long && (c == '\n' || c == '\r' || c == '\t'))) || c == 127; })) {
                err = t.size() > most ? "Too long." : "One line.";
                return false;
            }
            if (!t.empty()) kept = json_of(t);
            return true;
        }
        case Kind::Apart: break;
    }
    err = "This cannot be set.";
    return false;
}

AskedLevel asked_level(const std::string& value) {
    const size_t colon = value.rfind(':');
    const bool drive = colon == 1 || (colon != std::string::npos && value.find_first_of("/\\", colon) != std::string::npos);
    if (colon == std::string::npos || drive) return {value, ""};
    const std::string behind = trimmed(value.substr(colon + 1));
    if (!behind.empty() && behind.find_first_not_of("0123456789.") == std::string::npos) return {value, ""};                      // "qwen4-35b:6.59": its level
    return {trimmed(value.substr(0, colon)), behind};
}

Json standard_value(const Option& o, Family f) {
    Json v;
    if (const char* s = o.standard.of(f)) value_from(o, {s}, v);
    if (v.type == Json::Null && o.standard.of(f) && std::string_view(o.standard.of(f)) != "auto") v = o.kind == Kind::Switch ? json_of(std::string_view(o.standard.of(f)) == "on") : json_of(std::string(o.standard.of(f)));
    return v;
}

std::string value_text(const Option& o, Family f, const Json& v) {
    if (v.type == Json::Null) return "Auto";
    if (v.type == Json::Bool) return v.b ? "On" : "Off";
    const std::string t = v.type == Json::Num || v.type == Json::Str ? v.s : "";
    for (const Choice* c : choices_of(o, f))
        if (c->value && t == c->value) return c->title;
    if (v.type == Json::Num) {
        const double x = std::strtod(v.s.c_str(), nullptr);
        if (x == 0 && o.zero) return o.zero;
        if (std::string_view(o.key) == "suffix-draft") return "from " + grouped(x) + " tokens";
        if (is_time(o)) return (std::string_view(o.key) == "unload-after" ? "After " : "") + time_text(x);
        if (counts_in_k(o) && std::fmod(x, 1024) == 0) return std::fmod(x, 1048576) == 0 && x > 0 ? number_text(x / 1048576) + "M" : number_text(x / 1024) + "K";
        const bool unit = o.unit && (o.kind == Kind::Size || std::string_view(o.unit) == "%" || std::string_view(o.unit) == "MB");
        return grouped(x) + (unit ? " " + std::string(o.unit) : "");
    }
    if (v.type == Json::Str && o.kind == Kind::Size && !t.empty() && t.back() == '%') return t.substr(0, t.size() - 1) + " %";
    if (std::string_view(o.key) == "kv") {                    // two types that have no name together
        const size_t cut = t.find('/');
        const auto name = [&](const std::string& form) {
            for (const Choice& c : kKvForms)
                if (form.compare(0, std::string_view(c.value).size(), c.value) == 0) return std::string(c.title) + form.substr(std::string_view(c.value).size());
            return form;
        };
        return cut == std::string::npos ? name(t) : name(t.substr(0, cut)) + " / " + name(t.substr(cut + 1));
    }
    const auto count = [](size_t n, const char* what, const char* many) { return std::to_string(n) + " " + (n == 1 ? what : many); };
    if (v.type == Json::Arr) return o.kind == Kind::Files ? count(v.a.size(), "adapter", "adapters") : v.a.size() == 1 && v.a[0].type == Json::Str ? v.a[0].s : count(v.a.size(), "entry", "entries");
    if (v.type == Json::Obj) return o.kind == Kind::Programs ? count(v.o.size(), "program", "programs") : count(v.o.size(), "token", "tokens");
    return t;
}

// ---------------------------------------------------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------------------------------------------------

std::vector<std::string> words_for(const Option& o, const Json& v) {
    if (v.type == Json::Null || o.of) return {};
    const std::string flag = o.flag();
    switch (v.type) {
        case Json::Bool: {
            const char* const w = v.b ? o.yes : o.no;
            if (!w) return {};
            return *w ? std::vector<std::string>{flag, w} : std::vector<std::string>{flag};
        }
        case Json::Num:
            if (std::string_view(o.key) == "reasoning-budget-tokens" && v.s == "0") return {flag, "-1"};                       // no limit, as everybody says it on a command line
            return {flag, is_time(o) ? std::string_view(o.key) == "unload-after" && v.s == "10" ? "request" : time_word(std::strtod(v.s.c_str(), nullptr)) : v.s};
        case Json::Str: return {flag, v.s};
        case Json::Arr: {
            std::vector<std::string> w;
            for (const Json& x : v.a) {
                if (x.type == Json::Str) { w.push_back(flag), w.push_back(x.s); continue; }
                const Json *path = x.get("path"), *scale = x.get("scale"), *on = x.get("on");
                if (o.kind != Kind::Files || !path || (on && !on->b)) continue;
                w.push_back(flag);
                w.push_back(path->s + (scale && scale->s != "1" ? ":" + scale->s : ""));
            }
            return w;
        }
        case Json::Obj: {
            std::string all;
            for (const auto& [id, bias] : v.o) all += (all.empty() ? "" : ",") + id + ":" + bias.s;
            return {flag, all};
        }
        default: return {};
    }
}

bool number_fits(const Option& o, const std::string& word, std::string& bounds) {
    if ((o.kind != Kind::Number && o.kind != Kind::Count && o.kind != Kind::Steps) || std::string_view(o.key) == "seed") return true;               // (a seed may be larger than any number of the page)
    Json v, kept;
    const bool number = value_from(o, {word}, v);
    if (number && v.type == Json::Null) return true;          // auto
    if (std::string_view(o.key) == "reasoning-budget-tokens" && !(number && take_value(o, Qwen, v, kept, bounds))) return bounds = "-1 (no limit) to " + grouped(o.high.qwen) + " tokens", false;
    if (is_time(o)) {                                         // as it is typed
        if (number && take_value(o, Qwen, v, kept, bounds)) return true;
        bounds = std::string(std::string_view(o.key) == "unload-after" ? "never, request, or " : "") + "a time such as 10m or 2h (" + time_text(o.low.of(Qwen)) + " to " + time_text(o.high.of(Qwen)) + ")";
        return false;
    }
    for (const Family f : {Muse, Qwen}) {
        if (!o.has(f)) continue;
        std::string err;
        if (number && take_value(o, f, v, kept, err)) return true;
        if (bounds.empty()) bounds = number ? err : bounds_text(o, f);
    }
    if (!bounds.empty() && bounds.back() == '.') bounds.pop_back();
    if (bounds.size() > 1 && std::islower(static_cast<unsigned char>(bounds[1]))) bounds[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(bounds[0])));
    if (bounds[0] == 'A' && bounds[1] == ' ') bounds[0] = 'a';
    return false;
}

std::vector<std::string> values_given(const std::vector<std::string>& words, std::string_view flag) {
    std::vector<std::string> all;
    for (size_t i = 0; i < words.size(); ++i) {
        const Option* const o = option_named(words[i]);
        if (!o) continue;
        const bool value = o->arg && i + 1 < words.size() && !(o->arg[0] == '[' && option_named(words[i + 1]));
        if (words[i] == flag) all.push_back(value ? words[i + 1] : "");
        i += value;                                           // what stands behind an option is no option, whatever it looks like
    }
    return all;
}

bool value_from(const Option& o, const std::vector<std::string>& words, Json& v) {
    v = Json();
    if (o.kind == Kind::Switch) {
        const std::string w = words.empty() ? "" : words[0];
        if (o.yes && w == o.yes) { v = json_of(true); return true; }
        if (o.no && w == o.no) { v = json_of(false); return true; }
        if (w == "on" || w == "off") { v = json_of(w == "on"); return true; }
        return false;
    }
    if (words.empty()) return false;
    const std::string& w = words[0];
    double x = 0;
    std::string unit, err;
    if (w == "auto") return true;
    if (std::string_view(o.key) == "reasoning-budget-tokens" && w == "-1") return v = json_of(0.0), true;
    if (std::string_view(o.key) == "port") {                  // its usual number has a name, for whoever does not know it
        std::string word = w;
        for (char& c : word) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (word == "default") return v = json_of(std::strtod(o.standard.of(Qwen), nullptr)), true;
    }
    switch (o.kind) {
        case Kind::Number: case Kind::Count: case Kind::Steps:
            if (is_time(o) ? !time_from(w, x) : !number_and_unit(w, x, unit)) return false;
            if (unit == "k" || unit == "m") x *= unit == "k" ? 1024 : 1048576;                 // 128K
            else if (!unit.empty()) return false;
            v = json_of(x);
            return true;
        case Kind::Size:
            if (w == "off") { v = json_of(0.0); return true; }
            return size_from(o, w, v);
        case Kind::Pairs: {
            Json text = json_of(w);
            return pairs_from(text, Qwen, v, err);
        }
        case Kind::Files: {
            // <path>[:<scale>]; a drive has a colon, too
            const size_t colon = w.rfind(':');
            const bool scaled = colon != std::string::npos && colon > 1 && number_and_unit(w.substr(colon + 1), x, unit) && unit.empty();
            Json one;
            one.type = Json::Obj;
            one.o = {{"path", json_of(scaled ? w.substr(0, colon) : w)}, {"scale", json_of(scaled ? x : 1.0)}, {"on", json_of(true)}};
            v.type = Json::Arr;
            v.a = {one};
            return true;
        }
        case Kind::Lines:
            v.type = Json::Arr;
            v.a = {json_of(w)};
            return true;
        default:
            v = json_of(w);
            return true;
    }
}

namespace {
constexpr const char* kSections[] = {"Model", "Prompt and reply", "Sampling", "Speed", "Memory", "Loading", "Server", "Images, video and documents", "Other"};

// "auto", "bfuzed16", "20, [Muse] 64": what counts when nobody has said anything; empty: there is nothing to say about it.
std::string usual_value(const Option& o) {
    const char *const q = o.standard.qwen, *const m = o.standard.muse;
    if (o.kind == Kind::Switch && ((o.yes && !*o.yes && !o.arg) || !o.yes)) return "";                              // (said alone: it is off)
    if (std::string_view(o.key) == "alias" || std::string_view(o.key) == "sampling") return "";
    if (is_time(o) && q) return time_word(std::strtod(q, nullptr));
    if (q && m) return std::string_view(q) == m || o.families != Both ? o.families == Muse ? m : q : std::string(q) + ", [Muse] " + m;
    if (!o.setting() || o.kind == Kind::Folder || o.kind == Kind::State) return o.kind == Kind::Choice ? "auto" : "";
    if (o.kind == Kind::Choice) return "auto";
    const char* const text = o.standard_text.qwen;
    return text && text == o.standard_text.muse && std::string_view(text).size() < 26 ? text : "auto";
}

// "  -c, --ctx-size <N>          context length in tokens, prompt and reply together (default: auto)", the text from column `at` on.
void help_line(std::string& s, const Option& o, const char* arg, const std::string& text, size_t at, size_t width) {
    const std::string left = std::string("  ") + (o.brief ? std::string(o.brief) + ", " : "    ") + o.flag() + (arg ? " " + std::string(arg) : "");
    s += left + (left.size() + 2 > at ? "\n" + std::string(at, ' ') : std::string(at - left.size(), ' '));
    const std::string usual = text.find("(default") == std::string::npos ? usual_value(o) : "";
    std::string all = text + (usual.empty() ? "" : " (default:~" + usual + ")");
    if (const size_t from = all.find("(default: "); from != std::string::npos) all[from + 9] = '~';                    // what is in brackets stays with its first word
    size_t column = at;
    std::stringstream in(all);
    bool first = true;
    for (std::string word; in >> word; first = false) {
        if (!first && column + 1 + word.size() > width) s += "\n" + std::string(at, ' '), column = at;
        else if (!first) s += " ", ++column;
        std::replace(word.begin(), word.end(), '~', ' ');
        s += word, column += word.size();
    }
    s += "\n";
}

// `bfuzed serve` and `bfuzed run` are what these two are called: the lines of the usage have them.
bool is_a_word(const Option& o) { return std::string_view(o.key) == "serve" || std::string_view(o.key) == "chat"; }

constexpr const char* kUsage = "Usage:\n"
                               "  bfuzed serve [model] [options]      server with API and web interface\n"
                               "  bfuzed run [model] [\"prompt\"]       chat, or one reply\n"
                               "  bfuzed download <model>             download a model\n"
                               "  bfuzed status | load [model] | unload | pause [time] | resume | stop\n";

std::string all_options() {
    std::string s = std::string(kProductName) + " " + kProductVersion + ", all options\n\n" + kUsage + "\n[Qwen], [Muse]: for one of the two models only. Sizes: GB (24, 512MB) or a share (75%).\n";
    for (const std::string_view section : kSections) {
        s += "\n" + std::string(section) + ":\n";
        // what is said on the command line only stands before the settings of the same subject
        for (const bool first : {true, false})
            for (const Option& o : kOptions)
                if (o.section && section == o.section && !is_a_word(o) && first == (o.scope >= Scope::Server && section != "Sampling"))
                    help_line(s, o, o.arg, std::string(o.families == Qwen ? "[Qwen] " : o.families == Muse ? "[Muse] " : "") + (o.terminal ? o.terminal : o.title), 34, 100);
    }
    return s;
}

std::string options_about(const std::string& word) {
    const std::string wanted = lower(word.substr(std::min(word.size(), word.find_first_not_of('-'))));
    std::string s;
    for (const Option& o : kOptions) {
        if (!o.section || is_a_word(o)) continue;
        const std::string all = lower(o.flag() + " " + o.key + " " + (o.brief ? o.brief : "") + " " + (o.also ? o.also : "") + " " + o.title + " " + (o.find ? o.find : ""));
        if (all.find(wanted) != std::string::npos) help_line(s, o, o.arg, std::string(o.families == Qwen ? "[Qwen] " : o.families == Muse ? "[Muse] " : "") + (o.terminal ? o.terminal : o.title), 34, 100);
    }
    return s;
}

}  // namespace

std::string help_text(const std::string& word) {
    if (word == "all") return all_options();
    if (!word.empty()) return options_about(word);
    struct Common { const char *key, *arg, *text; };
    static constexpr Common kCommon[] = {
        {"model", "<name|path>", "model, e.g. qwen4-35b:6.59"}, {"max-seq", "<N>", "context length in tokens"}, {"port", "<N>", "port"}, {"host", "<address>", "address to listen on"},
        {"api-key-file", "<file>", "key that other computers must send"}, {"parallel", "<N>", "requests at once"}, {"gpu", "<N[,N]>", "GPUs, numbered as in nvidia-smi"}, {"vram", "<GB|%>", "VRAM limit"},
        {"kv", "<type>", "KV cache type (default: bfuzed16, lossless)"}, {"vision", "dynamic", "accept images and video (default: off)"}, {"open", nullptr, "open the web interface in the browser"},
        {"config", "<file>", "models and options from a JSON file"}, {"verbose", nullptr, "memory plan and measurements"}, {"help", "[word|all]", "search the options, or list all"}, {"version", nullptr, "print the version"}};
    std::string s = std::string(kProductName) + " " + kProductVersion + ": runs " + kModelAlias + " and " + kMuseModelAlias + " on NVIDIA GPUs\n"
        "\n" + kUsage +
        "\n"
        "Examples:\n"
        "  bfuzed serve qwen4-35b:6.59\n"
        "  bfuzed serve --host 0.0.0.0 --api-key-file key.txt\n"
        "  bfuzed run qwen4-35b:6.59 \"Write a haiku about GPUs.\"\n"
        "\n"
        "Common options:\n";
    for (const Common& c : kCommon) help_line(s, *option(c.key), c.arg, c.text, 31, 90);
    return s;
}

std::string help_json() {
    const auto bound = [](const Per<double>& p) -> Raw {
        if (std::fabs(p.qwen) == kNoBound) return {"null"};
        return p.qwen == p.muse ? Raw{number_text(p.qwen)} : Raw{JsonObject()(family_id(Qwen), Raw{number_text(p.qwen)})(family_id(Muse), Raw{number_text(p.muse)}).str()};
    };
    const auto words = [](const Per<const char*>& p) -> Raw {
        const bool same = p.qwen == p.muse || (p.qwen && p.muse && std::string_view(p.qwen) == p.muse);
        return same ? Raw{json_text(p.qwen)} : Raw{JsonObject()(family_id(Qwen), p.qwen)(family_id(Muse), p.muse).str()};
    };
    std::string all;
    for (const Option& o : kOptions) {
        JsonArray models, choices, find;
        for (const Family f : {Qwen, Muse}) if (o.has(f)) models(family_id(f));
        for (const Choice& c : o.choices) {
            JsonArray of;
            for (const Family f : {Qwen, Muse}) if (c.families & f) of(family_id(f));
            choices(JsonObject()("value", c.value)("title", c.title)("text", c.text)("figure", c.figure)("models", of));
        }
        std::stringstream in(o.find ? o.find : "");
        for (std::string w; std::getline(in, w, ',');) find(trimmed(w));
        JsonArray also;
        if (o.brief) also(o.brief);
        std::stringstream names(o.also ? o.also : "");
        for (std::string w; std::getline(names, w, ',');) also(trimmed(w));
        JsonObject j;
        j("key", o.key)("option", o.section ? Raw{json_text(o.flag())} : Raw{"null"})("also", also)("argument", o.arg)("section", o.section)("terminal", o.terminal)("title", o.full ? o.full : o.title)("help", o.help)("more", o.more)("find", find)
            ("scope", word(o.scope))("subject", o.subject)("part", o.part)("depth", word(o.depth))("kind", word(o.kind))("models", models)
            ("min", bound(o.low))("max", bound(o.high))("step", o.step ? Raw{number_text(o.step)} : Raw{"null"})("unit", o.unit)("zero", o.zero)("choices", choices)("auto", words(o.standard))("auto_text", words(o.standard_text))
            ("applies", o.restart ? "restart" : o.reload ? "reload" : "now");
        all += (all.empty() ? "" : ",\n") + j.str();
    }
    return "{\"version\": " + json_text(kProductVersion) + ", \"options\": [\n" + all + "\n]}\n";
}

}  // namespace bfuzed::config
