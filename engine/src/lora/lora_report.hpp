#pragma once
// bfuzed-engine --check-lora --model FILE --lora PATH[:SCALE] ... [--lora-cache-dir DIR]: whether these adapters can be merged into this model, asked beside a running engine and before a load. No CUDA.
// One line of JSON on standard output:
//   {"adapters": [{"path": "...", "ok": false, "why": "It was made for another model.", "detail": "LoRA module ..."}], "fits": false,
//    "copy": {"path": "...", "there": false, "bytes": 52658876704}}        copy: adapters that change the experts need a merged copy of the model; null: these do not
#include <string>
#include <vector>

namespace bfuzed::lora {
int report_lora(const std::vector<std::string>& words);       // the exit code: 0, or 2 for words it does not know

}  // namespace bfuzed::lora
