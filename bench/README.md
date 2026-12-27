# Benchmark data

The figures behind [bfuzed.com/benchmarks](https://bfuzed.com/benchmarks) and the model pages, as JSON.

| File | Content |
|---|---|
| `levels.json` | Every level: file size, VRAM, RAM, KLD and Top-1 match |
| `benchmarks.json` | Speed of one request for each level and GPU |
| `compare.json` | Other formats and engines beside the levels of BFuzed: sizes, distance from the original, speed, and the settings of the engines |
| `peaks.json` | The highest speeds on an RTX 5090 |
| `prompts.json` | What was asked, word for word, to run the same test with another program |
| `values.json` | Every figure by its name, as text |

## How it was measured

- **Speed:** one request at a time, with speculative decoding, at temperature 0.6, top-p 0.95, top-k 20. The default temperature of BFuzed is 1.0; the rows under `default` show the speeds there, most of them the same within the scatter. Generation takes two prompts of each kind with 600 tokens each, prefill a new prompt of 32K tokens. Every GPU got the same prompts. The RTX 5090 ran on Windows, the others on Linux. First token is the time to the first token of a short question.
- **Scatter:** the same test repeated gives results within about 5%. The speed after 32K is that of a single reply and depends on its text: with other random seeds it was up to 20% faster or slower.
- **Quality:** KLD is the distance between the probabilities for the next token and those of the original, averaged over all tokens; 0 is identical. Top-1 match counts how often both put the same token first. The field `measured` names the texts and the reference.

The two tables of Qwen 4 35B in `levels.json` and `compare.json` use different texts. Compare figures only within one file. UD-Q8_K_XL and MXFP8 were rebuilt from the original weights the way these files store them; samples of the files hold the same values.

[How the compression works](https://bfuzed.com/research)
