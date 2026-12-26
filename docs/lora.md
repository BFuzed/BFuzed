# LoRA adapters

A LoRA adapter is a small trained change to a model, for a style, a subject or a task. BFuzed merges adapters into the weights of Qwen 4 35B when the model is loaded, so they cost no speed afterwards. Muse Glimmer 1.5 30B takes none.

## Use one

In the interface: **Settings**, **LoRA**, **Add an adapter**, then choose the file or folder. Each adapter has a switch and a strength: 1 is as trained, 0.5 half of it, and several add up. They are used from the next load on, for every request.

In the terminal:

```sh
bfuzed serve qwen4-35b:16 --lora D:\adapters\my-style
bfuzed serve qwen4-35b:16 --lora D:\adapters\my-style:0.7 --lora D:\adapters\terms
```

## Which level

Use **BFuzed16**. The smaller levels keep some of the tensors that adapters change in a compressed form that cannot take a change; if that is so, the interface says it.

An adapter that changes the experts of the model needs a merged copy of the whole model file, about 53 GB. It is written once for this set of adapters, which takes some minutes, and used again at every later load. **Stop loading** ends the writing at once. It lies in `UserData/cache/lora` or in the [folder you choose](settings.md#lora-cache-folder); a single reply in the terminal, without the server, keeps it in `lora_cache` beside the model file. **Delete unused copies** removes the ones that no adapter in the list needs, and those that were not finished.

## Formats

BFuzed recognizes them by what is in them:

| Format | What it is |
|---|---|
| PEFT | a folder with `adapter_config.json` and `adapter_model.safetensors` |
| GGUF LoRA | an adapter file (`adapter.type` `lora`) for the architecture `qwen4exp` |
| `.bfuzedlora` | the format of BFuzed itself |

The model it was trained for has to be Qwen4-35B-A3B. An adapter for another model is refused, with the reason.

## What can be adapted

For PEFT, by the names of the modules:

| Part | Modules |
|---|---|
| Attention | `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj`, `self_attn.indexer.index_qk_proj` |
| Linear attention | `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` |
| Shared expert and routers | `mlp.shared_expert.gate_proj`, `up_proj`, `down_proj`, `mlp.shared_expert_gate`, `mlp.gate` |
| Experts | `mlp.experts.E.gate_proj`, `up_proj`, `down_proj`, and `mlp.experts` as one parameter |
| Others | `ple.value_proj`, `lm_head`, the MTP block |

`r`, `lora_alpha`, `use_rslora`, `rank_pattern` and `alpha_pattern` are respected; tensors may be BF16, F16 or F32. DoRA, biases, `fan_in_fan_out`, `modules_to_save` and embedding adapters are refused.

For GGUF: `attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_exps`, `ple_value`, `token_embd` and `output`. Any other tensor is refused with its name.

## How it is merged

For each tensor: `W + strength x (alpha / r) x B x A`, in FP32, rounded once to BF16. Several adapters are added before that rounding. An adapter with a very small effect can partly get lost in it, as with every merge into BF16 weights.

Conversations in the prompt cache belong to the adapters they were made with, and are not used with others.
