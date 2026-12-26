# Models and files

Which level fits your computer, which files a model needs, and where they are kept. All of it is under **Models** in the interface.

BFuzed runs two models: [Qwen 4 35B](qwen-4-35b.md) and [Muse Glimmer 1.5 30B](muse-glimmer.md). Both read text, images, video and documents, reason, and call tools, and both make [embeddings](api.md#embeddings). BFuzed runs its own files (`.bfuzed`); GGUF files and other models do not work.

## Levels

Each model comes in several levels (quantizations), listed under **Quantization**. The number of a smaller level is its average of bits per weight: more bits are closer to the original, and larger. **BFuzed16 is lossless**, bit for bit the model as it was published, and named after the 16 bits it restores.

One level is **recommended** for your computer: the closest to the original that runs well on it. You can keep several and change between them with one click.

How close a level is to the original is shown as **Top-1 match**: how often it chooses the same token as the original would. How the compression works and how this is measured: [bfuzed.com/research](https://bfuzed.com/research).

## What fits

Before the download, BFuzed says how a level will fit on your computer:

| Fit | What it means |
|---|---|
| Fits in VRAM | The fastest way |
| 87 % in VRAM, rest in RAM | Qwen 4 35B gets slower, but much less than Muse Glimmer 1.5 30B, because only a part of it works on each token. With Muse Glimmer, every token reads all of it |
| from disk | RAM is short as well: very slow (Qwen 4 35B only) |
| Too large for this computer | It does not load |

There are no layers to place: BFuzed decides what goes into VRAM, and moves it when other programs need room. VRAM and RAM are counted as your GPU counts them (a 24 GB card has 24 GB), files as the download pages count them.

## Files of a model

| File | Needed | |
|---|---|---|
| Level, such as `Qwen4-35B-A3B-BFuzed6.59.bfuzed` | one of them | the model |
| PLE | always, by Qwen 4 35B only | [see below](#ple) |
| DFlash2 draft model | optional | [see below](#draft-model) |
| Tokenizer | always | comes with BFuzed |

The line above the files says whether anything is missing, and the button beside it gets it. The files do not have to be in one place: three files that you chose yourself and two in the models folder are a complete model.

### PLE

A lookup table that Qwen 4 35B reads for every token: per-layer embeddings, also called engram or n-gram embedding. Every level of the model needs the same file, so you download it once. It is 41 GB because it is lossless, bit for bit.

It stays on the disk: neither VRAM nor RAM has to hold it. Keep it on a fast SSD, which can be a different one from the model's.

### Draft model

A small model that guesses the next tokens; the large one checks them all in one step. The output is the same, token for token, only faster, above all for code and lists. BFuzed uses it automatically when the file is there and there is room for it. See [Speculative decoding](settings.md#speculative-decoding).

### Tokenizer

Turns text into tokens and comes with BFuzed. You see it only if you chose another one yourself.

## Download

- **Download** at a level gets the level and whatever the model still lacks. Before the first level of a model a sheet shows all parts, the folder, and the room on the disk before and after.
- Downloads continue automatically after a lost connection, a restart or sleep. The computer stays awake until they are finished.
- Each download has **Pause**, **Resume** and **Discard**; **Speed limit** and **Pause all** are above them. Up to three run at once.
- **Load when finished** loads the level as soon as it is there.
- Every file is checked before it is used. A damaged part is fetched again, not the whole file.

Models come from Hugging Face. BFuzed asks for them only when you press **Download**.

### Download by hand

On another computer, or with a program of your own: get the files from [the page of Qwen 4 35B](https://huggingface.co/BFuzed/Qwen4-35B-A3B-BFuzed) or [the page of Muse Glimmer 1.5 30B](https://huggingface.co/BFuzed/Muse-Glimmer-1.5-30B-BFuzed) and put them anywhere below `Models`. With the command of Hugging Face (`pip install -U huggingface_hub`), in the folder of BFuzed:

```sh
hf download BFuzed/Qwen4-35B-A3B-BFuzed --local-dir Models/Qwen4-35B-A3B-BFuzed --include "*BFuzed6.59*" --include "*PLE*" --include "*DFlash2*" --include "config.json"
hf download BFuzed/Muse-Glimmer-1.5-30B-BFuzed --local-dir Models/Muse-Glimmer-1.5-30B-BFuzed --include "*BFuzed8.19*" --include "*DFlash2*" --include "config.json"
```

For another level write its number instead. **Copy the download command** in the menu of a level gives the right one.

## Files you have already

BFuzed recognizes a file by what is in it. Its name and its folder do not matter.

- **Copy them into `Models`**, directly or in folders: they show up automatically. While they are being copied, the interface says so.
- **Add from disk, Folder**: the folder is looked through, at any depth, and stays on the list. The answer says what was found, what is missing and what cannot be used, and why.
- **Add from disk, File**: this file is used. What belongs to it is looked for beside it first.
- In Studio you can also drop files or folders on the window.

BFuzed never moves, renames or changes a file you show it. Looking through a folder ends after about five seconds; for a whole drive choose a folder deeper down.

Files that cannot be used are listed under **Other files**, each with the reason.

## Folders

**Folders** shows the models folder, your other folders, and the files you chose one by one. When a file is in several places, this order decides:

1. A file you chose yourself.
2. The folder of the model file.
3. The models folder.
4. Your other folders, from top to bottom. Drag them to change the order.

**Change** at the models folder sends new downloads to another place. Files in the old one stay there and stay usable.

A folder on a drive that is not connected keeps its place, and its models come back with the drive. **Remove from the list** forgets a place and never deletes a file. **Move to another folder** in the menu of a file copies it, checks the copy, and only then deletes the original.

## Names in the API

What you write as the model in a program:

| Name | Means |
|---|---|
| `qwen4-35b`, `muse1.5-30b` | this model, at the level used last |
| `qwen4-35b:6.59` | exactly this level; `qwen4-35b:16` is the lossless one |
| `qwen4-35b:Coding` | with the preset Coding, as far as it applies without a reload |

Capital letters, spaces and hyphens do not matter. A name BFuzed does not know gets the loaded model; a level that is not downloaded is refused, with the names of those that are.

**Name in the API** in the menu of a level shows its official name and takes a **Nickname** of your own, such as `fast`: letters, digits, `-`, `_` and `.`, at most 40 and without spaces. Programs that ask for it get exactly this level.

The tick **Available on request** at a level decides whether requests may load it and whether it is in the list of names.

## Verify

Every level carries checksums. They are compared when it loads, and again while it runs, in RAM and in VRAM. **Verify** in the menu of a file reads the whole file again. **Repair** fetches only the damaged parts.

## Delete

**Delete** in the menu of a level shows what goes, what stays and how much room becomes free: only this level, or all files of the model. Files are deleted for good, not moved to the Recycle Bin. If the level is loaded, it is unloaded first.

You can also delete files with the file manager of your system. BFuzed then shows what is gone.
