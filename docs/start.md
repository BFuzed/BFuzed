# Getting started

From the download to the first reply. BFuzed is a free inference engine: it runs a large language model on your own NVIDIA GPU and serves it to the programs you use: chat applications, coding agents, your own scripts. Prompts and replies stay on your computer.

## What you need

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 30, 40 or 50 series, 8 GB of VRAM or more, 10 GB for Qwen 4 35B |
| Driver | 580 or newer |
| RAM | 16 GB or more; for Qwen 4 35B on a GPU with less than 32 GB of VRAM 32 to 48 GB |
| Disk | 18 GB for the smallest model, 72 GB for Qwen 4 35B; an SSD |
| Windows | Windows 10 (version 1903 or newer) or Windows 11, 64-bit |
| Linux | x86-64 with glibc 2.38 or newer (Ubuntu 24.04, Debian 13, Fedora 39) and libcurl |

BFuzed checks your computer when it starts and says which model fits. You do not have to work it out yourself.

## Choose an edition

| Edition | What it is |
|---|---|
| BFuzed Studio for Windows | A desktop app with a tray icon and a mini window. It frees the GPU when a game starts |
| BFuzed for Windows | The interface opens in your browser. Everything also works from the terminal |
| BFuzed for Linux | The same for Linux, also for a server without a screen |

All three hold the same engine, the same server and the same interface. You can switch between the two Windows editions later: [unpack one over the other](updates.md#from-one-edition-to-the-other).

## Start it

**Windows.** Unpack the whole ZIP file to a folder you can write to, for example `D:\BFuzed`. Then double-click `BFuzed Studio.exe` or `bfuzed.exe`. `bfuzed.exe` opens a console window and your browser. The console window is the server: BFuzed ends when you close it.

Windows may say "Windows protected your PC", because BFuzed has no code-signing certificate. Press **More info**, then **Run anyway**. How to make sure that the file is the right one: [Check a download](updates.md#check-a-download).

**Linux.** Unpack the archive and start the program:

```sh
sudo apt install libcurl4
tar xzf BFuzed-*-linux-x64.tar.gz
cd BFuzed
./bfuzed --open
```

`--open` opens the interface in your browser, `./bfuzed serve` only prints its address. For a computer without a screen: [Linux and servers](linux.md).

The address of the interface is `http://127.0.0.1:8816`.

## Get a model

The first start asks one question: which model? BFuzed recommends one that suits your GPU, and says how large the download is, where it goes and how fast it will be.

- **Download and start** fetches it, checks it and loads it. You can close the window or use the computer meanwhile. An interrupted download continues where it stopped.
- **Smaller download** offers a model that is ready sooner.
- **All models** shows every model and level with what fits your computer.
- **I have model files already** uses files from any folder or drive. See [Files you have already](models.md#files-you-have-already).

Qwen 4 35B has a second file, the [PLE](models.md#ple), of 41 GB. You need it once, whatever levels you use later.

## Ask it something

When the engine says **Ready**, press **Ask** below it, with the suggested question or your own. That is only a test: BFuzed has no chat window of its own. It serves the model to the programs you use, and they all ask for the same three things:

| | |
|---|---|
| Base URL | `http://127.0.0.1:8816/v1` |
| API key | not needed; if a program insists, write anything |
| Model name | `qwen4-35b` or `muse1.5-30b`; a name that BFuzed does not know gets the loaded model |

For Claude Code, Codex, Open WebUI, Continue, Cline, OpenCode, Python and curl there is a recipe with everything filled in, in the interface under **API** and here: [Connect a client](connect.md).

You can connect them while the model is still being downloaded.

## What happens from now on

- **You do not have to load anything.** The first request loads the model. After an hour without requests it is unloaded, and your GPU is free again. The next request loads it again. See [Loading, unloading, pause](loading.md).
- **You do not have to set anything.** BFuzed chooses a value for every setting, called **Auto**, and shows it. See [Settings](settings.md).
- **The Dashboard says what happens and why**: which model is loaded, for whom, how fast it is, how much VRAM it takes, and what comes next.
- **Studio stays in the tray** when you close its window. Right-click the icon to quit.

## The folder

```text
BFuzed
  BFuzed Studio.exe     only in the Studio edition
  bfuzed.exe            the program (Linux: bfuzed)
  Models                yours: the model files
  UserData              yours: settings, presets, statistics, logs
  Program               BFuzed itself, replaced by an update
```

Everything of yours is in `Models` and `UserData`. An update never touches these two. You can move the folder, even to another computer.
