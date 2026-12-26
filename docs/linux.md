# Linux and servers

Install BFuzed on Linux, use it from another computer, and run it as a service.

## Install

The package runs on x86-64 with glibc 2.38 or newer and libstdc++ of GCC 13 or newer: Ubuntu 24.04, Debian 13, Fedora 39 and newer ones. You need the NVIDIA driver, version 580 or newer; the CUDA toolkit is not needed.

```sh
sudo apt install libcurl4
tar xzf BFuzed-*-linux-x64.tar.gz
cd BFuzed
./bfuzed serve
```

On Fedora libcurl is there already. `nvidia-smi` shows the driver version in its first line.

The first load after installing takes about ten seconds longer, because the driver prepares its code for your GPU and keeps it in `~/.nv/ComputeCache`.

## Use it from your own computer

BFuzed answers only the computer it runs on. The easiest and safest way in is ssh. On your own computer:

```sh
ssh -L 8816:localhost:8816 user@server
```

As long as this connection is open, `http://localhost:8816` in your browser is the interface of the server, and `http://localhost:8816/v1` the base URL for your programs. Whoever comes this way has signed in to the server, so everything works as if you sat in front of it: no key, no token.

To open the server to your whole network instead: [Let other devices in](network.md#let-other-devices-in). In the terminal:

```sh
./bfuzed serve --host 0.0.0.0 --api-key-file key.txt --admin-token-file token.txt
sudo ufw allow 8816/tcp
```

Each file holds one line that you make up. Programs use the model with the key. With the token the interface at `http://<server>:8816` manages the server, too; without `--admin-token-file` it only shows it.

## Get a model without a browser

While the server runs, in a second terminal:

```sh
./bfuzed download muse1.5-30b:4.46
```

The first request loads it, or `./bfuzed load`. What else the terminal can do: [Terminal](terminal.md).

Or copy the files into `Models`, from another computer or with the command of Hugging Face: [Download by hand](models.md#download-by-hand).

## Reports without a screen

BFuzed sends nothing on its own. If you want to [help improve it](reports.md), choose it once: `./bfuzed --reports faults` sends errors, `./bfuzed --reports all` a summary of each day as well. `./bfuzed --reports off` says no for good; until then one line in the terminal reminds you, again after 7 days and then every 30 days. A service never asks. Behind an error of BFuzed itself stands the call that shows the report and sends it when you say yes: `./bfuzed report 12`.

## Run it as a service

With systemd, BFuzed starts with the computer and comes back after an error. Give it its own user and folder:

```sh
sudo useradd --system --create-home --home-dir /srv/bfuzed bfuzed
sudo tar xzf BFuzed-*-linux-x64.tar.gz -C /srv/bfuzed
sudo chown -R bfuzed: /srv/bfuzed
```

`/etc/systemd/system/bfuzed.service`:

```ini
[Unit]
Description=BFuzed
After=network-online.target
Wants=network-online.target

[Service]
User=bfuzed
ExecStart=/srv/bfuzed/BFuzed/bfuzed serve
Restart=on-failure
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
```

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now bfuzed
systemctl status bfuzed
journalctl -u bfuzed -f
```

- `TimeoutStopSec=60` gives it time to keep the conversations when it stops.
- Updates from the interface work in a service, too, because the folder belongs to its user.
- Another port: choose it in the interface, and it is kept. A `--port 8820` in `ExecStart` works as well, but it sets 8820 again at every start of the service, whatever was chosen in between.
- Another place for models: `--models-dir /data/models`, readable for this user.
- `journalctl` shows [what the server says](terminal.md#what-it-says): one line for each request.

For a service of your own user, without administrator rights: put the file into `~/.config/systemd/user/`, leave out `User=`, write `WantedBy=default.target`, and use `systemctl --user`. `loginctl enable-linger` keeps it running when you are not logged in.

## Good to know

- **Images and videos by web address** are not fetched on Linux. Clients send the file itself, or name a file in [an allowed folder](settings.md#images-from-folders).
- **In a container.** There is no ready image. In one of your own give BFuzed the GPU (`--gpus all`), a volume for `Models` and `UserData` with `--home` pointing to it, and start it with `--host 0.0.0.0` and an API key.
- **Stop** it with `Ctrl C`, `kill <pid>` or `./bfuzed stop`. All three keep the conversations.
