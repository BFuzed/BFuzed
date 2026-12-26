# Updates, moving, removing

How to update, go back to the version before, move the folder, or remove BFuzed. Everything of yours is in `Models` and `UserData`, and an update never touches these two.

## Update

BFuzed looks for a new version when it starts and once a day. When there is one, a quiet note on the Dashboard says so. Nothing is fetched before you say yes.

**Update** gets only the parts that differ, checks their signature, waits until no request runs, and starts the new version. It takes about 20 seconds, and the model is loaded again. **Later** hides the note for a week, **Skip this version** until there is a newer one.

If the new version does not start, the old one runs again automatically, with everything as it was.

### Go back

The version before is always kept. **Settings**, **About and updates**, **Go back** starts it again, also when the new one runs. The settings are those from before the update.

### By hand

1. Download the package of the new version.
2. Close BFuzed.
3. Unpack it over the folder, so that `Models` and `UserData` stay where they are.

This is also the way when BFuzed cannot write into its own folder, for example in `C:\Program Files`.

### Without internet

**Settings**, **About and updates**, **Install from a file** takes a package that you brought along. It is checked in the same way.

### From one edition to the other

Unpack the package of the other Windows edition over the folder, while BFuzed is closed. Settings and models stay.

## Check a download

The release page also has `SHA256SUMS.txt` with the checksums of the packages, and `SHA256SUMS.txt.minisig` with its signature.

PowerShell:

```powershell
Get-FileHash BFuzed-Studio-*-windows-x64.zip
```

Linux:

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
```

The number has to match the one in the list. [minisign](https://jedisct1.github.io/minisign/) checks the signature of the list:

```sh
minisign -Vm SHA256SUMS.txt -P RWRGaSC+zWg2FEZpIL7NaDYUoPrjNpzx7EUpUd1KqfP1aThagScpIcmC
```

Updates from the interface do all this automatically.

## Move it

Close BFuzed and move the folder, to another drive or another computer. Everything inside goes with it. On another computer BFuzed looks at the hardware anew; a setting that does not fit there is put to Auto, and a note says so.

Model files outside of the folder stay where they are. If their place has changed, the interface shows which ones it cannot find: **Choose file**.

## Two copies on one computer

Each folder is a BFuzed of its own, with its own settings. They share only the GPU and the port: the second one is offered another port when it starts. Both can use the same models: add the `Models` folder of the first one under **Models**, **Folders**.

## Remove it

**Settings**, **About and updates**, **Remove BFuzed** turns off the start with Windows, takes back the rule in the Windows firewall and what Windows has noted for the icon and the notifications of Studio, and quits. If you have sent [reports](reports.md) and want them gone, press **Delete what I sent** first: the numbers that find them lie in this folder. Then delete the folder. Your models are deleted with it, if they lie in it.

On Linux stop BFuzed and delete the folder; if you made a service, remove that, too.

Nothing else of BFuzed is on your computer then. If it was not allowed to write into its own folder, also delete `%LOCALAPPDATA%\BFuzed` or `~/.local/share/bfuzed`.
