# Presets and backup

A preset keeps a set of settings under a name. A backup keeps everything you have set up in one file.

## Presets

A preset is a named list of what differs from Auto. The field **Preset** on the Dashboard shows the one in use: `Auto`, `Coding`, or `Coding, modified` when you have changed something since.

Three are there to begin with. You can change and delete them:

| Preset | Sets |
|---|---|
| Quick answers | Reasoning effort Low |
| Long documents | Context length 256K, KV cache type BFuzed16/8 |
| Repeatable | Temperature 0 |

- **Save as new** asks for a name and what goes in: generation; context, speed and vision; GPU and memory. Keys, network, folders and the rules for loading are never in a preset.
- **Apply** takes over at once what applies at once. The rest waits in the bar **Reload**.
- What a model does not know is left out, and said.
- Each model remembers the preset it was used with last.
- **Export** writes a preset into a file, **Import** shows what is in it before it takes it.

### Two programs, two presets

A client can ask for a preset behind the name of the model: `qwen4-35b:Coding`, or with one certain level `qwen4-35b:6.59:Coding`. It gets the settings of that preset as far as they apply without a reload (temperature, reasoning effort, limits), only for its own requests. So a coding agent and a chat can use the same loaded model in different ways.

## Backup

**Settings**, **Backup**, **Save a backup** writes one file, such as `BFuzed-backup-2026-12-25.json`. It holds your settings, presets, folders and rules. Statistics, the API key and the admin token go in only if you tick them. Models are not in it.

Whoever has a backup with the keys in it can use and manage your server.

## Restore

Choose the file. Before anything changes, a sheet shows where it comes from, what would change, and what does not fit this computer: a second GPU that is not here, a folder that does not exist. You choose which parts to take. **Undo** in the notice takes it all back.

A backup of a newer BFuzed works as well: what this version does not know is left out, and said.

### Restore points

BFuzed makes one by itself before an update, before a restore and before **Reset everything**. The newest five stay. **Go back** at one of them works like Restore.

## A new computer

You need no backup for it: close BFuzed and copy the whole folder. Models, settings, presets and statistics are in it. Models in other places have to be copied, too; their folders are shown under **Models**, **Folders**.

What belongs to the old computer is corrected automatically: a GPU that is not there any more is set to Auto, and a note says so.

## Reset everything

Sets all settings back to Auto. Models, presets and statistics stay, and a restore point is made first. A single setting goes back with the word **Auto** beside it, a whole subject with the button at its end.
