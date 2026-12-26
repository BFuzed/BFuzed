# What leaves this computer

Which connections BFuzed makes, what it keeps on your disk, and what you can send us. In short: your prompts and replies stay here, and we get nothing unless you have chosen it or press **Send**.

## Connections

| What | To | When | Turn it off |
|---|---|---|---|
| Is there a new version? Are there new models? | GitHub | at the start and once a day | [Look for updates](settings.md#look-for-updates) |
| The new version | GitHub | when you press **Update** | |
| Model files | Hugging Face | when you press **Download** | |
| An image, video or document that a request names by its web address | the host in that address | when a program asks for it | send the file itself |
| A [report](#reports) | us, at `reports.bfuzed.com` | only if you have chosen it, or press **Send** | off by default: [Help improve BFuzed](settings.md#help-improve-bfuzed) |

Each of them sees your internet address, as with every page you open. BFuzed adds nothing about you or your computer to the first four. GitHub and Hugging Face count downloads, as they do for every file on their pages.

There is no account. BFuzed works without any connection: a model can be copied from another computer, and updates can be [installed from a file](updates.md#without-internet).

## Reports

If you want to, BFuzed tells us how it runs on your computer. This is off by default.

| Your choice | What goes | When |
|---|---|---|
| Off | nothing | never. **Send** beside an error sends that one error and nothing else |
| Errors only | the error, the hardware, the settings that are not Auto, and the last 200 lines of the [clean log](reports.md#the-clean-log) | when something fails, at most five times a day |
| Errors and performance | the same, and a summary of the day: loading times, speeds, numbers of tokens, memory, how requests ended, warnings and errors | once for each day on which a model worked; not while [Keep statistics](settings.md#keep-statistics) is off. For a GPU that is little known, now and then the clean log of a day |

**Never in it:** prompts and replies; the names of files, folders, programs and presets, of you and of your computer; addresses, networks and keys; the time of day.

**You can read it.** **Settings**, **About and updates**, **What is sent** shows the text as it would go now. What you see is what goes, letter for letter, and a copy of everything that was sent is in `UserData/reports`.

**Nobody can tell who sent it, not even us.** Each report carries a random number, not a name. It is drawn anew every month and is not worked out from anything on your computer. With it we count one computer once, and you can delete what you sent.

**Who gets it.** The BFuzed project. Reports are passed on to nobody. If figures are ever published, then only put together from many computers, never a single report. Questions about privacy or your reports: contact@bfuzed.com.

**Where it is kept.** The receiver at `reports.bfuzed.com` runs at Cloudflare; from there reports go to a store of ours at Google. Your internet address is not kept, nor your country. Cloudflare carries the connection: it sees the address, and counts for one minute how often it calls.

**How long.** Clean logs 60 days, everything else 12 months.

**Stop and delete.** Choose **Off**, and nothing is sent any more. **Delete what I sent** deletes your reports, and the random numbers they came under, here and at the receiver at once, and in the store as a rule within ten minutes. A copy that we have fetched to read goes the next time we fetch. BFuzed finds them by the numbers it has kept in `UserData`; once that folder is gone, nobody can tell which reports were yours, and they go when their time is over. What is deleted can lie in the bin and the backups of Google and Cloudflare for up to 30 days more.

What a report looks like, every line of it: [Help improve BFuzed](reports.md).

## What programs send

The program you connect is another matter: many of them make connections of their own, for their updates, statistics or accounts. BFuzed has no part in that.

## What is kept on your disk

All of it is in the folder `UserData`, and nowhere else.

| | Holds | How long | |
|---|---|---|---|
| Settings, presets | what you set up | until you change it | |
| Statistics | requests, tokens and speeds for each hour, model and client | until you delete them | never a prompt or a reply; [can be turned off](settings.md#keep-statistics) |
| Last requests | client, model, tokens, times and how each of the last 500 ended; the address of another device | until newer ones take their place; not kept while **Keep statistics** is off | never a prompt or a reply |
| Log | what the server did, with times and sizes | 30 days | never a prompt or a reply, keys are masked |
| Clean log | the same without anything of yours | as long as the log | written also while reports are off; then it stays here |
| Errors | what went wrong, with the last lines of the log | 90 days | the same as the log |
| Reports | a copy of what you have sent | until you delete it | |
| API key, admin token | in a file of their own | until you change them | on Linux only your user account can read it, on Windows whoever signs in at this computer; not in a backup unless you tick it |
| Restore points | settings, presets, API key and admin token as they were before an update, a restore or a reset | the newest five | read by the same people as the keys |
| Hardware, benchmark | the GPUs, RAM and disks that were found, and the last ten runs of each level | until newer ones take their place | belongs to this computer, so it is in no backup |
| **Prompt cache** | **your conversations, as tokens** | until they make room for newer ones | whoever can read these files can read your conversations |

The prompt cache makes the next message of a conversation begin at once. **Clear** on the Dashboard or in the settings deletes it. To keep conversations only in memory, set [Prompt cache on disk](settings.md#prompt-cache-on-disk) to 0.

BFuzed never stores a conversation anywhere else. The programs you connect may do so.
