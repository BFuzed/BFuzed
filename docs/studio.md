# BFuzed Studio

What the Windows app adds: its own window, a tray icon, a mini window, a global shortcut and a pause for games. Its settings are under **Settings**, **BFuzed Studio**.

## The window

It shows the same interface as the browser. Files and folders can be dropped on it. `Ctrl +`, `Ctrl -` and `Ctrl 0` change the text size.

Closing the window does not end BFuzed: it keeps running in the tray, and so does the model. **When the window is closed** in the settings changes that. The window itself takes no VRAM.

## The tray icon

It shows what the engine does. Windows may hide it behind the small arrow; drag it out to keep it in sight.

- **Left click** opens the window, or the mini window if you prefer that: **Settings**, **Start and tray**.
- **Right click** opens the menu: load, unload, change the model, choose a preset, pause; downloads; open in the browser; copy the base URL; the mini window; quit.
- **Pointer on it**: model, state, speed, VRAM, and what comes next.

**Quit BFuzed** ends the server and frees everything. When requests run it asks first; a download goes on at the next start.

## Mini window

A small instrument that stays above your other windows: is it working, how fast, how much VRAM and RAM it takes, what waits. Open it from the menu of the icon, or with the button in the title bar. It takes the place of the main window; **Both** in the settings shows the two side by side.

| Size | Shows |
|---|---|
| Small | the speed, VRAM and RAM as small rings, the temperature when there is room |
| Medium | the speed as the one large figure, the requests as lamps, VRAM and RAM as bars, utilization, temperature and power as rings |
| Large | also the parts of VRAM and RAM, clock, CPU, PCIe, prompt cache, the requests one by one, downloads, today |

- Drag it anywhere; it snaps to the edges of the screen. Pull its upper or lower edge to change the size.
- Double click opens BFuzed where the thing under the pointer stands: the requests, the downloads, the dashboard.
- Sun or moon: light or dark, here and in BFuzed. With the pointer on it, three more buttons appear: always on top, open BFuzed, close.
- The ring of the temperature is yellow from 85 degrees, and red while the GPU slows down. RAM is yellow with less than 4 GB free, and red with less than 1.5 GB.
- Right click: size, opacity, hide over full-screen apps, click-through. Click-through is turned off again in the menu of the icon.

It draws only when something changes, and nothing at rest.

## Games

When a game starts, BFuzed pauses: running replies finish, then your VRAM is free. Thirty seconds after the game has ended the model comes back, if one was loaded before.

- **What counts as a game**: whatever Steam, Epic, GOG, EA, Ubisoft, Battle.net or Xbox have installed as one, and every program on your own list. A film or a presentation that fills the screen is not a game.
- **When a game starts** can also be **Ask me** or **Do nothing**, and each game can have its own choice.
- Other programs that take much VRAM are asked about once: `DaVinci Resolve uses 9.2 GB of VRAM. Pause BFuzed when it runs?`
- **Resume** during a game is allowed and holds until this game ends.
- Downloads pause with the game, unless you turn that off.

While BFuzed is paused, programs get a clear answer at once: [What programs get](loading.md#what-programs-get).

## The shortcut

One key for "I need the GPU now", from every program and also in a game. It is off until you turn it on, because a key that works everywhere is taken away from all other programs. BFuzed suggests `Ctrl Alt F12`; press another one if you like.

It pauses at once: running requests are cancelled. The same key resumes. A short sound says that it has worked.

## Start with Windows

Off until you turn it on. Then you choose what shows up (only the icon, the window, the mini window) and whether a model is loaded. Nothing is usually best: the first request loads it.

If Windows says that it is turned off, somebody has switched it off in the Task Manager under Startup apps. Turn it on there.

## Notifications

For what you would want to know while you look elsewhere: a download has finished or needs you, a model did not load, the engine stopped, BFuzed paused for a game. Never for ordinary things, and never while BFuzed is in front. Each has a switch under **Appearance and notifications**.

## From a script

```bat
"BFuzed Studio.exe" --tray
"BFuzed Studio.exe" --mini
"BFuzed Studio.exe" --home D:\BFuzedData
```

`--tray` starts with the icon alone, `--mini` with the mini window. `--home` names another folder for `Models` and `UserData`. The [commands of the terminal](terminal.md#commands-for-a-server-that-runs), such as `bfuzed status` and `bfuzed pause 1h`, work with the server of Studio, too.

## When the server does not run

Studio starts the server by itself, and again when it ends without being asked. After three times in a row the window says why, with **Start again**, **Open the logs** and **Open the folder**.

The window needs the WebView2 Runtime of Microsoft. Windows 11 has it, some versions of Windows 10 do not. The window then says so, with **Install it** and **Open in browser**; the icon and the mini window work without it.
