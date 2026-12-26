# The interface of BFuzed

`bfuzed` shows this folder at its address (`http://127.0.0.1:8816` unless another port is set). The files are read at every visit: change one, reload the page, see it. There is nothing to build and nothing to install.

If it does not run any more after a change: `http://127.0.0.1:8816/original` names the files that are not as they came with the program and puts the original ones back. Yours are kept in `UserData/edited`.

| To change | Look into |
|---|---|
| Colours, sizes, distances, type, speed of movements | `look/tokens.css`: each of them has a name there and stands there only once, for both themes side by side: `light-dark(for the light one, for the dark one)` |
| How a part looks (keys, fields, menus, sheets, rows, bars) | `look/parts.css`; header and phone bar: `look/base.css`; the large engine: `look/engine.css` and `look/engine.js`; the symbol and the levels: `look/symbol.js`; the small signs: `look/signs.js` |
| The words of a place | `places/<place>/words.js`; words that stand in several places: `base/words.js` |
| A place | `places/<place>/index.js` and `<place>.css`: `dashboard`, `models`, `api`, `activity`, `settings`, `docs` |
| Parts that are used in several places | `parts/`: `key.js`, `field.js`, `overlay.js` (menus, sheets, notices, tips), `bar.js`, `text.js`, `remote.js` (what can be done with the engine), `chooser.js` (changing the model), `find.js` (Ctrl K) |
| How figures, sizes and times are written | `base/format.js` |
| What everything stands on | `base/`: `html.js` templates, `store.js` what is known, `stream.js` the connection to the server, `api.js` calls, `shell.js` the frame, `address.js` the part of the address behind `#`, `studio.js` the window of BFuzed Studio |

Four rules keep it in one piece:

- **The server tells, the page draws.** The server sends a topic when it has changed (`GET /v1/events`), the page keeps the newest picture of each in `store`, and a place is one function from there to what is seen. Nothing asks again and again; while nothing happens, nothing runs.
- **Light is what runs.** Amber stands for tokens, for the weights of the model, for downloads, and for the one next step of a place. Steel is what you press, glass is what you look into.
- **What comes from outside is text.** Names of programs, files and errors go through a hole of a template and can never become markup.
- **Nothing comes from another address.** The server allows no script inside `index.html` and no `onclick="..."` in it; scripts are files of this folder.

What the server remembers for the page (theme, folded parts) is kept by the server and not by the browser, so it is the same in every browser and after a change of the port.
