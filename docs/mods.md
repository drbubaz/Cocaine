# Mods

> **Warning. Mods are native code with full access to your PC.** A mod runs inside the game
> process with your user account's rights: it can read, change and delete your files and use
> the network. Only install mods from sources you trust. Cocaine does not check, sandbox or
> sign mods, and it downloads nothing.

A mod is a `.dll` or `.asi` file in the `mods` folder beside `cocaine.exe`. Cocaine loads it
when the game starts. Changes made with any of the tools below apply at the next start.

## The mods folder

```
cocaine.exe
cocaine-mods.exe          the command line (optional)
mods\
  example.dll             enabled
  trainer.asi             enabled
  load-order.txt          optional
  all-off.txt             present only while all mods are off
  disabled\               switched off; never loaded
  removed\                taken out; delete these yourself
```

The engine also loads mods from the folder named by `LARP_MODS_DIR`, if set, before the
`mods` folder. When two folders hold a file with the same name, only the first is loaded.

Cocaine never writes into the game folder. If `cocaine.exe` sits inside the game folder (the
one with `game_scarlett_master.exe`, or a folder under it), the command line and the launcher
can list the mods but refuse to change them. Move `cocaine.exe` into a folder of its own.
The same refusal applies when `mods`, `mods\disabled` or `mods\removed` is a link or junction
that leads into the game folder, and Cocaine never writes a file through a link. These checks run
when a change starts; a link created while it runs is not seen. Mod file names that Windows
reserves for devices (`CON`, `NUL`, `COM1`, `LPT1` and so on) or that end in a dot or a space
are refused.

## Turning mods off

| How | What it does |
|---|---|
| Disable one mod | Moves it to `mods\disabled\`. Enabling moves it back. |
| `mods\all-off.txt` | While the file exists, no mod is loaded. `cocaine-mods off` / `on`, `mods-all-off.cmd` / `mods-all-on.cmd` and the launcher create and delete it. |
| `LARP_NO_MODS=1` | Environment variable: no mod is loaded. The tools cannot unset it for you. |

The off file is not called `DISABLED` because Windows ignores case, so that name would clash
with the `disabled\` folder. An `all-off.txt` in the `LARP_MODS_DIR` folder also turns every
mod off.

The built-in ultrawide fix (`LARP_ULTRAWIDE=1`) is part of the engine, not a mod file, so
neither switch affects it.

## Removing a mod

Removing moves the file to `mods\removed\`. Nothing is deleted: to get it back, move it into
`mods\` again. A second file of the same name is kept as `name (2).dll`. Replacing a mod with
`add --overwrite` puts the old copy there too.

## Load order

Without `load-order.txt`, mods load alphabetically by path. With it, the listed files load
first, in the listed order, and the rest follow alphabetically.

```
# One file name per line. The first loads first.
hooks.dll
overlay.asi
```

- Write the file name with its extension. Case does not matter.
- Blank lines and lines starting with `#` are ignored.
- A repeated name counts the first time only.
- A name with no matching file is ignored.
- A file whose name starts with `#`, or starts or ends with a space, cannot be listed.

Changing the order with a tool rewrites the file. Comment lines move to the top, and names of
mods that are not currently installed or enabled are kept.

One exception: in a folder that holds a plugin host (`vicehook.dll`), the `.asi` files are
handled after the other mods, whatever the order says. If the host loads, they are left to it.

## Command line

```
cocaine-mods [--dir <mods folder>] <command>

  list                       show every mod, its state and its load position
  enable <name>              move a mod back from mods\disabled
  disable <name>             move a mod to mods\disabled
  add <file> [--overwrite]   copy a .dll or .asi into the mods folder
  remove <name>              move a mod to mods\removed
  order <name> <position>    set the load position (1 = first)
  off                        turn all mods off
  on                         turn mods back on
```

`<name>` is the file name with its extension, such as `example.dll`. Without `--dir`, the
folder is `mods` beside `cocaine-mods.exe`. `LARP_MODS_DIR` is not read; pass it to `--dir`
if you want to manage that folder. The exit code is 0 on success, 1 on a file error and 2 on
a wrong command line.

`add` refuses other file types, and refuses to replace an installed mod without
`--overwrite`. An added mod is enabled.

To build it:

```
cargo build --release -p larp-modman
```

The program is `target\release\cocaine-mods.exe`.

## Double-click scripts

In `scripts\mods\`. Copy them beside `cocaine.exe`.

| Script | Does | Needs `cocaine-mods.exe` beside it |
|---|---|---|
| `mods-list.cmd` | Lists the mods | yes |
| `mods-open-folder.cmd` | Opens the `mods` folder, creating it first | no |
| `mods-all-off.cmd` | Turns all mods off | yes |
| `mods-all-on.cmd` | Turns mods back on | yes |

## Launcher

The **Mods** tab lists the mods beside the configured `cocaine.exe`, with a switch for each,
**Add mod…**, **Remove**, buttons to load a mod earlier or later, **Open folder**,
**Refresh** and a switch for all mods. It shows a notice when `LARP_NO_MODS=1` is set, which
the game would inherit from the launcher, and is read only when `cocaine.exe` is inside the
game folder. It does not manage the `LARP_MODS_DIR` folder.

## Log lines

The engine prints these at startup. `<name>` is the file name without its extension.

```
Mod <name> loaded (<path>).
Mod <name> did not load (Windows error <code>: <meaning>): running without it.
Mod <name>: left to <host file>, which loads the .asi files beside it.
Mod <name>: skipped (disabled).
mods: off (<path to all-off.txt> exists)
mods: <N> loaded, <M> failed, <K> disabled
```

With `LARP_NO_MODS=1` it writes `mods: off (LARP_NO_MODS=1)` to the log only, not to the
console. With no `mods` folder, or an empty one, it prints nothing.

| Error code | Meaning |
|---|---|
| 126 | a DLL it depends on was not found |
| 127 | a function it needs is missing from a DLL it depends on |
| 193 | not a valid 64-bit Windows DLL |

Other codes are printed without a meaning. Mods left to a plugin host are not counted in the
summary line.

## If the game crashes or will not start

Run `mods-all-off.cmd` (or `cocaine-mods off`) and start again. If that fixes it, turn mods
back on and disable them one at a time to find the one responsible.
