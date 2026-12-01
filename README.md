# Setting up and starting Vexport, step by step

This guide takes you from nothing installed to playing, one step at a time. Read it top to bottom the first time;
after that you only need [step 6](#6-start-the-game).

> [!IMPORTANT]
> **The game is not included, and this guide does not say how to get it.** You need your **own** copy of the Xbox
> Series package, version 1.0.2.1, with its files already readable on your PC. Nothing here decrypts anything,
> works around any protection or goes online. Everything Vexport makes from your copy (translated shaders, caches,
> your saves, logs) stays on your PC: **never share those files**.

## Contents

1. [Check your PC](#1-check-your-pc)
2. [Install the tools](#2-install-the-tools)
3. [Get Vexport](#3-get-vexport)
4. [Put your game files in place](#4-put-your-game-files-in-place)
5. [Extras for NVIDIA cards and for Windows 10](#5-extras-for-nvidia-cards-and-for-windows-10)
6. [Start the game](#6-start-the-game)
7. [What happens on the first start](#7-what-happens-on-the-first-start)
8. [Controls](#8-controls)
9. [Options when starting](#9-options-when-starting)
10. [Settings you can change without rebuilding](#10-settings-you-can-change-without-rebuilding)
11. [Where Vexport keeps its files](#11-where-vexport-keeps-its-files)
12. [Updating Vexport](#12-updating-vexport)
13. [When something goes wrong](#13-when-something-goes-wrong)

---

## 1. Check your PC

| | Needed | Better |
|---|---|---|
| Windows | Windows 10 or 11, 64-bit | Windows 11 |
| Processor | 64-bit with AVX2 (nearly every processor since 2015) | 6 cores or more |
| Graphics card | Direct3D 12 with shader model 6.6 and mesh shaders, NVIDIA or AMD | NVIDIA RTX 40 or 50 (DLSS and frame generation) |
| Memory (RAM) | 32 GB | 32 GB **with other programs closed** (see [RAM](#the-game-stutters-or-freezes-for-a-moment-while-driving)) |
| Disk | room for your game copy plus a few GB of caches | an SSD |

How to check:

- **Windows version:** press `Win + R`, type `winver`, press Enter.
- **Graphics card:** press `Ctrl + Shift + Esc` to open Task Manager → *Performance* → *GPU*. Its name is at the
  top right.
- **RAM:** Task Manager → *Performance* → *Memory*.

Update your graphics driver before you start (NVIDIA App / GeForce Experience, or AMD Software).

## 2. Install the tools

Vexport is **built on your own PC** the first time you start it, so two free tools are needed. You only install
them once.

### 2a. Visual Studio 2022 Build Tools

1. Go to <https://visualstudio.microsoft.com/downloads/>, scroll to *Tools for Visual Studio*, and download
   **Build Tools for Visual Studio 2022**.
2. Run it. When it asks what to install, tick **Desktop development with C++**. Leave the parts it ticks by itself
   as they are.
3. Click *Install* and wait (it is a few GB). Restart the PC if it asks.

### 2b. Rust

1. Go to <https://rustup.rs/> and download `rustup-init.exe`.
2. Run it. In the black window, press `1` and then Enter for the default install.
3. Close that window when it says Rust is installed.

You do not have to pick a Rust version: Vexport names the one it needs (1.98.1, in
`d3d12\rust-toolchain.toml`) and rustup fetches it by itself on the first build.

### 2c. Check that both work

Open **PowerShell** (press `Win`, type `PowerShell`, press Enter) and run:

```powershell
cargo --version
```

It should print a version number. If it says *not recognized*, close PowerShell, open it again, and try once more:
a PowerShell window that was open during the install does not see Rust yet.

## 3. Get Vexport

Either:

- **With Git:** `git clone` this repository into a folder of your choice, or
- **As a ZIP:** download the repository as a ZIP and extract it.

Put it somewhere with a short path and no special characters, for example `C:\Games\vexport`. The rest of this
guide calls that folder **the Vexport folder**. It holds `README.md`, `scripts\`, `d3d12\` and so on.

> [!TIP]
> Avoid putting it inside OneDrive, Dropbox or another syncing folder: those can lock or change files while the
> runtime is being built.

## 4. Put your game files in place

Vexport needs the folder of **your own copy** that holds **`game_scarlett_master.exe`**. It does not copy the game
or change it: it reads it from where it is.

1. Find that folder on your PC. It is the one with `game_scarlett_master.exe` directly inside it, not a folder
   above it.
2. Copy its full path. In File Explorer, click the address bar of that folder and press `Ctrl + C`. It looks like
   `D:\Games\GTA6`.

The version must be **1.0.2.1**. `game\xbox-1.0.2.1.json` in the Vexport folder lists the size and checksum of
every file of that version (no game content, checksums only) if you want to compare.

## 5. Extras for NVIDIA cards and for Windows 10

These are one-time downloads, straight from NVIDIA and Microsoft. Double-click them in File Explorer.

| Who | Double-click | What it does |
|---|---|---|
| **NVIDIA RTX cards** | `d3d12\Get-NVIDIA-DLSS.cmd` | Fetches the few NVIDIA files DLSS and frame generation need (about 70 MB, from NVIDIA's own GitHub) into `d3d12\nvidia-sdk\`. Without them the game still runs, without DLSS or frame generation. |
| **Windows 10 only** | `d3d12\Get-D3D12.cmd` | Windows 10's own Direct3D 12 stops at shader model 6.5. This fetches Microsoft's newer runtime (the D3D12 Agility SDK) for the game to use. Windows 11 does not need it. |

If you install the NVIDIA files **after** the first start, add `-Rebuild` to the next start (see
[step 9](#9-options-when-starting)) so DLSS gets built in.

## 6. Start the game

1. Open **PowerShell**.
2. Run this, with **your** two paths in it:

   ```powershell
   powershell -ExecutionPolicy Bypass -File "C:\Games\vexport\scripts\play-d3d12.ps1" -Game "D:\Games\GTA6" -Log
   ```

   - The first path is `scripts\play-d3d12.ps1` inside **your Vexport folder**.
   - The path after `-Game` is **your game folder** from [step 4](#4-put-your-game-files-in-place), the one with
     `game_scarlett_master.exe` in it.
   - Keep the quotation marks, especially if a path has spaces.
   - `-Log` writes a log file. Leave it on: when something goes wrong, the log is what tells why.
   - `-ExecutionPolicy Bypass` lets this one script run without changing Windows' script settings for anything else.

3. Leave the PowerShell window open while you play: the game runs from it, and it shows progress before the game
   window opens.

From then on, starting the game is just running that same line again. You can save it in a text file, or make a
shortcut whose target is that line.

## 7. What happens on the first start

The first start takes a while. That is normal. In order:

1. **The runtime is built** from source (`d3d12\target\diag\vexport.exe`): a few minutes. Only the first time, and
   again after an update or with `-Rebuild`.
2. **The game's shaders are translated** for your graphics card and saved to a cache. Longer the first time;
   seconds on later starts.
3. **The pipelines are prepared** before the game starts. The more you have played, the more of them there are to
   prepare, and the fewer have to be made while you play.
4. **The game window opens.** Its title bar shows the frame rate.

While the game is running you may briefly see **`SHADERS COMPILING: N LEFT`** in the corner, for example when the
world loads for the first time or when you reach a place you have not been before. Those are graphics programs the
game has not used in an earlier run. They are made in the background and remembered, so the next start prepares
them before the game opens. Things drawn with them can be missing for a moment until they are done.

## 8. Controls

### Keyboard and mouse

**Click in the game window** to give it the mouse. **Esc** pauses and frees the mouse again.

| Key | On foot | In a vehicle |
|---|---|---|
| W / S | walk forward / back | accelerate / brake and reverse |
| A / D | walk left / right | steer left / right |
| Mouse | look around | look around |
| Left mouse button | shoot | shoot from the vehicle |
| Right mouse button | aim | – |
| Space | jump, climb | handbrake |
| Left Shift | sprint | lean forward (bikes), nose down (aircraft) |
| Left Ctrl | crouch | lean back, nose up |
| F | get in a vehicle | get out |
| E | interact | horn |
| R | reload | – |
| Q | take cover | radio menu |
| Tab | weapon wheel (hold), holster (tap) | weapon wheel |
| C | look behind | look behind |
| M | map | map |
| Esc or P | pause | pause |
| Arrow keys | phone (up) and its menus | the same |
| Enter / Backspace | accept / back in the phone and menus | the same |
| X or H | – | duck, headlights |

The keys switch between the on-foot and the driving set **by themselves** when you get in or out of a vehicle.
Crouch (Ctrl) and reload (R) have not been tried in the game yet. The full table, with what each key presses on the
console's controller, is in [docs/gameinput.md](docs/gameinput.md).

### A controller

An Xbox or PlayStation controller works as it would on the console. The game sees the keyboard and the controller
as one pad, so you can switch between them at any time.

### Vexport's own keys

| Key | Opens |
|---|---|
| **F1** | Settings: frame generation, frame-rate cap, DLSS and more. Arrow keys pick and change, Enter applies. Lines marked LIVE change at once; the others on the next start. |
| **F3** | The numbers panel: frame rate, memory and more |
| **F4** | The trainer menu |
| **F9** | Saves that frame as pictures (only when started with `-Capture`) |

## 9. Options when starting

Add these after `-Log` on the start line, for example:

```powershell
powershell -ExecutionPolicy Bypass -File "C:\Games\vexport\scripts\play-d3d12.ps1" -Game "D:\Games\GTA6" -Log -NoFrameGen
```

| Option | Does |
|---|---|
| `-NoFrameGen` | No frame generation: only the frames the game renders. Try this if the mouse feels slow to respond. |
| `-Output 1080` | Make a 1920x1080 picture instead of 2560x1440. **Use this on a 1080p screen**: otherwise the game makes a 1440p picture and then shrinks it to fit. Also `1440` (the default) and `2160`. New, and not yet tried in the game: if the picture or menus look wrong, leave it out. |
| `-Resolution 1440` | Always render at 1440 lines (or `1080`) instead of letting the game pick between 1080 and 1440: sharper, slower. |
| `-Lowest 720` | The lowest height the game may drop to (1080 by default): smoother on slower cards, blurrier. |
| `-SeriesS` | The lighter Series S profile: 720p rendered, DLSS takes it to 1080p. For slower PCs. |
| `-Dlss quality` | DLSS makes the picture (`quality`, `balanced`, `performance` or `ultra`). |
| `-FrameGen 2` | DLSS frame generation showing 2 to 6 times the frames rendered (RTX 40 and 50), with `-Dlss`. |
| `-FsrFrameGen` | AMD's FSR 3 frame generation instead, for cards without DLSS frame generation (needs AMD's two DLLs in `d3d12\amd-sdk\FidelityFX\bin`). |
| `-MotionBlur` | The game's own motion blur (off by default: at this frame rate it smears). |
| `-RayTracing` | The game's real ray tracing. Much slower, and the shaders take minutes to build the first time. |
| `-Aspect 21:9` | A window of another shape (`21:9`, `32:9`, `16:9` or `auto`). The game still draws 16:9, with black bars. |
| `-NoPrecompile` | Start at once without preparing shaders first. Expect stutter while they are made in the game. |
| `-Rebuild` | Build the runtime again (after an update, or after adding the NVIDIA files). |
| `-Data "E:\VexportData"` | Keep caches and saves in another folder (see [step 11](#11-where-vexport-keeps-its-files)). |
| `-SkipFileCheck` | Start without first checking the game folder against the package's file list. |
| `-DryRun` | Print the settings this start would use, and stop. Nothing is built or started. |

## 10. Settings you can change without rebuilding

`d3d12\vexport-settings.txt` holds settings that are applied on every start, after the start script's own. The F1
menu saves its choices there too. One setting per line, `NAME=value`; lines that start with `#` are notes.

Examples:

```
# Mouse look speed (1 is the default, up to 10)
VEXPORT_MOUSE_SENSITIVITY=1.5
# Invert the mouse's up and down
VEXPORT_MOUSE_INVERT_Y=1
# The game's own graphics settings: 'performance' (the default: shorter level-of-detail and grass distances,
# no ray-traced dynamic shadows, no motion blur; less of the world streams in when driving fast), or 'full'
VEXPORT_TITLE_GRAPHICS=full
# Make the game's interface (HUD, minimap, menus) smaller: 0.5 to 1 of its size (new, not yet measured)
VEXPORT_UI_SCALE=0.75
# Choose which controller button Shift, Space, Ctrl and R press on foot
# (buttons: A B X Y LB RB LS RS; LS is a click of the left stick)
VEXPORT_KBM_FOOT=Shift=LS,Space=A,Ctrl=B,R=X
```

Delete a line to go back to the default. The change counts from the next start.

## 11. Where Vexport keeps its files

| What | Where |
|---|---|
| The built runtime | `d3d12\target\diag\vexport.exe` in the Vexport folder |
| Caches (translated shaders, pipelines) and **your saves** | `%LOCALAPPDATA%\Vexport\d3d12` (or the `-Data` folder) |
| Logs (with `-Log`) | `%LOCALAPPDATA%\Vexport\logs\play-<date>-<time>.log` |

To open one, press `Win + R`, paste the path (for example `%LOCALAPPDATA%\Vexport`), and press Enter.

- **Back up your saves** by copying `%LOCALAPPDATA%\Vexport\d3d12` while the game is closed.
- **Deleting the caches** is safe (keep your saves): they are made again on the next start, which then takes as long
  as the first one did.
- These files come from your game copy. **Do not upload or share them**, and do not attach them to bug reports.

## 12. Updating Vexport

1. Close the game.
2. Get the new version (`git pull` in the Vexport folder, or download and extract the new ZIP over the old folder).
   Keep your `d3d12\vexport-settings.txt` and `d3d12\nvidia-sdk\` if you extracted a ZIP into a new folder.
3. Start as usual with `-Rebuild` added once.

Your caches and saves in `%LOCALAPPDATA%\Vexport` stay where they are.

## 13. When something goes wrong

Start with `-Log` and look at the newest file in `%LOCALAPPDATA%\Vexport\logs`. When you ask for help, describe
what you saw and when, and say which graphics card and driver you have. Do not post the log itself publicly: it can
quote the game.

### `cargo` is not recognized / the build fails at once

Rust or the C++ build tools are missing, or PowerShell was opened before they were installed. Redo
[step 2](#2-install-the-tools), then open a **new** PowerShell window.

### "Your game folder does not match the 1.0.2.1 package"

Before starting, the start script compares your game folder with the package's file list
(`game\xbox-1.0.2.1.json`: names and sizes). It lists every file that is missing or has the wrong size. If a
**DLL** is among them, it stops: the game would crash later without it. For example, without
`amd_fidelityfx_upscaler_xbox.dll` it crashes about a minute in, when it loads that DLL. Copy the **whole** game
folder again from your own copy, then start again. `-SkipFileCheck` starts without the check.

### A warning about RAM at the start

The script warns when the PC has less than 24 GB of RAM. The game itself uses 12 GB and more, and with 16 GB Windows
runs out while the world loads, which can crash it. Close every other program before playing.

### "missing: …\game_scarlett_master.exe"

The path after `-Game` is not the right folder. It has to be the folder that has `game_scarlett_master.exe`
**directly** inside it. Check the quotation marks too.

### "running scripts is disabled on this system"

You left out `-ExecutionPolicy Bypass`. Copy the whole start line from [step 6](#6-start-the-game).

### The first start takes very long

That is the build and the shader translation of [step 7](#7-what-happens-on-the-first-start). Let it finish; the
next start is much faster. If it stops with an error, the log says where.

### "Not Responding" in the title bar, or a long freeze when the world loads

The game is loading the world and preparing what it needs. It usually catches up after a few seconds. Do not click
the window repeatedly in the meantime. It gets shorter on later starts, since what was made is remembered.

### The game stutters or freezes for a moment while driving

Most often **the PC is out of RAM**. The game itself uses around 20 GB, and when RAM runs out Windows pushes memory
to the disk, which costs a freeze of a fraction of a second each time.

- Close Chrome, Discord and other large programs before you play (Task Manager → *Processes*, sort by *Memory*).
- With 16 GB of RAM it will stutter a lot; 32 GB is the real minimum.

### Very low frame rate

- Try `-SeriesS` or `-Lowest 720`.
- On NVIDIA RTX cards, check that you ran `d3d12\Get-NVIDIA-DLSS.cmd` (and started once with `-Rebuild` after it).
- Do not use `-RayTracing` unless your card is fast.

### The mouse feels slow to respond

The frame rate is the biggest part of it: the lower it is, the later each mouse movement shows. Try `-NoFrameGen`,
and raise `VEXPORT_MOUSE_SENSITIVITY` in `d3d12\vexport-settings.txt` (see [step 10](#10-settings-you-can-change-without-rebuilding)).

### Keys do the wrong thing on foot or in a vehicle

The keys switch by themselves when you get in or out of a vehicle. If a key does something other than the table in
[step 8](#8-controls), note which key, what it did, and whether you were on foot or in a vehicle. The log records
each switch. For Shift, Space, Ctrl and R on foot you can choose the button yourself with `VEXPORT_KBM_FOOT`
([step 10](#10-settings-you-can-change-without-rebuilding)).

### Antivirus blocks or deletes `vexport.exe`

The runtime is built on your PC and loads the game's executable itself, which some antivirus programs dislike.
Allow the Vexport folder in your antivirus, then start again with `-Rebuild`.

### No DLSS or frame generation in the F1 menu

You need an NVIDIA RTX card (frame generation: RTX 40 or 50), the files from `d3d12\Get-NVIDIA-DLSS.cmd`, and one
start with `-Rebuild` after fetching them.

---

More detail: [README.md](README.md) (status and known problems), [d3d12/README.md](d3d12/README.md) (the runtime),
[docs/gameinput.md](docs/gameinput.md) (controls), [docs/linux.md](docs/linux.md) (Linux, untested by the maintainer).

## Credits

Vexport continues [NotRexed's Leonida project](https://github.com/ProjectLeonida/Leonida); credit for the work up to
that point belongs to NotRexed and its contributors. The Direct3D 12 runtime in `d3d12/` grew from
[VIctory](https://github.com/Marvisak/VIctory) and its forks: their authors and the projects it is built from are
listed under *Credits* in [d3d12/README.md](d3d12/README.md#credits). Licensed under the terms in [LICENSE](LICENSE).
