# Friday for Windows

A voice-first AI agent that sees your PC screen and drives it for you: it looks at a screenshot,
moves the mouse, clicks and types like a person, and shows what it is doing in a small status pill.
Its design follows [OpenDive](../opendive-main) (a macOS app, MIT license); this Windows version was written from scratch in Python
and is called **Friday**.
It talks directly to **Gemini Live**, so you need your own [Gemini API key](https://aistudio.google.com/apikey).

> It controls your real desktop. Watch it while it works, keep sensitive windows closed.

## Run

```bat
run.bat
```

First run creates `.venv` and installs `requirements.txt`. Then **Friday > Settings**: paste your key
(stored in Windows Credential Manager), click **Detect models** and pick a Live model.
Type a task ("open Notepad and type hello") or press **Voice** and talk.

## Say "Friday"

Friday sits in the tray and listens for its name. Recognition of the wake words runs **on this PC** (the Windows speech
engine); your voice is not sent anywhere until you say "Friday".

| You say | What happens |
|---|---|
| **Friday** (or "Hey Friday") | starts a voice session, you hear a short beep; words right after it ("Friday, open Notepad") are kept |
| **Friday stop** | cancels the current task, stays open and listening |
| **Friday pause** / **resume** | pauses or resumes the pointer |
| **Friday shutdown** | ends the session, stops the microphone and quits the app completely |

A session does **not** end after a task: when Friday is done it waits for your next request, reconnects by itself if the
connection drops, and only **Stop**, Esc twice, "Friday shutdown" or Quit end it. Closing the window just hides it to the tray.
Turn this off in **Settings > Voice** (wake word and persistent session are separate switches).

Needs Windows 10 2004+ (screenshots hide the status pill) and Python 3.10+. No special permissions to grant.

## Control and safety

| | |
|---|---|
| Stop | Esc twice anywhere, the **Stop** button on the pill, "Friday stop" (task only) or "Friday shutdown" (everything) |
| Interrupt | Moving the mouse during an action aborts the batch |
| Steer | Type more text while a task runs ("use the other window") |
| Approval | Approve/Deny buttons on the pill (never takes focus) before: **Enter**, risky shortcuts (Alt+F4, Win+R, Ctrl+Shift+Del...), clicks on buttons labeled Send/Delete/Pay/Submit/Buy... (English, Tamil, Hindi, Chinese, Spanish, French, German), typing in a shell |
| Password fields | Typing is refused for password fields and when Windows cannot verify the focused field |
| Own UI | The agent cannot click Friday's own panel, and the pill is excluded from screenshots |
| Stale screen | A click is refused if the pixels around the target changed since the screenshot the model saw |

Label checks use Windows UI Automation and are heuristic. Controls that expose no label are allowed unless you
tick **Ask before clicking controls Friday can't identify**. Supervise sensitive tasks.

## What leaves your PC

To Gemini: a screenshot of the **selected display** at the start and after every batch of commands, your task
text, and, **only while a voice session is active**, your microphone audio. While waiting for "Friday" the microphone is
read locally; a 4-second rolling buffer is kept in memory (never saved) so your first words after the name are not lost. Logs in `%LOCALAPPDATA%\FridayWin\logs` hold only timings and
command verbs by default (`debug` also keeps screenshots; `off` writes nothing).

## Command language

The model acts through one tool, `computer(commands)`; coordinates are a 0-1000 grid over the screenshot.
See `friday/commands.py` (`REFERENCE`). Drawing commands (`rect`, `circle`, `line`, `arrow`, `label`, `clear`) are drawn on a click-through overlay that screenshots do not capture.

## Differences from the macOS version

One selected display per session, no separate agent pointer (it uses the real cursor, with a glow and name tag overlay),
no companion animation. Windows apps running as Administrator ignore input from a normal-privilege agent.

## Develop

```bat
.venv\Scripts\python -m pytest tests
.venv\Scripts\python -m friday --selftest [--models]
build_exe.bat
.venv\Scripts\python tools\e2e.py   # real SDK + real Notepad + real keyboard against a local fake Gemini Live server
.venv\Scripts\python tools\bench.py   # accuracy benchmark: 13 UI tasks in a fullscreen test app, real Gemini (uses your key; don't touch the mouse)
```

Tests use a scripted fake Live session and fake input, so they never touch your mouse. `--selftest` only reads
(screen capture, UI Automation, key presence). The Live protocol follows the macOS client (screenshots as image
turns, SILENT tool responses); the default model name `gemini-4-live` is copied from it, so use **Detect models**
if your key doesn't have it.

## Windows reliability changes

Choose the display number under **Settings > Pointer** (1 is the default). Opening Settings stops the active
session. The selected display feeds both model screenshots and input validation. Missing displays stop capture;
layout or resolution changes during a session require checking the selection and starting a new session.
Display numbers follow the capture library enumeration, so recheck them after docking. This is one-display
operation, not automatic navigation across displays. Pointer glow, click ripples and drawings now use the
monitor containing their physical coordinates and that monitor's scale factor. The overlay window moves to
that screen; coordinates are converted by subtracting its physical origin before dividing by its scale.
Windows monitor device names are matched to Qt screens, so negative origins and mixed scaling do not rely
on monitor order or the primary screen. Circles use the same per-monitor scale for their radius.

Crossing to a different monitor clears the old trail, ripples and annotations. Display removal, geometry or
DPI changes hide stale visuals; the next valid event rebuilds the mapping. Points outside a connected display
or temporarily unmatched Windows/Qt screens hide the overlay rather than showing it on another display.
The overlay remains click-through, does not take focus, and reapplies screenshot exclusion when shown.
Qt initializes GUI DPI awareness; non-GUI command-line entry points keep their Windows DPI helper.

Password-field detection now distinguishes unknown from non-password fields. If Windows UI Automation times out
or cannot identify a focused field, Friday refuses typing; use a supported field or type manually.
Capture contexts refresh the monitor layout on each capture, trading some capture overhead for reliable docking behavior.

The benchmark defaults to denying approval requests. To measure assisted test-app tasks explicitly:

```bat
.venv\Scripts\python tools\bench.py --repeat 3 --output autonomous.json
.venv\Scripts\python tools\bench.py --repeat 3 --approve-test-actions --output assisted.json
```

Both commands control the real desktop and send screenshots of display 1 to Gemini. Keep unrelated windows closed.
JSON records each trial, terminal status, verified outcome, latency, real action-batch count and approval count.
A timeout or failed session is not a pass, even if the form partially reached its target state. Assisted passes
are separate from autonomous passes. These are local regression tasks, not a comparable Skydive benchmark score.

Before claiming broad Windows compatibility, run the same suite on Windows 10/11 machines with 100%, 125%, 150%
and 200% scaling; 1080p/1440p/4K and portrait screens; external displays left of the laptop; dock/undock and
lock/unlock; missing audio devices; and restricted/elevated applications. ARM64 packaging and physical mixed-monitor combinations
still need device validation. Unit tests alone do not certify every Windows PC.

Mixed-DPI regression coverage includes 100%, 125%, 150%, 175% and 200% scaling, monitors to the right/left/above,
fractional local coordinates, monitor switching, annotation placement/radius, and disappearing displays.
For a physical check, select each connected display in Settings, request a pointer move and a circle around
a visible target near its center and corners, and verify alignment without a desktop-origin offset. Repeat
with different display scaling and after docking; a layout change should stop the session and clear stale visuals.

Coordinate references: [Qt high-DPI screen geometry](https://doc.qt.io/qt-6/highdpi.html) and
[Windows MonitorFromPoint](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-monitorfrompoint).

## Use Friday from a phone (or a Mac, tablet, another PC)

Sign in to Flux with the same account and choose **Friday**. There is nothing to link. The PC must have been opened in Flux
with that account once (choose Friday, click **Allow** the first time), and be on with Friday running.

The PC connects out to the Flux backend (`/friday/*`), so nothing is opened on your home network. The backend lets only the
owning account through and only passes messages on. **Anyone who can sign in to the account can give Friday tasks**, so keep
its password safe. The PC shows a notice when another device connects; **Phone** in the Friday window switches this off.
Another device cannot switch on the PC's microphone, and risky steps still ask.

- The server address must be `https://`. Plain `http://` works only for a backend on this same PC.
- Pages allowed to ask for Friday: `localhost:3000`, the live site, and `bridge_origins` in the settings file.
- Run the backend with **one worker**: the relay keeps its connections in memory.
- Voice on the phone uses the phone browser's own speech recognition, which needs the site to be on `https://`.
- A phone controls Friday on the PC. A web page cannot operate the phone itself.
