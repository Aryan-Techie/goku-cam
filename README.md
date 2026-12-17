# Goku Cam

Webcam effects in real time: Goku's Instant Transmission, Sharingan, Amaterasu and crow flock.
Two fingers to your forehead toggles the effect for everyone in frame.

## Download

Go to **Releases** and get:
- `GokuCam-macOS.zip` for Mac (Apple silicon)
- `GokuCam-Windows.zip` for Windows 10/11

Unzip and run `GokuCam`. The first launch may show a security warning because the builds are not
code-signed: on Mac, right-click the app → **Open**; on Windows, click **More info → Run anyway**.

## Controls

| Key | Action |
|---|---|
| SPACE | Capture the background (step out of frame first, about 4 seconds). Only works while you are visible. |
| Two fingers to forehead (hold about 0.4 s) | Vanish, or reappear. Lift your fingers before the next toggle. |
| M | Next mode: goku → crow → sharingan → amaterasu |
| F | Fullscreen |
| Q / Esc | Quit |

The saved background is kept in `GokuCam` in your home folder, so you only press SPACE after the
room or lighting changes.

## Virtual camera (Google Meet, Zoom, etc.)

Run with `--virtualcam` to send the effect to a virtual camera.
- **Mac:** install [OBS](https://obsproject.com), start its Virtual Camera once, then quit OBS before
  launching Goku Cam. Choose **OBS Virtual Camera** in the app you are using.
- **Windows:** install OBS, start its Virtual Camera once, then close OBS before launching.

Start from a terminal to use the flags, e.g. `GokuCam --virtualcam --clean-window`.
`--clean-window` hides all on-screen text in the preview, so only the effect is sent.

## Run from source

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python crow_vanish.py --mode goku
```

Build a packaged app for your OS with `python build.py` (output in `dist/GokuCam`).

## Sound

Teleport sound: put your own `assets/sound/teleport.wav` in place to hear it in Goku mode.
The crow sounds are included.

## Credits

See [NOTICE.md](NOTICE.md). Licensed under the MIT License (see [LICENSE](LICENSE)).
