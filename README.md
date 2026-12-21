# Hand Recognition System

A collection of three real-time, pure-software **Computer Vision & Hand Gesture Recognition** applications built in Python using **OpenCV** and **MediaPipe Hands**. Each project runs on a standard webcam with multi-threaded tracking for smooth, low-latency interaction.

![Python](https://img.shields.io/badge/Python-3.9%20--%203.12-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands%20API-orange)
![Pygame](https://img.shields.io/badge/Pygame-60%20FPS%20Engine-yellow)

---

## Projects Included

| Project | File | Description |
| :--- | :--- | :--- |
| **Star Defender** | `game.py` | 60 FPS gesture-controlled arcade space shooter with boss battles, procedural sprites/audio, live camera PiP preview, and automatic mouse fallback. |
| **Air Harp** | `air_harp.py` | Augmented Reality (AR) virtual string instrument where you draw glowing strings in mid-air and pluck them with real-time Karplus-Strong guitar synthesis. |
| **Air Mouse Pro** | `air_mouse_pro.py` | Full desktop cursor & OS controller supporting pinch click/drag/scroll, clap-to-launch/sleep, wave-to-minimize, voice commands, and real on-screen keyboard toggling. |

---

## Key Technical Highlights

- **Multi-Threaded Webcam & Landmark Tracking:** Camera capture and MediaPipe 21-landmark inference run in background threads so rendering and cursor movement stay fluid (60 FPS for games/AR, ~200 Hz gliding for the air mouse).
- **One-Euro Adaptive Filtering:** Minimizes hand jitter when stationary while preserving fast response during rapid motion (`Star Defender` & `Air Mouse Pro`).
- **Hysteresis & Frame Confirmation:** Uses dual pinch thresholds (`PINCH_ON` / `PINCH_OFF`) and multi-frame debouncing to eliminate accidental flicker.
- **Zero External Media Assets:** Both `Star Defender` and `Air Harp` generate all graphics (3x supersampled sprites, glowing Bezier strings, particles) and audio (lasers, explosions, Karplus-Strong guitar voices) procedurally in NumPy.

---

## 1. Star Defender (`game.py`)

A gesture-controlled laser defense space shooter with progressive levels, enemy waves, multi-pattern boss fights, shields, pickups, and persistent high scores.

### Hand Controls
| Gesture | Action |
| :--- | :--- |
| **Open Palm / Point** | Steer the spaceship |
| **Pinch (Thumb + Index)** | Fire lasers |
| **Fist** | Activate energy shield (recharges when released) |
| **Hold Open Palm (1s)** | Start / Play Again |

> **No webcam?** The game automatically falls back to mouse mode (`Left Click` = Fire, `Right Click` = Shield).

### Keyboard Shortcuts
`Enter` / `R`: Start or Restart | `P`: Pause | `M`: Mute | `F`: Fullscreen | `Space`: Fire | `Q` / `Esc`: Quit

---

## 2. Air Harp (`air_harp.py`)

An augmented reality musical instrument that lets you spawn, resize, and pluck glowing neon strings over your live webcam feed.

### Hand Controls
| Gesture | Action |
| :--- | :--- |
| **Pinch with BOTH hands (hold 0.25s) & release** | Create a new virtual string |
| **Pinch near a string endpoint & drag** | Move or resize the string (shorter = higher pitch) |
| **Swipe index fingertip across a string** | Pluck the string with dynamic velocity & particle sparks |

### Built-in Audio Engine
- **4 Guitar Voices (`G`):** Steel Acoustic, Nylon Classical, Electric Clean, Electric Overdrive
- **8 Tunings / Scales (`T`):** Hirajoshi, C Major Pentatonic, Standard (E A D G B E), Drop D, Open G, DADGAD, Open E, Half-step down (Eb)

### Keyboard Shortcuts
`C` / `Space`: Clear all strings | `Z`: Undo last string | `T`: Next tuning | `G`: Next guitar voice | `H`: Toggle HUD | `F`: Fullscreen | `Q` / `Esc`: Quit

---

## 3. Air Mouse Pro (`air_mouse_pro.py`)

A hands-free desktop control suite combining hand tracking, audio/visual clap detection, wave detection, and optional voice commands.

### Hand Controls
| Gesture | Action |
| :--- | :--- |
| **Move Hand** | Move system cursor |
| **Thumb + Index Tap** | Left click (hold + move = Drag, 2 taps = Double click) |
| **Thumb + Middle Tap** | Right click |
| **Thumb + Ring (Hold + Move Up/Down)** | Joystick-style scrolling |
| **Fist** | Freeze/rest cursor |
| **Wave Open Hand (Left–Right)** | Minimize all windows (Show Desktop) |
| **Both Fists (1s) or Thumb + Pinky (1s)** | Toggle OS On-Screen Keyboard |
| **Two-Hand Pinch & Spread** *(with `--extras`)* | Zoom in / out |
| **Open-Palm Swipe** *(with `--extras`)* | Browser Back / Forward |

### Clap & Voice Automation
- **Clap Once** *(visual hand clap or mic sound)*: Launches Google Chrome.
- **Clap Again** *(within 60s)*: Triggers a 3-second countdown to put the PC to sleep (clap again or press `C` to cancel).
- **Voice Commands** *(optional, requires internet)*: Say `"open chrome"`, `"open vs code"`, `"search <query>"`, `"minimize"`, `"close tab"`, `"volume up"`, `"screenshot"`, etc.

### Keyboard Shortcuts
`P`: Pause | `O`: Toggle OS Keyboard | `C`: Cancel sleep | `1`: Test clap | `D`: Toggle Practice (dry-run) mode | `Q` / `Esc`: Quit

---

## Installation

### Prerequisites
- **Python 3.9 – 3.12** recommended
- A working **webcam** (and a **microphone** if using sound-clap or voice commands in Air Mouse Pro)

> **Important MediaPipe Version Note:** These scripts use the classic `mp.solutions.hands` API, which requires `mediapipe<0.10.20`. Newer MediaPipe releases removed the legacy `solutions` namespace.

### Setup Steps
```bash
# 1. Clone the repository
git clone [https://github.com/akshay040503/hand-recognition-system.git](https://github.com/akshay040503/hand-recognition-system.git)
cd hand-recognition-system

# 2. (Recommended) Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

Run any of the three modules directly:

```bash
# Launch Star Defender
python game.py

# Launch Air Harp
python air_harp.py

# Launch Air Mouse Pro (Real control)
python air_mouse_pro.py

# Launch Air Mouse Pro in safe Practice Mode (no mouse movement, no app launching, no sleep)
python air_mouse_pro.py --dry-run
```

### Useful `air_mouse_pro.py` CLI Flags
```bash
python air_mouse_pro.py --extras                 # Enable 2-hand zoom & palm swipe back/forward
python air_mouse_pro.py --clap-mode hands        # Use camera hand-clap only (no mic)
python air_mouse_pro.py --no-voice               # Disable voice commands
python air_mouse_pro.py --list-mics              # List available microphone device indices
```

---

## Demo Screenshots

> Add your screenshots or GIFs inside an `assets/` folder and link them below:
> ```markdown
> ![Star Defender Demo](assets/star_defender.gif)
> ![Air Harp Demo](assets/air_harp.gif)
> ![Air Mouse Pro Demo](assets/air_mouse_pro.gif)
> ```

---

## License

This project is open-source and available under the [MIT License](LICENSE).