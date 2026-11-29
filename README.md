# The Whole Life of a Butterfly — Luminous Particle Simulation

A 3D-in-2D luminous particle and bloom glow simulation written in Python using **NumPy** and **Pygame**[cite: 7]. The script renders the complete metamorphosis of a butterfly (`MOTHER` → `EGG` → `LARVA` → `PUPA` → `BUTTERFLY`), including interactive 3D camera controls, dynamic day/night lighting, and headless MP4 video export via **FFmpeg**[cite: 7].

---

## Table of Contents

- [Overview & Visual Architecture](#overview--visual-architecture)
- [Features](#features)
  - [Life Cycle & Metamorphosis Timeline](#life-cycle--metamorphosis-timeline)
  - [3D Camera, Lighting & Particle Engine](#3d-camera-lighting--particle-engine)
- [Prerequisites & Setup](#prerequisites--setup)
  - [Windows](#windows)
  - [Linux (Ubuntu / Debian)](#linux-ubuntu--debian)
  - [Termux (Android / Headless Linux)](#termux-android--headless-linux)
- [Usage & CLI Flags](#usage--cli-flags)
- [Live Controls](#live-controls)
- [Configuration & Tuning](#configuration--tuning)
- [Troubleshooting](#troubleshooting)
- [Support](#support)

---

## Overview & Visual Architecture

Every element in the scene—the 3D botanical plant, hero leaf, eggs, hatching larvae, crawling caterpillar, hanging silk and chrysalis, emerging swallowtail butterfly, ground, grass blades, pebbles, sun/moon, stars, and floating motes—is generated and shaded as luminous particles projected through a 3D perspective camera (`720×672` internal resolution at `30 FPS` / up to `60 FPS` live display)[cite: 7].

---

## Features

## Demo Preview

https://github.com/user-attachments/assets/94689a11-ea14-4593-bf29-7e26a2c6275f

### Life Cycle & Metamorphosis Timeline

The simulation runs across a full `56.0`-second cycle (`LIFE_SECONDS = 56.0`) with live HUD captions, step markers, and day progression (`DAY 01` to `DAY 31`):

| Phase | Key Sub-Stages | What Happens in the Simulation |
| --- | --- | --- |
| **MOTHER** | `fade`, `arrive`, `lay`, `leave` | A swallowtail butterfly arrives along a 3D Catmull-Rom path, lays four eggs on the hero leaf, and flies away. |
| **EGG** | `eggs`, `hatch` | Eggs pop in, mature, wobble before hatching, and release tiny hatchling trails on the leaf. |
| **LARVA** | `larva`, `climb` | The caterpillar grows across molting stages, bites along the hero leaf margin, and climbs up toward the pupa site. |
| **PUPA** | `pupate`, `pupa` | Silk threads anchor near the stem/petiole while the larva transforms into a hanging chrysalis and develops wing markings inside. |
| **BUTTERFLY** | `emerge`, `expand`, `dry`, `fly`, `end` | A new swallowtail butterfly emerges, unfolds and dries its wings, and takes flight off-screen before fading out.[cite: 7]

### 3D Camera, Lighting & Particle Engine

- **Perspective 3D Camera (`Camera3D`)**: Supports real-time yaw orbit, pitch tilt, and zoom on top of subtle automatic camera motion[cite: 7].
- **Dynamic Day/Night Lighting**: Transitions from daylight during egg-laying to a day/night cycle with a luminous sun, rays, crescent moon, twinkling stars, and directional/rim/subsurface-style particle shading[cite: 7].
- **Bilinear Splatting & Multi-Scale Glow**: Accumulates direct and soft particles into light buffers and applies multi-tier box-blur bloom with exponential tone mapping[cite: 7].

---

## Prerequisites & Setup

**Python 3.8+** is required[cite: 7].

| Dependency | Purpose | Required? |
| --- | --- | --- |
| `numpy` | 3D vector math, spline curves, particle splatting, and blur pyramids | **Yes** |
| `pygame` | Live window, surface blitting, HUD rendering, and input/video frame handling | **Yes** |
| `ffmpeg` | Encoding raw RGB frames into `butterfly.mp4` in `--video` / headless mode | Optional (for MP4 export)[cite: 7] |

### Windows

1. **Install Python**:
   - Download Python from [python.org](https://www.python.org/downloads/) and check **"Add Python to PATH"** during installation.
2. **Install Python Libraries**:
   Open **Command Prompt** or **PowerShell** and run:
   ```cmd
   pip install numpy pygame
   ```
3. **Install FFmpeg (Optional — required only for `--video` export)**:
   - Install via `winget`:
     ```cmd
     winget install Gyan.FFmpeg
     ```
   - Or download a build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/), extract it, and add its `bin\` folder to your **System Environment Variables (`PATH`)**.
   - Restart your terminal and verify with `ffmpeg -version`.

### Linux (Ubuntu / Debian)

1. **Install System Dependencies & FFmpeg**:
   ```bash
   sudo apt update
   sudo apt install -y python3 python3-pip python3-numpy ffmpeg \
     libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev
   ```
2. **Install Pygame**:
   ```bash
   pip install pygame
   ```

### Termux (Android / Headless Linux)

If neither `DISPLAY` nor `WAYLAND_DISPLAY` is set on Linux (such as in plain Termux or SSH), the script automatically sets `SDL_VIDEODRIVER=dummy` and runs in `--video` mode[cite: 7].

```bash
pkg install x11-repo
pkg install python python-numpy clang ffmpeg sdl2 sdl2-gfx sdl2-image sdl2-mixer sdl2-ttf xorgproto
pip install pygame
```

> **Tip for Live Window on Termux:** Start **Termux:X11**, run `export DISPLAY=:0`, and launch `python butterfly_life.py`.

---

## Usage & CLI Flags

Clone the repository and enter the project folder:

```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
```

| Command | Mode | Description |
| --- | --- | --- |
| `python butterfly_life.py` | **Live Window** | Opens a resizable interactive Pygame window (`720×672` base resolution)[cite: 7]. |
| `python butterfly_life.py --video` | **MP4 Export** | Runs without a window and exports the full cycle at `30 FPS` (`libx264`, `CRF 17`, `yuv420p`) to `butterfly.mp4`[cite: 7]. |
| `python butterfly_life.py --fast` | **Half-Res Mode** | Renders at `1/2` resolution (`Q = 2`) and scales smoothly for slower devices[cite: 7]. |
| `python butterfly_life.py --video --fast` | **Fast Video Export** | Exports `butterfly.mp4` using half-resolution rendering[cite: 7]. |

*(Use `python3` instead of `python` on systems where Python 3 is invoked as `python3`.)*

---

## Live Controls

| Input | Action |
| --- | --- |
| **Mouse Drag** or **`Left` / `Right` / `Up` / `Down` Arrow Keys** | Orbit and tilt the 3D camera around the plant |
| **Mouse Wheel** or **`+` / `-`** | Zoom in / out (`0.45×` to `3.0×`) |
| **`Space`** | Pause / resume the simulation |
| **`R`** | Reset camera yaw, pitch, and zoom to default |
| **`ESC`** or **`Q`** or **Window Close (`×`)** | Quit the simulation[cite: 7] |

---

## Configuration & Tuning

Key parameters near the top of `butterfly_life.py` can be adjusted directly:

- **Dimensions & FPS**: `W, H = 720, 672` and `FPS = 30`[cite: 7].
- **Stage Durations**: `_D` controls the duration (in seconds) of each life-cycle stage (`fade`, `arrive`, `lay`, ..., `end`)[cite: 7].
- **Camera Defaults**: `CAM_TARGET`, `CAM_DIST`, and `CAM_FOV` control target point, distance, and field of view[cite: 7].
- **Glow Strength**: `GLOW = (0.9, 1.0, 1.1)` tunes the three bloom blur levels[cite: 7].

---

## Troubleshooting

- **`ffmpeg not found` in `--video` mode**:
  Install `ffmpeg` and ensure it is in your system `PATH` (`ffmpeg -version`).
- **Slow performance on older devices**:
  Use `python butterfly_life.py --fast` to reduce per-frame splatting work[cite: 7].
- **Headless environment switches to video mode automatically**:
  When no graphical display (`DISPLAY` / `WAYLAND_DISPLAY`) is present on Linux, `--video` mode is activated automatically[cite: 7].

---

## Support

If you find this project useful, consider buying me a coffee! ☕

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-ffdd00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/YOUR_USERNAME)
