# Camera Viewer Pi

A self-hosted viewer and web control panel for RTSP IP cameras, built to run on a Raspberry Pi with a monitor attached. It shows a live local display (fullscreen grid, dual-camera, single-camera, or auto-rotating views) and serves a password-protected web dashboard for the same feeds plus camera management, on the same local network.

![Camera System web page: camera status, viewer (feed hidden here for privacy) and play, stop, grid and rotate controls](docs/dashboard.png)

Originally built around Reolink-style cameras (`rtsp://user:pass@ip:554/h264Preview_01_sub`), but works with any RTSP source.

## Features

- **Local fullscreen display** (via OpenCV) on an HDMI-connected monitor: 3x2 grid of all cameras, two configurable dual-camera views, single-camera view, and an auto-rotate mode that cycles through every camera.
- **Web dashboard** (Flask) on port 5000 with the same live views as an MJPEG stream, playback controls, and a per-camera status indicator (online / connecting / error).
- **Password-protected**: the first visit prompts you to set a password directly in the browser (nothing is stored or transmitted in plaintext, and no default/shared password ships with the app). Every page and the video stream itself require a signed-in session.
- **Camera management from the browser** — add, rename, re-order, or delete cameras without touching a config file or restarting the service by hand. Deleting a camera cleanly closes its RTSP connection instead of leaving it running in the background.
- **Resilient capture threads** — each camera's RTSP connection runs in its own thread with automatic reconnect/backoff on failure, and threads are properly stopped (not leaked) whenever the camera list changes.

## Requirements

- Raspberry Pi (or any Linux box) with a monitor attached, running a desktop session (X11 or Wayland/XWayland)
- Python 3
- OpenCV with FFmpeg support — on Raspberry Pi OS, install via apt (not pip) for hardware-appropriate builds:
  ```bash
  sudo apt install python3-opencv
  ```
- Remaining Python dependencies from `requirements.txt`:
  ```bash
  pip3 install -r requirements.txt
  ```

## Setup

1. Copy `cameras.example.json` to `cameras.json` and fill in your real RTSP URLs:
   ```bash
   cp cameras.example.json cameras.json
   ```
   `cameras.json` is gitignored — it holds real camera credentials and IPs and should never be committed.

2. Run it directly to test:
   ```bash
   python3 camplayer.py
   ```
   Then visit `http://<pi-ip>:5000/` from a browser on the same network. The first visit will ask you to set a password — that's stored locally as a hash in `auth_config.json` (also gitignored) and is never written anywhere in plaintext.

3. To run automatically on boot, install it as a systemd service (assumes the app lives at `/home/pi/camplayer.py`):
   ```bash
   sudo cp camplayer.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now camplayer.service
   ```

## Local display controls

With the fullscreen window focused, on the physical monitor:

| Key | Action |
|---|---|
| `g` | Grid view (all cameras) |
| `1` / `2` / `3` | Jump to a specific camera (single view) |
| `r` | Rotate through all cameras |
| `space` | Play / pause |
| `q` | Quit |

Everything else (grid pairs, delete, reorder, add) is managed from the web dashboard.

## Notes on security

This is designed for a trusted home LAN, not the open internet:

- The web dashboard is served over plain HTTP — don't expose port 5000 to the internet without putting it behind a reverse proxy with TLS.
- The login is a single shared password gate, not a multi-user account system — appropriate for a household device, not a multi-tenant one.
- RTSP URLs (including camera credentials) are visible in the Camera Configuration panel to anyone signed in.

## License

[MIT](LICENSE) © 2026 lagerbeer
