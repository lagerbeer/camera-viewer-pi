#!/usr/bin/env python3

import cv2
import threading
import time
import json
import os
import logging
import secrets
from flask import Flask, Response, render_template_string, request, jsonify, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
from datetime import datetime
import signal
import sys

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logging.info("Camera System Starting...")

# Configuration
CAMERA_CONFIG = "/home/pi/cameras.json"

# Load cameras
if os.path.exists(CAMERA_CONFIG):
    with open(CAMERA_CONFIG, 'r') as f:
        CAMERAS = json.load(f)
else:
    CAMERAS = {
        "Cam1": "rtsp://username:password@192.168.1.101:554/h264Preview_01_sub",
        "Cam2": "rtsp://username:password@192.168.1.102:554/h264Preview_01_sub",
    }
    with open(CAMERA_CONFIG, 'w') as f:
        json.dump(CAMERAS, f, indent=2)

# Global state
current_mode = "grid"  # Start with grid mode
current_camera = next(iter(CAMERAS), None)
playing = True
frames = {name: None for name in CAMERAS}
camera_status = {name: "connecting" for name in CAMERAS}
rotate_index = 0
rotate_lock = threading.Lock()
system_running = True

# Tracks the running capture thread + its stop signal for each camera, so
# threads for cameras that get deleted or renamed can be shut down cleanly
# instead of continuing to run (and hold RTSP connections open) forever.
capture_threads = {}
capture_threads_lock = threading.Lock()

# Display resolution (for monitor)
DISPLAY_WIDTH, DISPLAY_HEIGHT = 1920, 1080
# Stream resolution (for web - smaller for performance)
STREAM_WIDTH, STREAM_HEIGHT = 1280, 720

app = Flask(__name__)

# ---------- Authentication ----------
# Single shared password gate (this is a family LAN device, not a
# multi-user system). The password is only ever set/typed directly in the
# browser - it never passes through config files checked into git or any
# chat/log. The secret key is generated once and persisted so sessions
# survive a service restart.
AUTH_CONFIG = "/home/pi/auth_config.json"
SECRET_KEY_FILE = "/home/pi/.flask_secret_key"

if os.path.exists(SECRET_KEY_FILE):
    with open(SECRET_KEY_FILE, 'r') as f:
        app.secret_key = f.read().strip()
else:
    app.secret_key = secrets.token_hex(32)
    with open(SECRET_KEY_FILE, 'w') as f:
        f.write(app.secret_key)
    os.chmod(SECRET_KEY_FILE, 0o600)

def load_password_hash():
    if os.path.exists(AUTH_CONFIG):
        with open(AUTH_CONFIG, 'r') as f:
            return json.load(f).get('password_hash')
    return None

def save_password_hash(password_hash):
    with open(AUTH_CONFIG, 'w') as f:
        json.dump({'password_hash': password_hash}, f)
    os.chmod(AUTH_CONFIG, 0o600)

PUBLIC_ENDPOINTS = {'setup', 'login', 'static'}

@app.before_request
def require_login():
    if request.endpoint in PUBLIC_ENDPOINTS or request.endpoint is None:
        return
    if load_password_hash() is None:
        return redirect(url_for('setup'))
    if not session.get('logged_in'):
        return redirect(url_for('login'))

def capture_frames(camera_name, rtsp_url, stop_event):
    """Capture frames from RTSP stream"""
    global frames, camera_status, system_running

    logging.info(f"Starting capture thread for {camera_name}")
    cap = None
    retries = 0
    max_retries = 5

    while system_running and not stop_event.is_set():
        try:
            if cap is None:
                logging.info(f"Connecting to {camera_name}...")
                # Set RTSP options
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
                cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                if not cap.isOpened():
                    raise Exception("Failed to open stream")
                
                camera_status[camera_name] = "connected"
                retries = 0
            
            ret, frame = cap.read()
            
            if ret and frame is not None:
                # Store frame
                frames[camera_name] = frame
                camera_status[camera_name] = "online"
                retries = 0
            else:
                retries += 1
                camera_status[camera_name] = f"error ({retries}/{max_retries})"
                
                # Create error frame
                error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(error_frame, f"{camera_name} - No Signal", (50, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                frames[camera_name] = error_frame
                
                if retries > max_retries:
                    logging.warning(f"Failed to capture from {camera_name}, reconnecting...")
                    cap.release()
                    cap = None
                    time.sleep(2)
                else:
                    time.sleep(0.1)
                    
        except Exception as e:
            logging.error(f"Error in {camera_name}: {e}")
            if cap:
                cap.release()
                cap = None
            time.sleep(1)
    
    if cap:
        cap.release()
    logging.info(f"Capture thread for {camera_name} stopped")

def start_capture_threads():
    """Start capture threads for all cameras that don't already have one running"""
    with capture_threads_lock:
        for name, url in CAMERAS.items():
            if name in capture_threads:
                continue
            stop_event = threading.Event()
            t = threading.Thread(target=capture_frames, args=(name, url, stop_event),
                               name=f"cam-{name}", daemon=True)
            capture_threads[name] = (t, stop_event)
            t.start()
            logging.info(f"Started thread for {name}")

def stop_capture_threads(names=None):
    """Signal capture threads to stop and wait for them to exit.

    Without this, editing or deleting a camera left its old thread running
    forever, still holding the RTSP connection open.
    """
    with capture_threads_lock:
        targets = list(capture_threads.keys()) if names is None else [n for n in names if n in capture_threads]
        entries = [(name, capture_threads.pop(name)) for name in targets]

    for name, (thread, stop_event) in entries:
        stop_event.set()
    for name, (thread, stop_event) in entries:
        thread.join(timeout=3)
        logging.info(f"Stopped thread for {name}")

# Start capture threads
start_capture_threads()

def create_grid_frame(target_size='display'):
    """Create a 2x3 grid of all cameras"""
    if target_size == 'display':
        width, height = DISPLAY_WIDTH, DISPLAY_HEIGHT
    else:
        width, height = STREAM_WIDTH, STREAM_HEIGHT
    
    rows, cols = 2, 3
    cell_w, cell_h = width // cols, height // rows
    
    grid = np.zeros((height, width, 3), dtype=np.uint8)
    
    for i, name in enumerate(list(CAMERAS.keys())[:6]):
        frame = frames.get(name)
        if frame is not None:
            # Resize to cell size
            resized = cv2.resize(frame, (cell_w, cell_h))
            
            # Add camera label
            cv2.putText(resized, name, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Add status indicator
            status = camera_status.get(name, "unknown")
            color = (0, 255, 0) if status == "online" else (0, 0, 255)
            cv2.circle(resized, (cell_w - 30, 30), 10, color, -1)
            
            x, y = (i % cols) * cell_w, (i // cols) * cell_h
            grid[y:y+cell_h, x:x+cell_w] = resized
        else:
            # Empty cell
            cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            cv2.putText(cell, f"No Signal", (cell_w//4, cell_h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            x, y = (i % cols) * cell_w, (i // cols) * cell_h
            grid[y:y+cell_h, x:x+cell_w] = cell
    
    return grid

def dual_grid_cameras(pair_index):
    """Camera names for a dual-grid view, by position rather than a fixed
    name, so deleting or renaming a camera can't leave Grid2A/Grid2B stuck
    pointing at a camera that no longer exists."""
    names = list(CAMERAS.keys())
    start = pair_index * 2
    return names[start:start + 2]

def create_dual_grid_frame(cameras, target_size='display'):
    """Create a 2x1 grid for two cameras"""
    if target_size == 'display':
        width, height = DISPLAY_WIDTH, DISPLAY_HEIGHT
    else:
        width, height = STREAM_WIDTH, STREAM_HEIGHT

    grid = np.zeros((height, width, 3), dtype=np.uint8)
    cell_h = height // 2

    if not cameras:
        cv2.putText(grid, "Not enough cameras configured", (width // 6, height // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        return grid

    for i, name in enumerate(cameras[:2]):
        frame = frames.get(name)
        if frame is not None:
            resized = cv2.resize(frame, (width, cell_h))
            
            # Add camera label
            cv2.putText(resized, name, (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            
            grid[i * cell_h:(i + 1) * cell_h, 0:width] = resized
        else:
            cell = np.zeros((cell_h, width, 3), dtype=np.uint8)
            cv2.putText(cell, f"No Signal - {name}", (width//4, cell_h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            grid[i * cell_h:(i + 1) * cell_h, 0:width] = cell
    
    return grid

def create_single_frame(camera_name, target_size='display'):
    """Create single camera frame"""
    if target_size == 'display':
        width, height = DISPLAY_WIDTH, DISPLAY_HEIGHT
    else:
        width, height = STREAM_WIDTH, STREAM_HEIGHT
    
    frame = frames.get(camera_name)
    if frame is not None:
        resized = cv2.resize(frame, (width, height))
        # Add camera label
        cv2.putText(resized, camera_name, (30, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        return resized
    else:
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(blank, f"No Signal - {camera_name}", 
                   (width//4, height//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        return blank

def display_loop():
    """Handle local display output (for monitor)"""
    global current_mode, current_camera, playing, rotate_index, system_running
    
    logging.info("Starting local display loop")
    
    # Create window
    window_name = "IP Camera System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    last_rotate_time = time.time()
    rotate_interval = 10  # seconds
    
    while system_running:
        try:
            if playing:
                # Get frame based on current mode
                if current_mode == "grid":
                    frame = create_grid_frame('display')
                elif current_mode == "grid2a":
                    frame = create_dual_grid_frame(dual_grid_cameras(0), 'display')
                elif current_mode == "grid2b":
                    frame = create_dual_grid_frame(dual_grid_cameras(1), 'display')
                elif current_mode == "rotate" and CAMERAS:
                    # Rotate through cameras
                    if time.time() - last_rotate_time > rotate_interval:
                        with rotate_lock:
                            rotate_index = (rotate_index + 1) % len(CAMERAS)
                        last_rotate_time = time.time()

                    camera_name = list(CAMERAS.keys())[rotate_index % len(CAMERAS)]
                    frame = create_single_frame(camera_name, 'display')

                    # Add rotation indicator
                    cv2.putText(frame, f"Rotating: {camera_name}", (50, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                else:  # single mode
                    frame = create_single_frame(current_camera, 'display')
                
                # Display frame
                cv2.imshow(window_name, frame)
                
            else:
                # Show paused screen
                blank = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3), dtype=np.uint8)
                cv2.putText(blank, "System Paused", 
                           (DISPLAY_WIDTH//3, DISPLAY_HEIGHT//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                cv2.imshow(window_name, blank)
            
            # Check for key presses
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                logging.info("Quit key pressed")
                system_running = False
                break
            elif key == ord('g'):
                current_mode = "grid"
                logging.info("Switched to grid mode")
            elif key == ord('1'):
                current_mode = "single"
                current_camera = "Cam1"
                logging.info("Switched to Cam1")
            elif key == ord('2'):
                current_mode = "single"
                current_camera = "Cam2"
                logging.info("Switched to Cam2")
            elif key == ord('3'):
                current_mode = "single"
                current_camera = "Cam3"
                logging.info("Switched to Cam3")
            elif key == ord('r'):
                current_mode = "rotate"
                logging.info("Switched to rotate mode")
            elif key == ord(' '):  # space bar
                playing = not playing
                logging.info(f"Play/Pause: {playing}")
                
        except Exception as e:
            logging.error(f"Display loop error: {e}")
            time.sleep(1)
    
    cv2.destroyAllWindows()
    logging.info("Display loop stopped")

# Start display thread
display_thread = threading.Thread(target=display_loop, daemon=True)
display_thread.start()
logging.info("Started display thread")

def generate_frames():
    """Generate MJPEG stream for web"""
    while system_running:
        if playing:
            try:
                if current_mode == "grid":
                    frame = create_grid_frame('stream')
                elif current_mode == "grid2a":
                    frame = create_dual_grid_frame(dual_grid_cameras(0), 'stream')
                elif current_mode == "grid2b":
                    frame = create_dual_grid_frame(dual_grid_cameras(1), 'stream')
                elif current_mode == "rotate" and CAMERAS:
                    camera_name = list(CAMERAS.keys())[rotate_index % len(CAMERAS)]
                    frame = create_single_frame(camera_name, 'stream')
                else:
                    frame = create_single_frame(current_camera, 'stream')
                
                # Encode as JPEG
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + 
                           buffer.tobytes() + b'\r\n')
            except Exception as e:
                logging.error(f"Stream error: {e}")
                time.sleep(0.1)
        else:
            # Send paused frame
            blank = np.zeros((STREAM_HEIGHT, STREAM_WIDTH, 3), dtype=np.uint8)
            cv2.putText(blank, "Stream Paused", (STREAM_WIDTH//4, STREAM_HEIGHT//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', blank)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + 
                       buffer.tobytes() + b'\r\n')
            time.sleep(1)

# HTML Template with full configuration panel
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Camera System</title>
    <style>
        :root {
            --bg: #0a0e17;
            --bg-glow: radial-gradient(ellipse at 50% -10%, rgba(79, 209, 255, 0.08), transparent 60%);
            --panel: #121a2c;
            --panel-alt: #17203a;
            --border: #223052;
            --text: #eef2ff;
            --text-dim: #8a94b3;
            --text-faint: #5b6584;
            --cyan: #4fd1ff;
            --green: #43e58a;
            --red: #ff5c72;
            --amber: #ffb454;
            --purple: #b48cff;
            --font: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: var(--font);
            background: var(--bg);
            background-image: var(--bg-glow);
            min-height: 100vh;
            color: var(--text);
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 28px 24px 60px;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 16px;
            padding-bottom: 20px;
            margin-bottom: 24px;
            border-bottom: 1px solid var(--border);
        }

        .header .title-block { display: flex; align-items: center; gap: 14px; }
        .header .title-icon { width: 34px; height: 34px; flex: 0 0 auto; }
        .header h1 { color: var(--text); font-size: 1.6rem; font-weight: 600; }
        .header .subtitle { color: var(--text-dim); font-size: 0.9rem; margin-top: 2px; }

        .status-bar {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            max-width: 640px;
            justify-content: flex-end;
        }

        .logout-link {
            color: var(--text-dim);
            font-size: 0.85rem;
            text-decoration: none;
        }
        .logout-link:hover { color: var(--cyan); }

        .status-item {
            background: var(--panel);
            border: 1px solid var(--border);
            padding: 7px 14px;
            border-radius: 20px;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            gap: 8px;
            color: var(--text-dim);
        }

        .status-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex: 0 0 auto; }
        .status-dot.online { background: var(--green); box-shadow: 0 0 8px var(--green); }
        .status-dot.connecting { background: var(--amber); }
        .status-dot.error, .status-dot.connected { background: var(--red); }

        .panel {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 22px;
            margin-bottom: 22px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        }

        .video-frame {
            width: 100%;
            border-radius: 10px;
            border: 1px solid var(--border);
            background: #000;
            aspect-ratio: 16/9;
            object-fit: contain;
            display: block;
        }

        .timestamp { color: var(--text-faint); font-size: 0.8rem; margin-top: 10px; text-align: right; }

        .panel h2 {
            color: var(--text);
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 16px;
        }

        .control-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
        }

        .camera-selector { margin-bottom: 15px; }

        .camera-selector select, .config-item input, .new-camera input {
            width: 100%;
            padding: 11px 12px;
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 14px;
            outline: none;
            background: var(--panel-alt);
            color: var(--text);
            font-family: var(--font);
            transition: border-color 0.2s;
        }

        .camera-selector select:focus, .config-item input:focus, .new-camera input:focus {
            border-color: var(--cyan);
        }

        .control-btn {
            padding: 12px 18px;
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            background: var(--panel-alt);
            color: var(--text);
            font-family: var(--font);
        }

        .control-btn:hover { transform: translateY(-1px); border-color: var(--cyan); }
        .control-btn.active { background: var(--cyan); color: #071018; border-color: var(--cyan); }
        .control-btn.play { background: var(--green); color: #04140b; border-color: var(--green); }
        .control-btn.stop { background: var(--red); color: #1a0508; border-color: var(--red); }

        /* Configuration Panel */
        .config-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            padding: 8px 4px;
            margin-bottom: 6px;
        }

        .config-header h2 { margin: 0; }

        .config-header .toggle-icon {
            font-size: 20px;
            color: var(--cyan);
            transition: transform 0.3s;
        }

        .config-header.collapsed .toggle-icon { transform: rotate(-90deg); }

        .config-content {
            transition: max-height 0.3s ease-out;
            overflow: hidden;
            max-height: 3000px;
        }

        .config-content.collapsed { max-height: 0; }

        .camera-config { display: grid; gap: 14px; margin-bottom: 20px; margin-top: 10px; }

        .config-item {
            background: var(--panel-alt);
            padding: 16px;
            border-radius: 10px;
            border-left: 3px solid var(--cyan);
            display: flex;
            gap: 14px;
            align-items: flex-end;
            flex-wrap: wrap;
        }

        .config-item .fields { flex: 1 1 320px; min-width: 0; }

        .config-item label {
            display: block;
            font-weight: 600;
            color: var(--text-dim);
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }

        .config-item input { margin-top: 8px; }
        .config-item input:first-child { margin-top: 0; }

        .btn-delete {
            flex: 0 0 auto;
            background: transparent;
            color: var(--red);
            border: 1px solid var(--red);
            padding: 10px 18px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            font-family: var(--font);
            transition: all 0.2s;
        }

        .btn-delete:hover { background: var(--red); color: #1a0508; }

        .row-actions { flex: 0 0 auto; display: flex; gap: 8px; align-items: center; }

        .btn-move {
            background: transparent;
            color: var(--text-dim);
            border: 1px solid var(--border);
            width: 38px;
            height: 38px;
            border-radius: 8px;
            font-size: 13px;
            cursor: pointer;
            font-family: var(--font);
            transition: all 0.2s;
        }

        .btn-move:hover:not(:disabled) { border-color: var(--cyan); color: var(--cyan); }
        .btn-move:disabled { opacity: 0.3; cursor: default; }

        .new-camera {
            background: var(--panel-alt);
            padding: 18px;
            border-radius: 10px;
            border: 1px dashed var(--border);
            margin-bottom: 20px;
        }

        .new-camera h3 { color: var(--text-dim); font-size: 0.95rem; font-weight: 600; margin-bottom: 12px; }
        .new-camera input { margin-bottom: 10px; }

        .btn-update {
            background: var(--cyan);
            color: #071018;
            padding: 14px 30px;
            border: none;
            border-radius: 8px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            width: 100%;
            font-family: var(--font);
        }

        .btn-update:hover { filter: brightness(1.08); }

        .config-note { color: var(--text-faint); font-size: 0.8rem; margin-top: 12px; text-align: center; }

        /* Toast notification */
        .toast {
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: var(--panel);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 12px 22px;
            border-radius: 8px;
            animation: slideIn 0.3s ease;
            z-index: 1000;
            box-shadow: 0 10px 30px rgba(0,0,0,0.4);
        }

        @keyframes slideIn {
            from { transform: translateX(120%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }

        @media (max-width: 768px) {
            .container { padding: 16px; }
            .control-grid { grid-template-columns: repeat(2, 1fr); }
            .config-item { flex-direction: column; align-items: stretch; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="title-block">
                <svg class="title-icon" viewBox="0 0 24 24" fill="none" stroke="var(--cyan)" stroke-width="1.6">
                    <rect x="2" y="6" width="15" height="12" rx="2"/>
                    <path d="M17 10l5-3v10l-5-3" stroke-linejoin="round"/>
                </svg>
                <div>
                    <h1>Camera System</h1>
                    <div class="subtitle">{{ cameras|length }} camera{{ 's' if cameras|length != 1 else '' }} configured</div>
                </div>
            </div>
            <div style="display:flex; flex-direction:column; align-items:flex-end; gap:8px;">
                <a href="{{ url_for('logout') }}" class="logout-link">Sign Out</a>
                <div class="status-bar" id="statusBar">
                    {% for cam, status in camera_status.items() %}
                    <div class="status-item">
                        <span class="status-dot {{ status.split()[0] }}"></span>
                        <span>{{ cam }}: {{ status }}</span>
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>

        <div class="panel">
            <img src="{{ url_for('video_feed') }}" class="video-frame" id="videoFeed">
            <div class="timestamp" id="timestamp"></div>
        </div>

        <div class="panel">
            <h2>Camera Controls</h2>
            <div class="camera-selector">
                <select id="cameraSelect">
                    {% for cam in cameras %}
                    <option value="{{ cam }}" {% if cam == current_camera %}selected{% endif %}>{{ cam }}</option>
                    {% endfor %}
                </select>
            </div>

            <div class="control-grid">
                <button class="control-btn play" data-mode="_play" onclick="sendControl('Play')">&#9654; Play</button>
                <button class="control-btn stop" data-mode="_stop" onclick="sendControl('Stop')">&#9632; Stop</button>
                <button class="control-btn {% if current_mode == 'grid' %}active{% endif %}" data-mode="grid" onclick="sendControl('Grid')">Grid (All)</button>
                <button class="control-btn {% if current_mode == 'grid2a' %}active{% endif %}" data-mode="grid2a" onclick="sendControl('Grid2A')">Grid: {{ grid2a_label }}</button>
                <button class="control-btn {% if current_mode == 'grid2b' %}active{% endif %}" data-mode="grid2b" onclick="sendControl('Grid2B')">Grid: {{ grid2b_label }}</button>
                <button class="control-btn {% if current_mode == 'rotate' %}active{% endif %}" data-mode="rotate" onclick="sendControl('Rotate')">Rotate</button>
            </div>
        </div>

        <div class="panel">
            <div class="config-header" onclick="toggleConfig()">
                <h2>Camera Configuration</h2>
                <span class="toggle-icon" id="toggleIcon">&#9660;</span>
            </div>

            <div class="config-content" id="configContent">
                <form method="post" action="/update_cameras" onsubmit="return validateAndSubmit(event)">
                    <div class="camera-config">
                        {% for cam, url in cameras.items() %}
                        <div class="config-item">
                            <div class="fields">
                                <label>Camera Name</label>
                                <input type="text" name="name_{{ cam }}" value="{{ cam }}"
                                       placeholder="Camera Name" required
                                       pattern="[A-Za-z0-9_-]+" title="Letters, numbers, underscore and hyphen only">
                                <label style="margin-top:10px;">RTSP URL</label>
                                <input type="url" name="url_{{ cam }}" value="{{ url }}"
                                       placeholder="RTSP URL" required
                                       pattern="rtsp://.*" title="Must start with rtsp://">
                            </div>
                            <div class="row-actions">
                                <button type="button" class="btn-move" title="Move up" {% if loop.first %}disabled{% endif %} onclick="reorderCamera('{{ cam }}', 'up')">&#9650;</button>
                                <button type="button" class="btn-move" title="Move down" {% if loop.last %}disabled{% endif %} onclick="reorderCamera('{{ cam }}', 'down')">&#9660;</button>
                                <button type="button" class="btn-delete" onclick="deleteCamera('{{ cam }}')">Delete</button>
                            </div>
                        </div>
                        {% endfor %}

                        <div class="new-camera">
                            <h3>Add New Camera</h3>
                            <input type="text" name="new_name" placeholder="Camera Name (e.g., Cam7)"
                                   pattern="[A-Za-z0-9_-]+" title="Letters, numbers, underscore and hyphen only">
                            <input type="url" name="new_url" placeholder="RTSP URL (rtsp://...)"
                                   pattern="rtsp://.*" title="Must start with rtsp://">
                        </div>
                    </div>

                    <button type="submit" class="btn-update">Save Changes</button>
                </form>

                <p class="config-note">
                    Saving restarts camera connections. Deleting a camera takes effect immediately. RTSP URLs must start with rtsp://
                </p>
            </div>
        </div>
    </div>

    <div id="toast" class="toast" style="display: none;"></div>

    <script>
        // Toggle configuration panel
        function toggleConfig() {
            const content = document.getElementById('configContent');
            const header = document.querySelector('.config-header');
            const toggleIcon = document.getElementById('toggleIcon');

            content.classList.toggle('collapsed');
            header.classList.toggle('collapsed');
            toggleIcon.innerHTML = content.classList.contains('collapsed') ? '&#9658;' : '&#9660;';

            localStorage.setItem('configCollapsed', content.classList.contains('collapsed'));
        }

        window.addEventListener('load', function() {
            const collapsed = localStorage.getItem('configCollapsed') === 'true';
            if (collapsed) {
                document.getElementById('configContent').classList.add('collapsed');
                document.querySelector('.config-header').classList.add('collapsed');
                document.getElementById('toggleIcon').innerHTML = '&#9658;';
            }
        });

        // Send control commands
        function sendControl(action) {
            const camera = document.getElementById('cameraSelect').value;

            fetch('/control', {
                method: 'POST',
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                body: `action=${action}&camera=${camera}`
            }).then(response => {
                if (response.ok) {
                    updateStatus();
                    showToast(`Command sent: ${action}`);
                }
            }).catch(() => showToast('Error sending command', 'error'));
        }

        // Delete a single camera (kept outside the bulk edit form so it
        // can't be blocked by validation on other cameras' fields).
        function deleteCamera(name) {
            if (!confirm(`Delete camera "${name}"? This cannot be undone.`)) return;

            fetch('/delete_camera', {
                method: 'POST',
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                body: `name=${encodeURIComponent(name)}`
            }).then(response => {
                if (response.ok) {
                    window.location.reload();
                } else {
                    showToast('Failed to delete camera', 'error');
                }
            }).catch(() => showToast('Failed to delete camera', 'error'));
        }

        // Move a camera up/down in the list (affects grid position and
        // which pair shows in Grid2A/Grid2B).
        function reorderCamera(name, direction) {
            fetch('/reorder_camera', {
                method: 'POST',
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                body: `name=${encodeURIComponent(name)}&direction=${direction}`
            }).then(response => {
                if (response.ok) {
                    window.location.reload();
                } else {
                    showToast('Failed to reorder camera', 'error');
                }
            }).catch(() => showToast('Failed to reorder camera', 'error'));
        }

        // Validate form before submission
        function validateAndSubmit(event) {
            const nameInputs = document.querySelectorAll('input[name^="name_"]');
            const urlInputs = document.querySelectorAll('input[name^="url_"]');

            for (let i = 0; i < nameInputs.length; i++) {
                if (!nameInputs[i].value || !urlInputs[i].value) {
                    showToast('Please fill in all camera fields', 'error');
                    event.preventDefault();
                    return false;
                }
                if (!urlInputs[i].value.startsWith('rtsp://')) {
                    showToast('URLs must start with rtsp://', 'error');
                    event.preventDefault();
                    return false;
                }
            }

            const newName = document.querySelector('input[name="new_name"]').value;
            const newUrl = document.querySelector('input[name="new_url"]').value;

            if ((newName && !newUrl) || (!newName && newUrl)) {
                showToast('Both new camera name and URL must be filled', 'error');
                event.preventDefault();
                return false;
            }
            if (newUrl && !newUrl.startsWith('rtsp://')) {
                showToast('New camera URL must start with rtsp://', 'error');
                event.preventDefault();
                return false;
            }
            return true;
        }

        // Show toast notification
        function showToast(message, type = 'success') {
            const toast = document.getElementById('toast');
            toast.textContent = message;
            toast.style.borderColor = type === 'success' ? 'var(--green)' : 'var(--red)';
            toast.style.display = 'block';
            setTimeout(() => { toast.style.display = 'none'; }, 3000);
        }

        // Update timestamp
        function updateTimestamp() {
            document.getElementById('timestamp').textContent =
                'Last updated: ' + new Date().toLocaleString();
        }
        setInterval(updateTimestamp, 1000);
        updateTimestamp();

        // Auto-refresh status + active mode (matched via data-mode, not
        // fuzzy button-text matching, so every mode highlights correctly)
        function updateStatus() {
            fetch('/api/status')
                .then(response => response.json())
                .then(data => {
                    let statusHtml = '';
                    for (let [cam, status] of Object.entries(data.status)) {
                        const statusClass = status.split(' ')[0];
                        statusHtml += `<div class="status-item">
                            <span class="status-dot ${statusClass}"></span>
                            <span>${cam}: ${status}</span>
                        </div>`;
                    }
                    document.getElementById('statusBar').innerHTML = statusHtml;

                    document.querySelectorAll('.control-btn[data-mode]').forEach(btn => {
                        const mode = btn.getAttribute('data-mode');
                        if (mode === data.current_mode) {
                            btn.classList.add('active');
                        } else if (!mode.startsWith('_')) {
                            btn.classList.remove('active');
                        }
                    });
                })
                .catch(error => console.error('Status update error:', error));
        }

        setInterval(updateStatus, 5000);

        document.addEventListener('keydown', function(e) {
            if (e.key === 'c' && e.ctrlKey) {
                e.preventDefault();
                toggleConfig();
            }
        });
    </script>
</body>
</html>
'''

AUTH_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ 'Set Up Password' if setup else 'Sign In' }} - Camera System</title>
    <style>
        :root {
            --bg: #0a0e17;
            --panel: #121a2c;
            --panel-alt: #17203a;
            --border: #223052;
            --text: #eef2ff;
            --text-dim: #8a94b3;
            --cyan: #4fd1ff;
            --red: #ff5c72;
            --font: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: var(--font);
            background: var(--bg);
            background-image: radial-gradient(ellipse at 50% -10%, rgba(79, 209, 255, 0.08), transparent 60%);
            min-height: 100vh;
            color: var(--text);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .card {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 36px;
            width: 100%;
            max-width: 380px;
            box-shadow: 0 20px 50px rgba(0,0,0,0.4);
        }
        .card svg { display: block; margin: 0 auto 16px; width: 40px; height: 40px; }
        h1 { text-align: center; font-size: 1.3rem; font-weight: 600; margin-bottom: 6px; }
        p.sub { text-align: center; color: var(--text-dim); font-size: 0.9rem; margin-bottom: 24px; }
        label { display: block; font-size: 0.8rem; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
        input[type=password] {
            width: 100%;
            padding: 12px 14px;
            border: 1px solid var(--border);
            border-radius: 8px;
            background: var(--panel-alt);
            color: var(--text);
            font-size: 15px;
            outline: none;
            margin-bottom: 16px;
            font-family: var(--font);
        }
        input[type=password]:focus { border-color: var(--cyan); }
        button {
            width: 100%;
            padding: 13px;
            border: none;
            border-radius: 8px;
            background: var(--cyan);
            color: #071018;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            font-family: var(--font);
        }
        button:hover { filter: brightness(1.08); }
        .error { color: var(--red); font-size: 0.85rem; margin-bottom: 16px; text-align: center; }
    </style>
</head>
<body>
    <div class="card">
        <svg viewBox="0 0 24 24" fill="none" stroke="var(--cyan)" stroke-width="1.6">
            <rect x="2" y="6" width="15" height="12" rx="2"/>
            <path d="M17 10l5-3v10l-5-3" stroke-linejoin="round"/>
        </svg>
        <h1>{{ 'Set Up Password' if setup else 'Camera System' }}</h1>
        <p class="sub">{{ 'Choose a password to protect this page.' if setup else 'Sign in to view your cameras.' }}</p>
        {% if error %}<div class="error">{{ error }}</div>{% endif %}
        <form method="post">
            <label>{{ 'New Password' if setup else 'Password' }}</label>
            <input type="password" name="password" required autofocus minlength="4">
            {% if setup %}
            <label>Confirm Password</label>
            <input type="password" name="confirm_password" required minlength="4">
            {% endif %}
            <button type="submit">{{ 'Create Password' if setup else 'Sign In' }}</button>
        </form>
    </div>
</body>
</html>
'''

@app.route('/setup', methods=['GET', 'POST'])
def setup():
    if load_password_hash() is not None:
        return redirect(url_for('index'))

    error = None
    if request.method == 'POST':
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')
        if len(password) < 4:
            error = 'Password must be at least 4 characters.'
        elif password != confirm:
            error = 'Passwords do not match.'
        else:
            save_password_hash(generate_password_hash(password))
            session['logged_in'] = True
            logging.info("Initial password configured")
            return redirect(url_for('index'))

    return render_template_string(AUTH_TEMPLATE, setup=True, error=error)

@app.route('/login', methods=['GET', 'POST'])
def login():
    password_hash = load_password_hash()
    if password_hash is None:
        return redirect(url_for('setup'))

    error = None
    if request.method == 'POST':
        password = request.form.get('password', '')
        if check_password_hash(password_hash, password):
            session['logged_in'] = True
            return redirect(url_for('index'))
        error = 'Incorrect password.'

    return render_template_string(AUTH_TEMPLATE, setup=False, error=error)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))

def _grid_label(pair_index):
    names = dual_grid_cameras(pair_index)
    return " + ".join(names) if names else "N/A"

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE,
                                 cameras=CAMERAS,
                                 current_camera=current_camera,
                                 current_mode=current_mode,
                                 camera_status=camera_status,
                                 grid2a_label=_grid_label(0),
                                 grid2b_label=_grid_label(1))

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/control', methods=['POST'])
def control():
    global current_mode, current_camera, playing, rotate_index
    
    action = request.form['action']
    camera = request.form.get('camera', current_camera)
    
    logging.info(f"Web control: {action} - {camera}")
    
    if action == "Play":
        if camera in CAMERAS:
            current_camera = camera
            playing = True
            current_mode = "single"
    elif action == "Stop":
        playing = False
    elif action == "Grid":
        playing = True
        current_mode = "grid"
    elif action == "Grid2A":
        playing = True
        current_mode = "grid2a"
    elif action == "Grid2B":
        playing = True
        current_mode = "grid2b"
    elif action == "Rotate":
        playing = True
        current_mode = "rotate"
        rotate_index = 0
    
    return '', 204

@app.route('/api/status')
def api_status():
    return jsonify({
        'status': camera_status,
        'current_mode': current_mode,
        'current_camera': current_camera,
        'playing': playing
    })

@app.route('/update_cameras', methods=['POST'])
def update_cameras():
    global CAMERAS, frames, camera_status, current_camera
    
    new_cameras = {}
    
    # Update existing cameras
    for old_name in list(CAMERAS.keys()):
        name = request.form.get(f"name_{old_name}", old_name)
        url = request.form.get(f"url_{old_name}", CAMERAS[old_name])
        if name and url:
            new_cameras[name] = url
    
    # Add new camera
    new_name = request.form.get("new_name")
    new_url = request.form.get("new_url")
    if new_name and new_url:
        new_cameras[new_name] = new_url
    
    if new_cameras:
        # Stop every existing capture thread before swapping the config in -
        # otherwise threads for cameras that were renamed or removed here
        # would keep running (and keep their RTSP connections open) forever.
        stop_capture_threads()

        CAMERAS = new_cameras
        frames = {name: None for name in CAMERAS}
        camera_status = {name: "connecting" for name in CAMERAS}
        if current_camera not in CAMERAS:
            current_camera = next(iter(CAMERAS), None)

        # Save to file
        with open(CAMERA_CONFIG, 'w') as f:
            json.dump(CAMERAS, f, indent=2)

        # Restart capture threads
        start_capture_threads()

        logging.info(f"Updated cameras: {list(CAMERAS.keys())}")

    return '<meta http-equiv="refresh" content="0;url=/">'

@app.route('/delete_camera', methods=['POST'])
def delete_camera():
    """Remove a single camera and cleanly stop its capture thread."""
    global CAMERAS, frames, camera_status, current_camera

    name = request.form.get('name')
    if name and name in CAMERAS:
        stop_capture_threads([name])

        CAMERAS = {n: u for n, u in CAMERAS.items() if n != name}
        frames.pop(name, None)
        camera_status.pop(name, None)
        if current_camera == name:
            current_camera = next(iter(CAMERAS), None)

        with open(CAMERA_CONFIG, 'w') as f:
            json.dump(CAMERAS, f, indent=2)

        logging.info(f"Deleted camera: {name}")

    return '<meta http-equiv="refresh" content="0;url=/">'

@app.route('/reorder_camera', methods=['POST'])
def reorder_camera():
    """Move a camera up or down in the list. Position determines grid
    placement (3x2 grid order, and which pair Grid2A/Grid2B show), so this
    doesn't need to touch capture threads - just the ordering."""
    global CAMERAS

    name = request.form.get('name')
    direction = request.form.get('direction')

    items = list(CAMERAS.items())
    names = [n for n, _ in items]
    if name in names:
        i = names.index(name)
        j = i - 1 if direction == 'up' else i + 1 if direction == 'down' else None
        if j is not None and 0 <= j < len(items):
            items[i], items[j] = items[j], items[i]
            CAMERAS = dict(items)
            with open(CAMERA_CONFIG, 'w') as f:
                json.dump(CAMERAS, f, indent=2)
            logging.info(f"Reordered camera {name} ({direction})")

    return jsonify({'success': True})

def signal_handler(sig, frame):
    """Clean shutdown"""
    global system_running
    logging.info("Shutting down...")
    system_running = False
    time.sleep(2)
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    
    logging.info("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)