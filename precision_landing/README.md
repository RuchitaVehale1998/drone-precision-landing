# simple-landing — Real-Time Precision Landing System

A ground-based vision system for autonomous drone precision landing. A **single camera** is placed on the landing pad looking **upward**. It detects the approaching drone, calculates its angular offset from the pad centre, and streams that data to the autopilot via MAVLink — guiding the drone to land accurately on the pad.

A stereo camera pair is optionally supported for metric depth without relying on the autopilot's altitude estimate.

---

## How It Works

1. **Ground camera** — Raspberry Pi Camera v2 sits on the landing pad, lens pointing up. It captures the drone as it descends.
2. **Target detection** — A pluggable detection pipeline locates the drone in the frame: motion analysis, brightness thresholding, YOLOv8, or YOLOv8 + DeepSORT tracking.
3. **Angle calculation** — The drone's pixel position is converted to angular offsets (horizontal and vertical) from the camera's optical axis using the camera's field of view and calibrated intrinsics.
4. **NED offset** — Angular offsets + altitude (from autopilot or stereo depth) are converted to North/East/Down metre offsets in the `MAV_FRAME_LOCAL_OFFSET_NED` coordinate frame.
5. **MAVLink publishing** — `LandingTargetServer` sends `LANDING_TARGET` messages over UDP at 10 Hz. ArduCopter's precision-landing library uses these to steer the drone onto the pad.
6. **Web UI** — Flask serves a live MJPEG stream with detection overlay, FPS counter, and a camera calibration page at `http://<pi-ip>:8080`.

---

## Requirements

- Raspberry Pi 4 (or equivalent) — mounted at the landing pad, not on the drone
- Raspberry Pi Camera v2 pointing upward (×1 for mono, ×2 for stereo)
- Cube Orange flight controller running ArduCopter ≥ 4.3
- Python 3.10+

```bash
pip install -r requirements.txt
```

---

## Usage

### Run the server

```bash
# Default: motion + brightness detection
python -m src.app server

# YOLOv8 detection with a custom model
python -m src.app server --model models/yolov8n_drone.pt

# Stereo depth mode
python -m src.app server --stereo --left-camera 0 --right-camera 1 \
    --stereo-calibration calibration/stereo/stereo_calibration.json

# Fixed altitude for bench testing (skips MAVLink altitude updates)
python -m src.app server --alt 5.0

# Reduce CPU: disable HTTP server, run MAVLink-only
python -m src.app server --no-http
```

Open `http://<pi-ip>:8080` in a browser to see the live feed.

### Detection modes

| Flag | Behaviour |
|---|---|
| `--detection-mode motion` | Bright + moving regions (default, no GPU needed) |
| `--detection-mode brightness` | Brightness threshold only, no frame diff |
| `--detection-mode motion-center` | Center of largest motion blob |
| `--detection-mode yolo` | YOLOv8 inference (requires `--model`) |
| `--detection-mode yolov8_deepsort` | YOLOv8 + DeepSORT multi-object tracking |

### Camera calibration

Calibration corrects lens distortion and gives accurate FOV for the angle calculations sent to ArduCopter.

```bash
# Interactive web UI: navigate to http://<pi-ip>:8080/calibration
# Click "Capture" while pointing at a checkerboard, then "Finish Calibration"

# Or run auto-capture from the command line (20 images, 1 s apart)
python -m src.app calibrate --dims 7,5 --size 0.025 --auto 20
```

Calibration data is saved to `calibration/data.json` and loaded automatically on the next server start.

---

## Project Structure

```
precision_landing/
├── src/
│   ├── app.py                   # Flask app + CLI entry point (server / calibrate)
│   ├── camera.py                # Camera abstraction: Picamera2 → OpenCV fallback
│   ├── drone_detection.py       # Motion, brightness, and YOLO detection algorithms
│   ├── image_processing.py      # Frame pre-processing utilities
│   ├── stereo_camera.py         # Stereo capture, rectification, disparity, depth
│   ├── stereo_calibration.py    # Stereo calibration routine
│   ├── camera_calibration.py    # Mono checkerboard calibration
│   └── landing_target_server.py # MAVLink LANDING_TARGET publisher
├── templates/
│   ├── index.html               # Live video feed + detection data
│   └── calibration.html         # Calibration capture UI
├── calibration/
│   └── data.json                # Saved camera matrix + distortion coefficients
├── calibration/stereo/
│   ├── stereo_calibration.json  # Stereo rectification maps
│   └── images/                  # Left/right calibration image pairs
├── calibration/mono/images/   # Captured checkerboard images for mono calibration
├── models/
│   └── yolov8n_drone.pt         # Fine-tuned YOLOv8 model for drone detection
├── debugging/                    # Camera diagnostics and encoding tests
├── requirements.txt
└── pyproject.toml
```

---

## MAVLink Network Setup

```
Raspberry Pi          GCS / MAVProxy         Cube Orange FC
192.168.0.252   ──UDP 14540──>  192.168.0.253  ──UDP 14555──>  192.168.0.2
                 (landing target stream)       (forwarded to FC)
```

**Required ArduCopter parameters:**

| Parameter | Value | Notes |
|---|---|---|
| `PLND_ENABLED` | 1 | Enable precision landing |
| `PLND_EST_TYPE` | 2 | Vision angles + distance |
| `PLND_BUS` | 0 | MAVLink over network |

See [`docs/mavlink_network_setup.md`](docs/mavlink_network_setup.md) for the full MAVProxy command and parameter table.

---

## CLI Reference

```
python -m src.app server [options]

  --detection-mode {motion,motion-center,brightness,yolo,yolov8_deepsort}
  --model PATH          Path to YOLO .pt model file
  --stereo              Enable stereo camera mode
  --left-camera INT     Camera ID for left camera (default: 0)
  --right-camera INT    Camera ID for right camera (default: 1)
  --stereo-calibration PATH  Path to stereo calibration JSON
  --alt FLOAT           Fixed altitude in metres (for testing)
  --hz FLOAT            MAVLink publish rate in Hz (default: 10)
  --mav_id INT          MAVLink target_num (default: 0)
  --connection STRING   MAVLink connection (default: udp:0.0.0.0:14550)
  --no-http             Disable Flask web UI (MAVLink-only mode)

python -m src.app calibrate --dims COLS,ROWS --size METRES [--auto N] [--interval S]
```
