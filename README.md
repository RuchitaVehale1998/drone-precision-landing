# Drone Precision Landing System

An end-to-end computer vision system for autonomous drone precision landing. The project is split into two components that work together or independently.

---

## Components

### 1. `precision_landing/` — Real-Time Precision Landing

A **ground-based** vision system: a single camera (or a stereo pair) is placed on the landing pad looking **upward**. It detects the approaching drone in the frame, calculates where the drone is relative to the camera, and streams that offset to the autopilot so the drone can correct its path and land precisely on the pad.

Runs on a **Raspberry Pi** connected to the ground camera. A single camera is sufficient for full operation — stereo mode is optional and adds metric depth without GPS.

**Key features:**
- Ground-to-air detection: camera on the pad looks up and tracks the incoming drone
- Multiple detection modes: motion, brightness, YOLOv8, YOLOv8 + DeepSORT
- Single camera mode (uses autopilot altitude for depth) or stereo mode (computes depth from disparity)
- Camera calibration via a web UI (live video + checkerboard capture)
- Flask web interface for real-time monitoring (MJPEG stream, detection overlay, FPS)
- MAVLink `LANDING_TARGET` publisher — feeds angular offsets directly to the autopilot's precision-landing library at 10 Hz

**Hardware:** Raspberry Pi 4 · Raspberry Pi Camera v2 (×1 for mono, ×2 for stereo) · Cube Orange (ArduCopter ≥ 4.3)

---

### 2. `drone_tracking/` — Offline YOLOv8 + DeepSORT Tracking

Processes pre-recorded drone footage to detect and track drones frame-by-frame using a fine-tuned YOLOv8 model and a custom DeepSORT tracker implementation.

**Key features:**
- Custom YOLOv8 model trained on drone footage (`best_drone.pt`)
- Custom DeepSORT tracker with Kalman filter + cosine-distance appearance matching
- Outputs annotated video with bounding boxes, track IDs, and per-track statistics
- CLI interface — pass any video file as input

---

## Repository Structure

```
drone-precision-landing/
├── precision_landing/                  # Real-time landing system (Raspberry Pi)
│   ├── src/
│   │   ├── app.py                   # Flask app + CLI entry point
│   │   ├── camera.py                # Camera abstraction (Picamera2 / OpenCV)
│   │   ├── drone_detection.py       # Detection algorithms (motion / YOLO)
│   │   ├── image_processing.py      # Frame pre-processing helpers
│   │   ├── stereo_camera.py         # Stereo depth pipeline
│   │   ├── stereo_calibration.py    # Stereo calibration routine
│   │   ├── camera_calibration.py    # Mono calibration routine
│   │   └── landing_target_server.py # MAVLink LANDING_TARGET publisher
│   ├── templates/                   # Flask HTML templates
│   ├── calibration/                 # Saved calibration data (JSON)
│   ├── models/                      # YOLO model weights
│   ├── calibration/stereo/          # Stereo calibration images + result JSON
│   ├── calibration/mono/images/   # Checkerboard images for mono calibration
│   ├── debugging/                    # Camera diagnostics scripts
│   └── requirements.txt
│
└── drone_tracking/                  # Offline tracking pipeline
    ├── run_tracking.py              # CLI entry point
    ├── yolov8_deepsort_local.py     # YOLOv8 + DeepSORT integration
    ├── deepsort_tracker.py          # Custom DeepSORT implementation
    ├── best_drone.pt                # Fine-tuned YOLOv8 model weights
    └── requirements.txt
```

---

## Quick Start

### Real-Time Landing System

```bash
cd precision_landing
pip install -r requirements.txt

# Run with default motion detection
python -m src.app server

# Run with YOLOv8 drone detection
python -m src.app server --model models/yolov8n_drone.pt

# Run with stereo cameras
python -m src.app server --stereo --left-camera 0 --right-camera 1

# Camera calibration (web UI at http://localhost:8080/calibration)
python -m src.app calibrate --dims 7,5 --size 0.025
```

Open `http://<raspberry-pi-ip>:8080` to see the live camera feed and detection overlay.

### Offline Drone Tracking

```bash
cd drone_tracking
pip install -r requirements.txt

python run_tracking.py path/to/drone_footage.mp4
python run_tracking.py path/to/footage.mp4 --model models/best_drone.pt --output result.mp4
python run_tracking.py path/to/footage.mp4 --confidence 0.4 --no-display
```

---

## Detection Modes (`precision_landing`)

| Mode | Flag | Description |
|---|---|---|
| Motion + brightness | `--detection-mode motion` | Detects bright moving objects (default, no ML) |
| Motion center | `--detection-mode motion-center` | Uses center of largest motion region |
| Brightness only | `--detection-mode brightness` | No temporal diff, brightness threshold only |
| YOLOv8 | `--detection-mode yolo` or `--model <path>` | Neural network detection |
| YOLOv8 + DeepSORT | `--detection-mode yolov8_deepsort` | Neural detection + multi-object tracking |

---

## Network / MAVLink Setup

The system sends `LANDING_TARGET` MAVLink messages over UDP. A typical three-node setup:

```
Raspberry Pi (192.168.0.252) ──UDP 14540──> GCS / MAVProxy (192.168.0.253) ──UDP 14555──> Cube Orange (192.168.0.2)
```

See [`docs/mavlink_network_setup.md`](docs/mavlink_network_setup.md) for the full wiring diagram and MAVProxy configuration.

**ArduCopter parameters required:**

| Parameter | Value |
|---|---|
| `PLND_ENABLED` | 1 |
| `PLND_EST_TYPE` | 2 (vision angles + distance) |
| `PLND_BUS` | 0 (MAVLink over network) |

---

## Dependencies

- Python 3.10+
- OpenCV (`opencv-python`, `opencv-contrib-python`)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Flask
- NumPy
- `picamera2` (Raspberry Pi only)
- `pymavlink` (for MAVLink publishing)
