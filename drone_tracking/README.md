# Drone Tracking — YOLOv8 + DeepSORT

Offline drone detection and tracking pipeline. Processes pre-recorded video using a fine-tuned YOLOv8 model and a custom DeepSORT tracker to detect, identify, and follow individual drones frame-by-frame.

## Quick Start

```bash
pip install -r requirements.txt

# Track drones in a video (model auto-detected from models/)
python run_tracking.py path/to/footage.mp4

# Specify model and output path
python run_tracking.py footage.mp4 --model models/best_drone.pt --output result.mp4

# Adjust confidence threshold, disable live preview
python run_tracking.py footage.mp4 --confidence 0.4 --no-display
```

## Components

| File | Purpose |
|---|---|
| `run_tracking.py` | CLI entry point |
| `yolov8_deepsort_local.py` | YOLOv8 + DeepSORT integration |
| `deepsort_tracker.py` | Custom DeepSORT: Kalman filter + Hungarian algorithm + CNN appearance extractor |
| `models/best_drone.pt` | Fine-tuned YOLOv8n model weights |
| `models/best_drone_retrain.pt` | Retrained variant (higher accuracy) |

## How It Works

1. **YOLOv8 detection** — Each frame is passed through a fine-tuned YOLOv8 model that returns bounding boxes and confidence scores for detected drones.
2. **Appearance feature extraction** — A lightweight 4-layer CNN crops each detection and produces a 128-d L2-normalised embedding.
3. **Kalman filter prediction** — For each existing track, a constant-velocity Kalman filter predicts where the drone should be in the current frame.
4. **Hungarian algorithm assignment** — A cost matrix (IoU + cosine distance) is built between all detections and all tracks; the Hungarian algorithm finds the globally optimal matching.
5. **Track lifecycle** — New detections start as *tentative* and are promoted to *confirmed* after 3 consecutive matches. Tracks unmatched for 30 frames are deleted.

## Requirements

- Python 3.10+
- PyTorch (CPU or GPU)
- See `requirements.txt` for full list
