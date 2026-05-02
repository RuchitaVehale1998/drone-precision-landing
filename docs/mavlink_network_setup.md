SIMPLE-LANDING SYSTEM: STEREO DRONE DETECTION & 3D LOCALIZATION
===============================================================

## 1. OVERVIEW
This system detects a drone using computer vision (YOLO or motion/brightness detection), computes its 3D position (x, y, z) using stereo vision, and publishes this information via MAVLink for autonomous landing or tracking. It also logs all detections to a CSV file and displays real-time position on a web interface.


## 2. THEORY & FORMULAS

### 2.1 Stereo Vision for Depth
- **Stereo vision** uses two horizontally separated cameras to estimate depth (z) by comparing the horizontal displacement (disparity) of an object in the left and right images.
- **Disparity to Depth Formula:**
  
    depth = (baseline * focal_length) / disparity

  Where:
    - baseline: distance between the two cameras (meters)
    - focal_length: focal length of the camera (pixels)
    - disparity: pixel difference between the same point in left and right images

- **Rectification** aligns the two images so that corresponding points are on the same scanline.
- **Q Matrix** (from stereo calibration) is used to convert disparity to depth.

### 2.2 Drone Detection
- **YOLO (You Only Look Once):** Deep learning object detector, returns bounding boxes and class labels.
- **Motion/Brightness Detection:** Uses frame differencing and brightness thresholding to find moving/bright objects.

### 2.3 3D Localization
- **Pixel to Angle Conversion:**

    angle_x = atan2((x - cx), fx)
    angle_y = atan2((y - cy), fy)

  Where:
    - (x, y): pixel coordinates of detected target
    - (cx, cy): image center
    - (fx, fy): focal lengths in pixels (from FOV)

- **Angle to NED Offset:**

    east = tan(angle_x) * depth
    north = -tan(angle_y) * depth
    down = -depth

- **Target Offset (relative to drone):**

    offset_n = -north
    offset_e = -east
    offset_d = -down


## 3. CODE STRUCTURE & FLOW

### 3.1 Main Components
- **src/stereo_camera.py:** Handles stereo camera initialization, calibration, rectification, disparity, and depth map computation.
- **src/drone_detection.py:** Detects drone using YOLO or motion/brightness, returns bounding box and center pixel.
- **src/camera.py:** Integrates detection and stereo depth, manages frame capture, and logs detections to CSV.
- **src/image_processing.py:** Converts pixel coordinates to angles and 3D NED offsets using camera FOV and depth.
- **src/landing_target_server.py:** Publishes detected 3D position via MAVLink.
- **templates/index.html:** Web interface for live video, real-time position display, and controls.

### 3.2 Data Flow
1. **Frame Capture:**
   - Left/right images captured from stereo cameras.
2. **Stereo Processing:**
   - Images rectified, disparity map computed, depth map generated.
3. **Drone Detection:**
   - YOLO or motion/brightness detection finds drone, returns (x, y) pixel.
4. **Depth Extraction:**
   - Depth (z) at (x, y) is extracted from depth map.
5. **3D Position Calculation:**
   - Pixel, frame shape, FOV, and depth are used to compute angles and NED offsets.
6. **Logging:**
   - Each detection (timestamp, x, y, z) is logged to 'detections_log.csv'.
7. **Web Display:**
   - Bounding box and x, y, z are overlaid on video feed; real-time values shown in UI.
8. **MAVLink Publishing:**
   - 3D position sent to drone for landing/tracking.

### 3.3 Algorithms Used
- **Stereo SGBM (Semi-Global Block Matching):** For disparity computation.
- **WLS Filtering:** For disparity map refinement.
- **YOLOv8 (if enabled):** For robust drone detection.
- **Frame Differencing/Brightness:** For fallback detection.


## 4. USAGE INSTRUCTIONS

### 4.1 Calibration (One-Time)
1. **Capture Calibration Images:**
   ```bash
   python src/stereo_calibration.py --output-dir stereo_calibration --num-images 20
   ```
   - Follow on-screen instructions to capture checkerboard images.
2. **Run Calibration:**
   ```bash
   python src/stereo_calibration.py --output-dir stereo_calibration --calibrate-only
   ```
   - This generates 'stereo_calibration/stereo_calibration.json'.

### 4.2 Start the System
1. **Run the Main App (Stereo + YOLO):**
   ```bash
   python -m src.app server --stereo --stereo-calibration stereo_calibration/stereo_calibration.json --model path/to/yolov8.pt
   ```
   - Replace `path/to/yolov8.pt` with your YOLO model path.
   - For motion/brightness detection, omit `--model`.

2. **Open the Web Interface:**
   - Go to `http://localhost:5000` in your browser.
   - Switch between single/stereo mode as needed.
   - View real-time x, y, z in the UI and on the video feed.

3. **Check Detection Log:**
   - Open `detections_log.csv` in Excel or any text editor to see all detections.

### 4.3 File Outputs
- **detections_log.csv:** All detected drone positions (timestamp, x, y, z in meters).
- **Disparity/Depth Maps:** Saved via web UI button.


## 5. FILE DESCRIPTIONS
- **src/stereo_camera.py:** Stereo camera logic, calibration, depth computation.
- **src/drone_detection.py:** Drone detection (YOLO/motion/brightness), bounding box drawing.
- **src/camera.py:** Main camera logic, integrates detection, stereo, logging.
- **src/image_processing.py:** Pixel-to-angle and 3D position math.
- **src/landing_target_server.py:** Publishes 3D position to drone via MAVLink.
- **src/stereo_calibration.py:** Calibration utility.
- **templates/index.html:** Web UI.
- **detections_log.csv:** Detection log (auto-created).


## 6. TIPS & TROUBLESHOOTING
- Ensure both cameras are connected and accessible.
- Use OpenCV with contrib modules (`cv2.ximgproc`).
- For best results, use a well-lit environment and a good calibration.
- If detections are missing, check logs and adjust detection thresholds or retrain YOLO.


## 7. CONTACT
For further help, contact the system developer or refer to the code comments for detailed explanations. 