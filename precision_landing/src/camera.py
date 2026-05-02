import cv2
import time
import threading
import numpy as np
import os
import logging # Import the logging module
import datetime
import csv

# Try to import picamera2, if available
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False

# Import the drone detection functions
from .drone_detection import process_frame_for_drone, process_frame_for_drone_yolo

# Import stereo camera functionality
try:
    from .stereo_camera import StereoCamera
    STEREO_AVAILABLE = True
except ImportError:
    STEREO_AVAILABLE = False
    StereoCamera = None

def validate_frame(frame, logger, context=""):
    """Validate frame and log detailed information for debugging"""
    if frame is None:
        logger.error(f"{context}: Frame is None")
        return False
    
    logger.debug(f"{context}: Frame validation - Shape: {frame.shape}, Dtype: {frame.dtype}, Size: {frame.size}")
    
    if len(frame.shape) not in [2, 3]:
        logger.error(f"{context}: Invalid frame dimensions - Shape: {frame.shape}")
        return False
    
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        logger.error(f"{context}: Invalid frame size - {width}x{height}")
        return False
    
    # Check for extremely large dimensions that could cause encoding issues
    if height > 65000 or width > 65000:
        logger.error(f"{context}: Frame too large for processing - {width}x{height} (limit ~65500)")
        return False
    
    # Check for suspicious dimensions
    if height > 10000 or width > 10000:
        logger.warning(f"{context}: Very large frame detected - {width}x{height}")
    
    # Check data integrity
    try:
        min_val, max_val = frame.min(), frame.max()
        if frame.dtype == np.uint8 and (min_val < 0 or max_val > 255):
            logger.warning(f"{context}: Values outside uint8 range - min: {min_val}, max: {max_val}")
        
        # Check for all-zero frames
        if min_val == max_val == 0:
            logger.warning(f"{context}: All-zero frame detected")
            
    except Exception as e:
        logger.error(f"{context}: Could not validate frame values: {e}")
        return False
    
    return True

class Camera:
    # Accept detection_mode and yolo_model in constructor
    def __init__(self, detection_mode='motion', yolo_model=None, enable_http=True, 
                 use_stereo=False, left_camera_id=0, right_camera_id=1, 
                 stereo_calibration_file=None):
        """
        Initializes the camera system, trying Picamera2 first, then OpenCV.

        Args:
            detection_mode (str): The mode for drone detection ('motion', 'brightness', 'yolo').
            yolo_model (YOLO or None): The loaded YOLO model for drone detection. If provided, enables YOLO mode.
            enable_http (bool): Whether HTTP server is enabled (affects JPEG encoding).
            use_stereo (bool): Whether to use stereo camera setup for depth calculation.
            left_camera_id (int): Camera ID for left camera in stereo setup.
            right_camera_id (int): Camera ID for right camera in stereo setup.
            stereo_calibration_file (str): Path to stereo calibration file.
        """
        self.logger = logging.getLogger(__name__) # Initialize logger for this module
        self.video_frame = None # This will store the *processed* frame
        self.lock = threading.Lock()
        self.cv2_camera = None
        self.picamera2 = None
        self.capture_thread = None
        self.is_running = False
        self.prev_gray = None # For motion detection
        self.detected_target_coords = None # Store detected (x, y)
        self.detection_mode = detection_mode # Store the mode
        self.yolo_model = yolo_model # Store the YOLO model
        self.enable_http = enable_http # Whether to enable JPEG encoding
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0 # Current frame processing speed
        
        # Stereo camera support
        self.use_stereo = use_stereo
        self.stereo_camera = None
        self.depth_map = None
        self.left_camera_id = left_camera_id
        self.right_camera_id = right_camera_id
        self.stereo_calibration_file = stereo_calibration_file
        
        # Initialize camera system
        if self.use_stereo and STEREO_AVAILABLE:
            self._initialize_stereo_camera()
        else:
            self.cam_type = self._initialize_camera()
            
        if self.cam_type or (self.use_stereo and self.stereo_camera):
            if self.use_stereo:
                self.logger.info("Stereo camera system initialized")
            else:
                self.logger.info("Camera initialized using: %s", self.cam_type)
            self.logger.info("Detection mode set to: %s", self.detection_mode) # Log the mode
        else:
            self.logger.error("Camera initialization failed.")

    def _fix_malformed_frame(self, frame):
        """
        Fix malformed frame dimensions caused by Raspberry Pi camera driver bugs.
        
        Common issue: Frame comes as (1, total_pixels) instead of (height, width, channels)
        """
        if frame is None:
            return frame
        
        original_shape = frame.shape
        total_pixels = frame.size
        
        # Check for malformed single-row frame (height=1, width=huge)
        if len(frame.shape) == 2 and frame.shape[0] == 1:
            width = frame.shape[1]
            self.logger.warning(f"Detected malformed frame: {original_shape}, attempting to reshape")
            
            # Common camera resolutions and their pixel counts
            common_resolutions = [
                (640, 480, 3),    # VGA color: 921600 pixels
                (640, 480, 1),    # VGA grayscale: 307200 pixels
                (1280, 720, 3),   # HD color: 2764800 pixels
                (1280, 720, 1),   # HD grayscale: 921600 pixels
                (1920, 1080, 3),  # Full HD color: 6220800 pixels
                (1920, 1080, 1),  # Full HD grayscale: 2073600 pixels
            ]
            
            # Try to match the total pixel count to a known resolution
            for h, w, c in common_resolutions:
                expected_pixels = h * w * c
                if total_pixels == expected_pixels:
                    try:
                        if c == 3:
                            # Color frame
                            reshaped_frame = frame.reshape(h, w, c)
                        else:
                            # Grayscale frame
                            reshaped_frame = frame.reshape(h, w)
                        
                        self.logger.info(f"Successfully reshaped frame from {original_shape} to {reshaped_frame.shape}")
                        return reshaped_frame
                    except Exception as e:
                        self.logger.warning(f"Failed to reshape to {h}x{w}x{c}: {e}")
                        continue
            
            # If no standard resolution matches, try to infer from common ratios
            # Assume it's a grayscale frame first (most common for single-channel malformed frames)
            if total_pixels % (640 * 480) == 0:
                # Might be multiple 640x480 frames or grayscale
                try:
                    reshaped_frame = frame.reshape(480, 640 * (total_pixels // (640 * 480)))
                    if reshaped_frame.shape[1] <= 65000:  # Check if width is reasonable
                        self.logger.info(f"Reshaped malformed frame from {original_shape} to {reshaped_frame.shape}")
                        return reshaped_frame
                except:
                    pass
            
            # Try 640x480 grayscale if pixel count matches
            if total_pixels == 640 * 480:
                try:
                    reshaped_frame = frame.reshape(480, 640)
                    self.logger.info(f"Reshaped malformed frame from {original_shape} to {reshaped_frame.shape} (640x480 grayscale)")
                    return reshaped_frame
                except Exception as e:
                    self.logger.warning(f"Failed to reshape to 640x480 grayscale: {e}")
            
            self.logger.error(f"Could not fix malformed frame with {total_pixels} pixels")
        
        return frame

    def _initialize_camera(self):
        """Initializes the camera. Tries picamera2 first, then OpenCV."""
        if PICAMERA2_AVAILABLE:
            try:
                self.logger.info("Trying to initialize Picamera2...")
                self.picamera2 = Picamera2()
                # Configure Picamera2 if needed (e.g., resolution)
                # Request BGR format directly if possible, otherwise convert later
                config = self.picamera2.create_video_configuration(main={"size": (640, 480), "format": "BGR888"})
                self.picamera2.configure(config)
                self.picamera2.start()
                time.sleep(2) # Allow camera to warm up
                self.logger.info("Picamera2 initialized successfully.")
                return "picamera2"
            except Exception as e:
                # Use logger.exception to include traceback info
                self.logger.exception("Picamera2 initialization failed: %s", e)
                self.picamera2 = None # Ensure it's None if failed

        # Fallback to OpenCV camera
        for index in range(3):
            self.logger.info("Trying OpenCV camera index %d", index)
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                # Set desired properties (optional)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.logger.info("OpenCV camera found at index %d", index)
                self.cv2_camera = cap
                return "opencv"
            cap.release()

        self.logger.error("Could not open any camera.")
        return None
    
    def _initialize_stereo_camera(self):
        """Initialize stereo camera system."""
        if not STEREO_AVAILABLE:
            self.logger.error("Stereo camera functionality not available")
            return False
            
        try:
            self.logger.info(f"Initializing stereo camera system (left: {self.left_camera_id}, right: {self.right_camera_id})")
            self.stereo_camera = StereoCamera(
                left_camera_id=self.left_camera_id,
                right_camera_id=self.right_camera_id
            )
            
            # Load calibration if file provided
            if self.stereo_calibration_file and os.path.exists(self.stereo_calibration_file):
                if self.stereo_camera.load_calibration(self.stereo_calibration_file):
                    self.logger.info(f"Stereo calibration loaded from {self.stereo_calibration_file}")
                else:
                    self.logger.warning("Failed to load stereo calibration, depth accuracy will be reduced")
            else:
                self.logger.warning("No stereo calibration file provided, depth accuracy will be reduced")
            
            self.cam_type = "stereo"
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize stereo camera: {e}")
            self.stereo_camera = None
            return False

    def _capture_frames(self):
        """Continuously capture frames, process them, and update state."""
        # Add CSV logging setup
        log_file_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'detections_log.csv')
        log_file_initialized = False
        while self.is_running:
            frame_start_time = time.time()
            raw_frame = None
            success = False
            try:
                # --- 1. Capture Raw Frame ---
                if self.use_stereo and self.stereo_camera:
                    # Process stereo frames
                    stereo_result = self.stereo_camera.process_stereo_frame()
                    if stereo_result['success']:
                        raw_frame = stereo_result['left_frame']  # Use left frame for detection
                        success = True
                        
                        # Store depth map for later use
                        with self.lock:
                            self.depth_map = stereo_result['depth_map']
                    else:
                        self.logger.warning("Failed to process stereo frames.")
                        time.sleep(0.5)
                        continue
                        
                elif self.picamera2:
                    # capture_array often returns BGR if configured, check format if issues arise
                    raw_frame = self.picamera2.capture_array()
                    success = True
                elif self.cv2_camera and self.cv2_camera.isOpened():
                    success, raw_frame = self.cv2_camera.read() # OpenCV reads in BGR

                if not success or raw_frame is None:
                    self.logger.warning("Failed to grab raw frame.")
                    time.sleep(0.5) # Wait a bit before retrying
                    continue

                # Fix malformed frame dimensions (common Raspberry Pi camera driver bug)
                if not self.use_stereo:  # Only apply fix for single camera
                    raw_frame = self._fix_malformed_frame(raw_frame)
                
                # Validate the raw frame before processing
                if not validate_frame(raw_frame, self.logger, "Raw frame"):
                    self.logger.error("Invalid raw frame, skipping processing")
                    time.sleep(0.5)
                    continue

                # --- 2. Process Frame for Drone ---
                # Choose processing function based on whether YOLO model is available
                if self.yolo_model is not None:
                    processed_frame, target_coords, current_gray = process_frame_for_drone_yolo(
                        raw_frame, self.yolo_model, self.prev_gray
                    )
                else:
                    # Pass the detection mode to the processing function
                    processed_frame, target_coords, current_gray = process_frame_for_drone(
                        raw_frame, self.prev_gray, self.detection_mode
                    )

                # Validate the processed frame
                if processed_frame is not None and not validate_frame(processed_frame, self.logger, "Processed frame"):
                    self.logger.error("Invalid processed frame, using previous frame")
                    processed_frame = None

                # --- 3. Update FPS calculation ---
                self.fps_counter += 1
                current_time = time.time()
                time_elapsed = current_time - self.fps_start_time
                
                if time_elapsed >= 1.0:  # Update FPS every second
                    fps = self.fps_counter / time_elapsed
                    with self.lock:
                        self.current_fps = fps
                    self.logger.info(f"Frame processing speed: {fps:.2f} FPS")
                    self.fps_counter = 0
                    self.fps_start_time = current_time

                # --- 4. Update State (Thread-Safe) ---
                with self.lock:
                    if processed_frame is not None:
                        self.video_frame = processed_frame # Store the frame with drawings
                    self.detected_target_coords = target_coords # Store coordinates
                    # Only update prev_gray if needed by the mode (or always update for simplicity)
                    self.prev_gray = current_gray # Update prev_gray for next iteration
                # --- CSV Logging ---
                # Only log if detection is made and depth is available
                if target_coords is not None:
                    depth = self.get_depth_at_target()
                    if depth is not None:
                        timestamp = datetime.datetime.now().isoformat()
                        x, y = target_coords
                        # Initialize CSV header if not already done
                        if not log_file_initialized and not os.path.exists(log_file_path):
                            with open(log_file_path, 'w', newline='') as csvfile:
                                writer = csv.writer(csvfile)
                                writer.writerow(['timestamp', 'pixel_x', 'pixel_y', 'depth_m'])
                            log_file_initialized = True
                        # Append detection row
                        with open(log_file_path, 'a', newline='') as csvfile:
                            writer = csv.writer(csvfile)
                            writer.writerow([timestamp, x, y, depth])

            except Exception as e:
                # Use logger.exception to include traceback info
                self.logger.exception("Error during frame capture/processing: %s", e)
                # Reset prev_gray on error to avoid issues on next frame?
                with self.lock:
                    self.prev_gray = None
                time.sleep(1) # Wait longer after an exception

            # Optional: Control frame rate if needed (processing time might already limit it)
            # time.sleep(1/30) # Example for ~30 fps

        self.logger.info("Capture thread stopped.")


    def start_capture(self):
        """Starts the background frame capture thread."""
        if not self.cam_type:
            self.logger.warning("Cannot start capture: Camera not initialized.")
            return
        if self.is_running:
            self.logger.warning("Capture already running.")
            return

        self.logger.info("Starting capture thread...")
        # Reset state variables before starting
        with self.lock:
            self.prev_gray = None
            self.detected_target_coords = None
            self.video_frame = None # Clear last frame
            self.current_fps = 0.0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.is_running = True
        self.capture_thread = threading.Thread(target=self._capture_frames)
        self.capture_thread.daemon = True
        self.capture_thread.start()

    def stop_capture(self):
        """Stops the background frame capture thread."""
        if not self.is_running:
            return # Already stopped or never started
        self.logger.info("Stopping capture thread...")
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2) # Wait for thread to finish
        # Check if thread is still alive after timeout
        if self.capture_thread and self.capture_thread.is_alive():
             self.logger.warning("Capture thread did not stop gracefully after 2 seconds.")
        else:
             self.logger.info("Capture thread stopped successfully.")


    def get_frame_bytes(self):
        """Gets the latest *processed* frame, encodes it as JPEG, and returns the bytes."""
        # Skip JPEG encoding if HTTP server is disabled
        if not self.enable_http:
            self.logger.debug("HTTP disabled, skipping JPEG encoding")
            return None
            
        frame_to_encode = None
        with self.lock:
            if self.video_frame is not None:
                frame_to_encode = self.video_frame.copy()

        if frame_to_encode is None:
            # Create a simple black placeholder image if no frame is available
            placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder_img, "No Signal / Initializing...", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, buffer = cv2.imencode(".jpg", placeholder_img)
        else:
            # Validate frame before encoding
            if not validate_frame(frame_to_encode, self.logger, "Frame to encode"):
                self.logger.error("Invalid frame for encoding, using placeholder")
                placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder_img, "Frame Error", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                ret, buffer = cv2.imencode(".jpg", placeholder_img)
            else:
                # Log frame info before encoding
                height, width = frame_to_encode.shape[:2]
                self.logger.debug(f"Encoding frame: {width}x{height}, dtype: {frame_to_encode.dtype}")
                
                try:
                    # Encode the processed frame (already has drawings) as JPEG
                    ret, buffer = cv2.imencode(".jpg", frame_to_encode)
                    
                    if ret:
                        self.logger.debug(f"Frame encoding successful, buffer size: {len(buffer)} bytes")
                    else:
                        self.logger.error(f"Frame encoding failed (ret=False) for {width}x{height} frame")
                        
                except Exception as e:
                    self.logger.exception(f"Exception during frame encoding: {e}")
                    ret = False
                    buffer = None

        if not ret:
            self.logger.error("Failed to encode frame.")
            return None # Return None or empty bytes on encoding failure

        return buffer.tobytes()

    def get_detected_target(self):
        """Returns the latest detected target coordinates (thread-safe)."""
        with self.lock:
            return self.detected_target_coords # Returns (x, y) or None
    
    def get_fps(self):
        """Returns the current frame processing speed in FPS (thread-safe)."""
        with self.lock:
            return self.current_fps
    
    def get_depth_map(self):
        """Returns the latest depth map (thread-safe)."""
        with self.lock:
            return self.depth_map.copy() if self.depth_map is not None else None
    
    def get_depth_at_target(self):
        """Returns the depth value at the detected target location."""
        with self.lock:
            if self.detected_target_coords is None or self.depth_map is None:
                return None
                
            x, y = self.detected_target_coords
            if self.stereo_camera:
                return self.stereo_camera.get_depth_at_point(x, y)
            else:
                # Fallback for non-stereo cameras
                height, width = self.depth_map.shape
                if 0 <= x < width and 0 <= y < height:
                    depth = self.depth_map[y, x]
                    return float(depth) if depth > 0 else None
                return None
    
    def get_stereo_frames(self):
        """Returns the latest stereo frames and depth data."""
        if not self.use_stereo or not self.stereo_camera:
            return None
            
        return self.stereo_camera.get_latest_frames()
    
    def is_stereo_enabled(self):
        """Returns True if stereo camera system is enabled and working."""
        return self.use_stereo and self.stereo_camera is not None
    
    def get_left_frame_bytes(self):
        """Gets the latest left stereo frame and returns it as JPEG bytes."""
        if not self.enable_http:
            return None
            
        if not self.use_stereo or not self.stereo_camera:
            return None
            
        stereo_frames = self.stereo_camera.get_latest_frames()
        if not stereo_frames or stereo_frames['left_frame'] is None:
            return None
            
        frame = stereo_frames['left_frame']
        if not validate_frame(frame, self.logger, "Left stereo frame"):
            return None
            
        try:
            ret, buffer = cv2.imencode(".jpg", frame)
            if ret:
                return buffer.tobytes()
        except Exception as e:
            self.logger.error(f"Failed to encode left frame: {e}")
        return None
    
    def get_right_frame_bytes(self):
        """Gets the latest right stereo frame and returns it as JPEG bytes."""
        if not self.enable_http:
            return None
            
        if not self.use_stereo or not self.stereo_camera:
            return None
            
        stereo_frames = self.stereo_camera.get_latest_frames()
        if not stereo_frames or stereo_frames['right_frame'] is None:
            return None
            
        frame = stereo_frames['right_frame']
        if not validate_frame(frame, self.logger, "Right stereo frame"):
            return None
            
        try:
            ret, buffer = cv2.imencode(".jpg", frame)
            if ret:
                return buffer.tobytes()
        except Exception as e:
            self.logger.error(f"Failed to encode right frame: {e}")
        return None
    
    def get_disparity_frame_bytes(self):
        """Gets the latest disparity map and returns it as JPEG bytes."""
        if not self.enable_http:
            return None
            
        if not self.use_stereo or not self.stereo_camera:
            return None
            
        stereo_frames = self.stereo_camera.get_latest_frames()
        if not stereo_frames or stereo_frames['disparity_map'] is None:
            return None
            
        disparity = stereo_frames['disparity_map']
        
        try:
            # Normalize disparity to 0-255 range for visualization
            if disparity.max() > 0:
                normalized_disparity = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            else:
                normalized_disparity = np.zeros_like(disparity, dtype=np.uint8)
            
            # Apply color map for better visualization
            colored_disparity = cv2.applyColorMap(normalized_disparity, cv2.COLORMAP_JET)
            
            ret, buffer = cv2.imencode(".jpg", colored_disparity)
            if ret:
                return buffer.tobytes()
        except Exception as e:
            self.logger.error(f"Failed to encode disparity frame: {e}")
        return None
    
    def get_depth_frame_bytes(self):
        """Gets the latest depth map and returns it as JPEG bytes."""
        if not self.enable_http:
            return None
            
        if not self.use_stereo or not self.stereo_camera:
            return None
            
        stereo_frames = self.stereo_camera.get_latest_frames()
        if not stereo_frames or stereo_frames['depth_map'] is None:
            return None
            
        depth_map = stereo_frames['depth_map']
        
        try:
            # Create a visualization of the depth map
            # Clip extreme values and normalize
            depth_vis = depth_map.copy()
            
            # Remove invalid depth values (typically 0 or very large numbers)
            valid_mask = (depth_vis > 0) & (depth_vis < 10000)  # Assume max reasonable depth is 10m
            
            if np.any(valid_mask):
                # Normalize valid depth values to 0-255 range
                min_depth = np.min(depth_vis[valid_mask])
                max_depth = np.max(depth_vis[valid_mask])
                
                if max_depth > min_depth:
                    # Invert depth for visualization (closer = brighter)
                    depth_normalized = 255 - ((depth_vis - min_depth) / (max_depth - min_depth) * 255)
                    depth_normalized[~valid_mask] = 0  # Set invalid pixels to black
                else:
                    depth_normalized = np.zeros_like(depth_vis)
            else:
                depth_normalized = np.zeros_like(depth_vis)
            
            depth_normalized = depth_normalized.astype(np.uint8)
            
            # Apply color map for better visualization
            colored_depth = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_PLASMA)
            
            ret, buffer = cv2.imencode(".jpg", colored_depth)
            if ret:
                return buffer.tobytes()
        except Exception as e:
            self.logger.error(f"Failed to encode depth frame: {e}")
        return None

    def release(self):
        """Releases the camera resources."""
        self.stop_capture() # Ensure capture thread is stopped first

        self.logger.info("Releasing camera resources...")
        if self.cv2_camera:
            self.cv2_camera.release()
            self.logger.info("OpenCV camera released.")
        if self.picamera2:
            try:
                # Check if picamera2 was actually started before stopping
                # Use hasattr for safety, although picamera2 usually has 'started'
                if hasattr(self.picamera2, 'started') and self.picamera2.started:
                    self.picamera2.stop()
                self.picamera2.close()
                self.logger.info("Picamera2 closed.")
            except Exception as e:
                # Use logger.exception to include traceback info
                self.logger.exception("Error closing Picamera2: %s", e)
        self.logger.info("Camera resources released.")

    def save_disparity_and_depth(self):
        """Save the latest disparity and depth maps as images and raw files with timestamped filenames."""
        if not self.use_stereo or not self.stereo_camera:
            self.logger.warning("Stereo camera not enabled; cannot save disparity/depth maps.")
            return False
        import os
        import cv2
        import numpy as np
        # Get latest frames
        frames = self.stereo_camera.get_latest_frames()
        disparity = frames.get('disparity_map')
        depth = frames.get('depth_map')
        if disparity is None or depth is None:
            self.logger.warning("No disparity or depth map available to save.")
            return False
        # Create directories if not exist
        disparity_dir = os.path.join(os.path.dirname(__file__), 'disparity')
        depth_dir = os.path.join(os.path.dirname(__file__), 'depth_map')
        os.makedirs(disparity_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        # Timestamp for filenames
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        # Save disparity as image
        disp_img = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        disp_img_color = cv2.applyColorMap(disp_img, cv2.COLORMAP_JET)
        disp_img_path = os.path.join(disparity_dir, f'disparity_{timestamp}.png')
        cv2.imwrite(disp_img_path, disp_img_color)
        # Save disparity as raw npy
        disp_npy_path = os.path.join(disparity_dir, f'disparity_{timestamp}.npy')
        np.save(disp_npy_path, disparity)
        # Save depth as image
        valid_mask = (depth > 0) & (depth < 10000)
        if np.any(valid_mask):
            min_depth = np.min(depth[valid_mask])
            max_depth = np.max(depth[valid_mask])
            if max_depth > min_depth:
                depth_norm = 255 - ((depth - min_depth) / (max_depth - min_depth) * 255)
                depth_norm[~valid_mask] = 0
            else:
                depth_norm = np.zeros_like(depth)
        else:
            depth_norm = np.zeros_like(depth)
        depth_img = depth_norm.astype(np.uint8)
        depth_img_color = cv2.applyColorMap(depth_img, cv2.COLORMAP_JET)
        depth_img_path = os.path.join(depth_dir, f'depth_{timestamp}.png')
        cv2.imwrite(depth_img_path, depth_img_color)
        # Save depth as raw npy
        depth_npy_path = os.path.join(depth_dir, f'depth_{timestamp}.npy')
        np.save(depth_npy_path, depth)
        self.logger.info(f"Saved disparity and depth maps at {timestamp}")
        return True

