from flask import Flask, render_template, Response, jsonify, request
import time
import os
import atexit
import argparse  # Import argparse
import logging  # Import logging
import json  # For saving/loading calibration data
import numpy as np  # For handling calibration data arrays
import math  # For trigonometric functions
import datetime
import threading
import cv2  # Needed for manual image capture

from .camera import Camera
from .landing_target_server import LandingTargetServer, DebugLandingTargetServer

# Import the updated calibration function
from .camera_calibration import calibrate_camera, auto_capture_calibration_images

# Import YOLO for model loading
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# --- Helper function to parse debug target positions ---
def parse_debug_target_position(position_str):
    """
    Parse a debug target position string like '1.0w', '2e', '3.5n', '1s', or 'invalid'.

    Args:
        position_str: String in format '<distance><direction>' where:
                     distance is a float and direction is n/s/e/w
                     OR 'invalid' for invalid target mode

    Returns:
        Tuple of (offset_n, offset_e, is_invalid) in meters and boolean

    Raises:
        ValueError: If the format is invalid
    """
    if not position_str:
        raise ValueError("Position string is empty")

    # Check for special 'invalid' case
    if position_str.lower() == "invalid":
        return 0.0, 0.0, True

    if len(position_str) < 2:
        raise ValueError("Position string too short")

    # Extract direction (last character)
    direction = position_str[-1].lower()
    if direction not in ["n", "s", "e", "w"]:
        raise ValueError(f"Invalid direction '{direction}'. Use n/s/e/w or 'invalid'")

    # Extract distance (everything except last character)
    try:
        distance = float(position_str[:-1])
    except ValueError:
        raise ValueError(f"Invalid distance '{position_str[:-1]}'. Must be a number")

    # Convert to NED offsets
    offset_n = 0.0
    offset_e = 0.0

    if direction == "n":
        offset_n = distance
    elif direction == "s":
        offset_n = -distance
    elif direction == "e":
        offset_e = distance
    elif direction == "w":
        offset_e = -distance

    return offset_n, offset_e, False


# --- Logger Setup ---
# Get a logger for this module
logger = logging.getLogger(__name__)

# Determine the correct path to the templates directory
template_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "templates")
)
app = Flask(__name__, template_folder=template_dir)

# --- Global variables ---
camera_instance = None
landing_server = None
camera_matrix = None
dist_coeffs = None
calibration_file_path = "calibration/data.json"  # Define path for saving/loading

# --- Calibration state variables ---
calibration_state = {
    "status": "Ready to capture",
    "images_captured": 0,
    "total_images": 0,
    "countdown": None,
    "just_captured": False,
    "complete": False,
    "manual_mode": True,
}
calibration_state_lock = threading.Lock()
calibration_output_dir = "calibration/mono/images"


# Define the generator function for the video stream
def stream_frames():
    """Generator function to yield frames for the Response."""
    global camera_instance
    if not camera_instance:
        while True:
            logger.info("Waiting for camera initialization...")
            time.sleep(1)
            if camera_instance:
                break

    while True:
        frame_bytes = camera_instance.get_frame_bytes()
        if frame_bytes:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        # Add a small sleep to prevent high CPU usage if frame rate is low
        time.sleep(1 / 30)  # Aim for ~30 fps max yield rate


def stream_stereo_left_frames():
    """Generator function to yield left stereo frames."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        return

    while True:
        frame_bytes = camera_instance.get_left_frame_bytes()
        if frame_bytes:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(1 / 30)


def stream_stereo_right_frames():
    """Generator function to yield right stereo frames."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        return

    while True:
        frame_bytes = camera_instance.get_right_frame_bytes()
        if frame_bytes:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(1 / 30)


def stream_disparity_frames():
    """Generator function to yield disparity map frames."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        return

    while True:
        frame_bytes = camera_instance.get_disparity_frame_bytes()
        if frame_bytes:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(1 / 30)


def stream_depth_frames():
    """Generator function to yield depth map frames."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        return

    while True:
        frame_bytes = camera_instance.get_depth_frame_bytes()
        if frame_bytes:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(1 / 30)


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/calibration")
def calibration_page():
    """Render the calibration page."""
    return render_template("calibration.html")


@app.route("/calibration_status")
def calibration_status():
    """Endpoint to get the current calibration status."""
    with calibration_state_lock:
        # Make a copy to avoid issues with concurrent access
        status_copy = dict(calibration_state)
        # Reset the just_captured flag after it's been read
        calibration_state["just_captured"] = False
    return jsonify(status_copy)


@app.route("/capture_image", methods=["POST"])
def capture_image():
    """Endpoint to manually capture a single calibration image."""
    global camera_instance, calibration_output_dir
    
    if not camera_instance or not camera_instance.cam_type:
        return jsonify({"success": False, "error": "Camera not available"})
    
    # Ensure output directory exists
    os.makedirs(calibration_output_dir, exist_ok=True)
    
    try:
        # Get frame from camera
        frame = None
        for _ in range(5):  # Try a few times to get a valid frame
            if camera_instance.video_frame is not None:
                with camera_instance.lock:
                    frame = camera_instance.video_frame.copy()
                break
            time.sleep(0.1)
        
        if frame is None:
            with calibration_state_lock:
                calibration_state["status"] = "Error: Could not get a valid frame"
            return jsonify({"success": False, "error": "Could not get a valid frame"})
        
        # Generate filename
        with calibration_state_lock:
            current_count = calibration_state["images_captured"]
        
        filename = os.path.join(calibration_output_dir, f"calibration_image_{current_count:03d}.jpg")
        success = cv2.imwrite(filename, frame)
        
        if success:
            with calibration_state_lock:
                calibration_state["images_captured"] += 1
                calibration_state["just_captured"] = True
                calibration_state["status"] = f"Captured image {calibration_state['images_captured']}"
            
            logger.info(f"Manual capture: Saved calibration image to {filename}")
            return jsonify({"success": True, "filename": filename})
        else:
            with calibration_state_lock:
                calibration_state["status"] = "Error: Failed to save image"
            return jsonify({"success": False, "error": "Failed to save image"})
            
    except Exception as e:
        logger.error(f"Error during manual capture: {e}")
        with calibration_state_lock:
            calibration_state["status"] = f"Error: {str(e)}"
        return jsonify({"success": False, "error": str(e)})


@app.route("/finish_calibration", methods=["POST"])
def finish_calibration():
    """Endpoint to finish manual calibration and process images."""
    global calibration_output_dir
    
    with calibration_state_lock:
        if calibration_state["images_captured"] == 0:
            return jsonify({"success": False, "error": "No images captured"})
        
        calibration_state["status"] = "Processing calibration..."
        calibration_state["complete"] = True
    
    try:
        # Use default calibration parameters - these could be made configurable
        checkerboard_dims = (7, 5)  # Default checkerboard dimensions
        square_size = 0.025  # Default 25mm squares
        
        logger.info(f"Starting calibration with {calibration_state['images_captured']} images")
        
        # Call the calibration function
        K, dist, _, _ = calibrate_camera(
            checkerboard_dims=checkerboard_dims,
            square_size=square_size,
            image_folder=calibration_output_dir,
        )
        
        if K is not None and dist is not None:
            # Save calibration data
            if save_calibration_data(K, dist, calibration_file_path):
                with calibration_state_lock:
                    calibration_state["status"] = "Calibration completed successfully!"
                logger.info("Manual calibration completed and saved successfully")
                return jsonify({"success": True, "message": "Calibration completed successfully"})
            else:
                with calibration_state_lock:
                    calibration_state["status"] = "Error: Failed to save calibration data"
                return jsonify({"success": False, "error": "Failed to save calibration data"})
        else:
            with calibration_state_lock:
                calibration_state["status"] = "Error: Calibration failed"
            return jsonify({"success": False, "error": "Calibration processing failed"})
            
    except Exception as e:
        logger.error(f"Error during calibration processing: {e}")
        with calibration_state_lock:
            calibration_state["status"] = f"Error: {str(e)}"
        return jsonify({"success": False, "error": str(e)})


@app.route("/video_feed")
def video_feed():
    """Video streaming route."""
    global camera_instance
    if not camera_instance or not camera_instance.cam_type:
        logger.error("Camera not available for video feed.")
        return "Error: Camera not available.", 503
    return Response(
        stream_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stereo_left_feed")
def stereo_left_feed():
    """Left camera video streaming route for stereo mode."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        logger.error("Stereo camera not available for left feed.")
        return "Error: Stereo camera not available.", 503
    return Response(
        stream_stereo_left_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stereo_right_feed")
def stereo_right_feed():
    """Right camera video streaming route for stereo mode."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        logger.error("Stereo camera not available for right feed.")
        return "Error: Stereo camera not available.", 503
    return Response(
        stream_stereo_right_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/disparity_feed")
def disparity_feed():
    """Disparity map video streaming route."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        logger.error("Stereo camera not available for disparity feed.")
        return "Error: Stereo camera not available.", 503
    return Response(
        stream_disparity_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/depth_feed")
def depth_feed():
    """Depth map video streaming route."""
    global camera_instance
    if not camera_instance or not camera_instance.stereo_camera:
        logger.error("Stereo camera not available for depth feed.")
        return "Error: Stereo camera not available.", 503
    return Response(
        stream_depth_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/landing_data")
def landing_data():
    """Endpoint to get the latest landing target data."""
    global landing_server, camera_instance
    data = landing_server.get_latest() if landing_server is not None else {}

    fps_data = camera_instance.get_fps() if camera_instance else 0.0
    data["fps"] = fps_data

    return jsonify(data)


@app.route('/save_maps', methods=['POST'])
def save_maps():
    global camera_instance
    if not camera_instance or not camera_instance.use_stereo:
        return 'Stereo camera not enabled', 400
    success = camera_instance.save_disparity_and_depth()
    if success:
        return 'OK', 200
    else:
        return 'Failed to save maps', 500


@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global camera_instance
    if not camera_instance:
        return 'Camera not initialized', 400
    try:
        camera_instance.stop_capture()
        camera_instance.release()
        return 'OK', 200
    except Exception as e:
        logger.error(f'Failed to stop/release camera: {e}')
        return 'Failed to stop camera', 500


# --- Function to save calibration data ---
def save_calibration_data(K, dist, filepath):
    """Saves camera matrix and distortion coefficients to a JSON file."""
    if K is None or dist is None:
        logger.error("Cannot save calibration data: Input K or dist is None.")
        return False
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        data_to_save = {"camera_matrix": K.tolist(), "dist_coeffs": dist.tolist()}

        with open(filepath, "w") as f:
            json.dump(data_to_save, f, indent=4)
        logger.info(f"Calibration data successfully saved to {filepath}")
        return True
    except Exception as e:
        logger.error(f"Failed to save calibration data to {filepath}: {e}")
        return False


# --- Function to calculate FOV from camera matrix ---
def calculate_fov_from_matrix(camera_matrix, image_width, image_height):
    """
    Calculate field of view in degrees from camera matrix.

    Args:
        camera_matrix: 3x3 camera intrinsic matrix
        image_width: Width of the image in pixels
        image_height: Height of the image in pixels

    Returns:
        Tuple containing (fov_x, fov_y) in degrees
    """
    # Extract focal lengths from camera matrix
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]

    # Calculate FOV using trigonometry
    fov_x = 2 * math.atan(image_width / (2 * fx)) * 180 / math.pi
    fov_y = 2 * math.atan(image_height / (2 * fy)) * 180 / math.pi

    logger.info(f"Calculated FOV from camera matrix: {fov_x:.1f}° × {fov_y:.1f}°")
    return fov_x, fov_y


# --- Function to load calibration data ---
def load_calibration_data(filepath):
    """Loads camera matrix and distortion coefficients from a JSON file."""
    global camera_matrix, dist_coeffs
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            # Convert lists back to numpy arrays
            camera_matrix = np.array(data["camera_matrix"])
            dist_coeffs = np.array(data["dist_coeffs"])
            logger.info(f"Successfully loaded calibration data from {filepath}")
            # logger.debug(f"Loaded Camera Matrix (K):\n{camera_matrix}")
            # logger.debug(f"Loaded Distortion Coefficients:\n{dist_coeffs}")
            return True
        except Exception as e:
            logger.error(
                f"Failed to load or parse calibration data from {filepath}: {e}"
            )
            camera_matrix = None
            dist_coeffs = None
            return False
    else:
        logger.warning(f"Calibration file not found: {filepath}")
        logger.warning(
            "Camera performance may be suboptimal. Consider running calibration:"
        )
        logger.warning(
            "python -m src.app calibrate --dims <cols,rows> --size <meters> --imgdir <path>"
        )
        camera_matrix = None
        dist_coeffs = None
        return False


# --- Function to run Flask in a background thread ---
def start_flask_server_thread():
    """Starts the Flask server in a background thread."""
    server_thread = threading.Thread(target=run_flask_server)
    server_thread.daemon = True
    server_thread.start()
    logger.info("Flask server started in background thread")
    return server_thread


def run_flask_server():
    """Run the Flask application server."""
    try:
        log = logging.getLogger("werkzeug")
        log.setLevel(logging.WARNING)  # Quieten werkzeug logs

        server_url = "http://0.0.0.0:8080"
        logger.info(f"Flask server started. Access interface at: {server_url}")
        app.run(
            host="0.0.0.0", port=8080, debug=False, threaded=True, use_reloader=False
        )
    except Exception as e:
        logger.error(f"Flask server failed with error: {e}", exc_info=True)


# --- Main Execution Block ---
if __name__ == "__main__":
    # --- Basic Logging Configuration ---
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(
        description="Run the Drone Landing Assistant: Server or Calibration."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    parser.set_defaults(command="server")  # Default command is 'server'

    # --- Server Subparser ---
    server_parser = subparsers.add_parser(
        "server", help="Run the MAVLink publisher with optional Flask web server."
    )
    server_parser.add_argument(
        "--no-motion",
        action="store_true",
        help="Disable motion detection requirement (use brightness-only detection).",
    )
    server_parser.add_argument(
        "--motion-center",
        action="store_true",
        help="Use the center of the moving part instead of the brightest part for detection.",
    )
    server_parser.add_argument(
        "--alt",
        type=float,
        default=None,
        help="Use a fixed altitude (in meters) for testing, skipping MAVLink altitude updates.",
    )
    server_parser.add_argument(
        "--hz",
        type=float,
        default=10.0,
        help="Set the frequency (in Hz) for publishing LANDING_TARGET MAVLink messages.",
    )
    server_parser.add_argument(
        "--mav_id",
        type=int,
        default=0,
        help="Set the MAVLink target_num for LANDING_TARGET messages (default: 0).",
    )
    server_parser.add_argument(
        "--debug-target",
        type=str,
        nargs="?",
        const="1w",
        help="Enable debug landing target mode. Optionally specify initial position like '1w' (1m West), '2.5e' (2.5m East), '3n' (3m North), '1.5s' (1.5m South), or 'invalid' (sends invalid target). Default: '1w'. After Enter, switches to (0,0) offset (or becomes valid if started invalid).",
    )
    server_parser.add_argument(
        "--connection",
        type=str,
        default="udp:0.0.0.0:14550",
        help="MAVLink connection string (default: udp:0.0.0.0:14550). Examples: udp:0.0.0.0:14550, tcp:127.0.0.1:5760, /dev/ttyUSB0",
    )
    server_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to YOLO model file (.pt) for drone detection. When specified, enables YOLO detection mode.",
    )
    server_parser.add_argument(
        "--no-http",
        action="store_true",
        help="Disable HTTP server to reduce CPU load. Only runs MAVLink publishing.",
    )
    server_parser.add_argument(
        "--stereo",
        action="store_true",
        help="Enable stereo camera mode for depth calculation.",
    )
    server_parser.add_argument(
        "--left-camera",
        type=int,
        default=0,
        help="Camera ID for left camera in stereo setup (default: 0).",
    )
    server_parser.add_argument(
        "--right-camera",
        type=int,
        default=1,
        help="Camera ID for right camera in stereo setup (default: 1).",
    )
    server_parser.add_argument(
        "--stereo-calibration",
        type=str,
        default=None,
        help="Path to stereo calibration file for improved depth accuracy.",
    )
    server_parser.add_argument(
        "--detection-mode",
        type=str,
        default=None,
        choices=["motion", "motion-center", "brightness", "yolo", "yolov8_deepsort"],
        help="Detection mode: 'motion', 'motion-center', 'brightness', 'yolo', or 'yolov8_deepsort' (YOLOv8+DeepSORT tracking). Overrides other detection flags if set."
    )

    # --- Calibrate Subparser ---
    calibrate_parser = subparsers.add_parser(
        "calibrate", help="Perform camera calibration."
    )
    calibrate_parser.add_argument(
        "--dims",
        type=str,
        required=True,
        help='Checkerboard inner corner dimensions as "cols,rows" (e.g., "7,5").',
    )
    calibrate_parser.add_argument(
        "--size",
        type=float,
        required=True,
        help="Size of one checkerboard square in real-world units (e.g., meters).",
    )
    calibrate_parser.add_argument(
        "--imgdir",
        type=str,
        default="calibration_images",
        help="Directory containing calibration images (default: calibration_images).",
    )
    calibrate_parser.add_argument(
        "--auto",
        nargs="?",
        const=20,
        type=int,
        help="Auto-capture calibration images (optional: specify number of images, default: 20).",
    )
    calibrate_parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Interval between auto-captures in seconds (default: 1.0, only used with --auto).",
    )

    args = parser.parse_args()

    # --- Execute Command ---
    if args.command == "calibrate":
        logger.info("--- Starting Camera Calibration ---")
        try:
            # Parse dimensions
            dims_str = args.dims.split(",")
            if len(dims_str) != 2:
                raise ValueError("Dimensions must be in 'cols,rows' format.")
            checkerboard_dims = (int(dims_str[0]), int(dims_str[1]))

            logger.info(f"Checkerboard dimensions: {checkerboard_dims}")
            logger.info(f"Square size: {args.size} meters")

            # Check if auto mode is enabled
            if args.auto is not None:
                # Make sure we have a unique directory for this auto-capture session
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                auto_img_dir = f"{args.imgdir}_auto_{timestamp}"
                logger.info(
                    f"Auto mode: Will capture {args.auto} images at {args.interval}s intervals"
                )
                logger.info(f"Auto-capture directory: {auto_img_dir}")

                # Initialize camera for auto-capture
                logger.info("Initializing camera for auto-capture...")
                camera_instance = Camera(detection_mode="motion")

                if not camera_instance.cam_type:
                    logger.error(
                        "Camera initialization failed. Cannot proceed with auto-capture."
                    )
                    exit(1)

                # Start camera capture
                camera_instance.start_capture()

                # Start the Flask server in a background thread for visual feedback
                logger.info(
                    "Starting web interface for visual feedback during calibration..."
                )
                with calibration_state_lock:
                    calibration_state["status"] = "Initializing camera..."
                    calibration_state["images_captured"] = 0
                    calibration_state["total_images"] = args.auto

                flask_thread = start_flask_server_thread()

                # Tell user how to access the web interface
                server_url = "http://localhost:8080/calibration"
                logger.info(f"Access calibration interface at: {server_url}")

                try:
                    # Wait a moment for the server to start
                    time.sleep(5)

                    # Perform auto-capture with web UI state updates
                    capture_success = auto_capture_calibration_images(
                        camera=camera_instance,
                        output_dir=auto_img_dir,
                        num_images=args.auto,
                        interval=args.interval,
                        calibration_state_lock=calibration_state_lock,
                        calibration_state=calibration_state,
                    )

                    # Update the image directory to use
                    if capture_success:
                        args.imgdir = auto_img_dir
                        with calibration_state_lock:
                            calibration_state["status"] = (
                                "Processing images for calibration..."
                            )
                    else:
                        logger.error("Auto-capture failed, exiting.")
                        exit(1)

                finally:
                    # Clean up camera
                    camera_instance.stop_capture()
                    camera_instance.release()

                    # Let the web UI show the final status for a moment before exiting
                    logger.info(
                        "Capture complete, waiting 3 seconds before continuing..."
                    )
                    time.sleep(3)

            logger.info(f"Image directory for calibration: {args.imgdir}")

            # Ensure the image directory exists before calling calibration
            if not os.path.isdir(args.imgdir):
                logger.error(f"Calibration image directory not found: {args.imgdir}")
                logger.error(
                    "Please create the directory and place calibration images (e.g., *.jpg) inside."
                )
                exit(1)

            # Call the calibration function from camera_calibration module
            K, dist, _, _ = calibrate_camera(
                checkerboard_dims=checkerboard_dims,
                square_size=args.size,
                image_folder=args.imgdir,
            )

            # Check results and save
            if K is not None and dist is not None:
                logger.info("Calibration process completed successfully.")
                # Save calibration data
                if save_calibration_data(K, dist, calibration_file_path):
                    logger.info("--- Calibration Data Saved Successfully ---")
                else:
                    logger.error(
                        "--- Calibration completed but failed to save data ---"
                    )
                    exit(1)  # Exit with error code if saving failed
            else:
                logger.error(
                    "--- Calibration Failed (calibrate_camera returned None) ---"
                )
                exit(1)  # Exit with error code if calibration failed

        except ValueError as e:
            logger.error(f"Invalid input for --dims: {e}")
            exit(1)
        except Exception as e:
            # Catch any other unexpected errors during the setup/call phase
            logger.error(
                f"An unexpected error occurred during calibration setup or saving: {e}",
                exc_info=True,
            )
            exit(1)

        # Exit cleanly after calibration
        exit(0)

    elif args.command == "server":
        logger.info("--- Starting Server Mode ---")

        # --- Load Calibration Data (or warn if missing) ---
        load_calibration_data(calibration_file_path)
        # The loaded camera_matrix and dist_coeffs are now available globally.
        # They need to be passed to Camera and/or LandingTargetServer if they are
        # updated to use this data (e.g., for undistortion or FOV calculation).

        # Determine the detection mode based on the flags
        if args.detection_mode is not None:
            detection_mode = args.detection_mode
        elif args.no_motion:
            detection_mode = "brightness"
        elif args.motion_center:
            detection_mode = "motion-center"
        else:
            detection_mode = "motion"  # Default

        logger.info(f"Selected detection mode: {detection_mode}")
        if args.model:
            logger.info(f"YOLO model specified: {args.model}")
        if args.alt is not None:
            logger.info(f"Using fixed altitude for testing: {args.alt:.2f} m")
        if args.hz <= 0:
            logger.warning(
                f"Invalid publish frequency specified ({args.hz} Hz). Using default 10.0 Hz."
            )
            args.hz = 10.0
        logger.info(f"Using MAVLink target_num (mav_id): {args.mav_id}")
        logger.info(f"Using LANDING_TARGET publish frequency: {args.hz} Hz")
        logger.info(f"Using MAVLink connection: {args.connection}")

        if args.debug_target:
            logger.info("--- Debug Landing Target Mode Enabled ---")

        # --- YOLO Model Loading ---
        yolo_model = None
        if args.model:
            if not YOLO_AVAILABLE:
                logger.error("YOLO model specified but ultralytics is not available. Please install ultralytics.")
                exit(1)
            
            if not os.path.exists(args.model):
                logger.error(f"YOLO model file not found: {args.model}")
                exit(1)
            
            try:
                logger.info(f"Loading YOLO model from: {args.model}")
                yolo_model = YOLO(args.model)
                logger.info("YOLO model loaded successfully")
                # Override detection mode to indicate YOLO is being used
                detection_mode = "yolo"
                logger.info("Detection mode changed to: yolo")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                exit(1)

        # --- Camera Initialization ---
        logger.info("Initializing camera...")
        # TODO: Pass camera_matrix and dist_coeffs to Camera if it's updated to use them
        # Example: camera_instance = Camera(detection_mode=detection_mode, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
        
        # Stereo camera mode
        if args.stereo:
            logger.info(f"Stereo camera mode enabled (left: {args.left_camera}, right: {args.right_camera})")
            if args.stereo_calibration:
                logger.info(f"Using stereo calibration file: {args.stereo_calibration}")
                
        camera_instance = Camera(
            detection_mode=detection_mode, 
            yolo_model=yolo_model, 
            enable_http=not args.no_http,
            use_stereo=args.stereo,
            left_camera_id=args.left_camera,
            right_camera_id=args.right_camera,
            stereo_calibration_file=args.stereo_calibration
        )

        if not camera_instance.cam_type:
            logger.error("Camera initialization failed. Exiting application.")
            exit(1)  # Use exit code 1 for errors
        else:
            logger.info(
                f"Camera initialized successfully using {camera_instance.cam_type}."
            )

        # Register camera release function to be called on exit
        atexit.register(camera_instance.release)

        # Start the frame capture thread
        logger.info("Starting camera capture thread...")
        camera_instance.start_capture()

        # --- Landing Target Server Initialization ---
        logger.info("Initializing Landing Target Server...")

        # Default FOV values if calibration data not available
        default_fov = (62.2, 48.8)  # Typical values for Raspberry Pi Camera v2

        # Calculate FOV from camera matrix if available
        fov_deg = default_fov
        if camera_matrix is not None:
            # Get frame dimensions from camera
            frame = camera_instance.video_frame
            if frame is not None:
                # Calculate FOV using camera matrix and frame dimensions
                image_height, image_width = frame.shape[:2]
                fov_deg = calculate_fov_from_matrix(
                    camera_matrix, image_width, image_height
                )
                logger.info(
                    f"Using calibrated FOV: {fov_deg[0]:.1f}° × {fov_deg[1]:.1f}°"
                )
            else:
                logger.warning(
                    "No frame available for FOV calculation, using default FOV values"
                )
        else:
            logger.warning(
                "No camera calibration data available, using default FOV values"
            )

        if args.debug_target:
            try:
                offset_n, offset_e, is_invalid = parse_debug_target_position(
                    args.debug_target
                )
                if is_invalid:
                    logger.info("Debug target initial mode: INVALID (position_valid=0)")
                else:
                    logger.info(
                        f"Debug target initial position: {offset_n:.1f}m North, {offset_e:.1f}m East"
                    )
            except ValueError as e:
                logger.error(
                    f"Invalid debug target position '{args.debug_target}': {e}"
                )
                exit(1)

            landing_server = DebugLandingTargetServer(
                connection_string=args.connection,
                publish_hz=args.hz,
                fixed_altitude=args.alt,
                mav_id=args.mav_id,
                initial_offset_n=offset_n,
                initial_offset_e=offset_e,
                start_invalid=is_invalid,
            )
            logger.info("DebugLandingTargetServer initialized.")
        else:
            landing_server = LandingTargetServer(
                camera=camera_instance,
                connection_string=args.connection,
                fov_deg=fov_deg,
                publish_hz=args.hz,
                fixed_altitude=args.alt,
                mav_id=args.mav_id,
            )
            logger.info("LandingTargetServer initialized.")

        logger.info("Starting Landing Target Server...")
        landing_server.start()
        atexit.register(landing_server.stop)

        if args.no_http:
            logger.info("HTTP server disabled. Running MAVLink-only mode for reduced CPU usage.")
            logger.info("Press Ctrl+C to stop the application.")
            try:
                # Keep the application running without HTTP server
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info("Application stopped by user.")
            finally:
                logger.info("Application shutting down.")
        else:
            logger.info("Starting Flask server...")
            # Run Flask app
            try:
                log = logging.getLogger("werkzeug")
                log.setLevel(logging.WARNING)  # Quieten werkzeug logs

                # Use threaded=True for handling multiple requests (like video stream + data endpoint)
                server_url = "http://0.0.0.0:8080"
                logger.info(
                    f"Flask server started. Access the camera interface at: {server_url}"
                )
                app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)
            except KeyboardInterrupt:
                logger.info("Flask server stopped by user.")
            except Exception as e:
                logger.error(
                    f"Flask server failed to start or encountered an error: {e}",
                    exc_info=True,
                )
                # Cleanup will still be attempted by atexit
                exit(1)
            finally:
                # Cleanup is handled by atexit registered functions
                logger.info("Application shutting down.")

    else:
        # This case should not happen with set_defaults, but good practice
        logger.error(f"Unknown command: {args.command}")
        parser.print_help()
        exit(1)
