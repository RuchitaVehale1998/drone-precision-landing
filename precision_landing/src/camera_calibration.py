import cv2
import numpy as np
import glob
import os
import logging
import time
import threading
from typing import Tuple, Optional, List

# --- Logger Setup ---
logger = logging.getLogger(__name__)

def auto_capture_calibration_images(
    camera,
    output_dir: str,
    num_images: int = 20,
    interval: float = 1.0,
    calibration_state_lock=None,
    calibration_state=None
) -> bool:
    """
    Automatically captures images for camera calibration at specified intervals.
    
    Args:
        camera: An initialized camera instance (from Camera class)
        output_dir: Directory to save captured images
        num_images: Number of images to capture (default: 20)
        interval: Time between captures in seconds (default: 1.0)
        calibration_state_lock: Optional lock for thread-safe updates to calibration_state
        calibration_state: Optional dict to store calibration state for web UI
        
    Returns:
        bool: True if capturing completed successfully, False otherwise
    """
    if not camera or not camera.cam_type:
        logger.error("No valid camera available for auto-capture")
        return False
        
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Starting auto-capture of {num_images} calibration images")
    logger.info("Position a checkerboard pattern in different orientations between captures")
    logger.info("Press ENTER at any time to stop capturing and proceed to calibration")
    
    # Update calibration state if provided
    if calibration_state_lock and calibration_state:
        with calibration_state_lock:
            calibration_state["status"] = "Ready to capture"
            calibration_state["images_captured"] = 0
            calibration_state["total_images"] = num_images
            calibration_state["countdown"] = interval
    
    # Set up a flag for the input thread
    stop_capture = threading.Event()
    
    # Function to wait for enter key in a separate thread
    def wait_for_enter():
        input("Press ENTER to stop capturing and proceed to calibration...\n")
        stop_capture.set()
    
    # Start the input thread
    input_thread = threading.Thread(target=wait_for_enter)
    input_thread.daemon = True  # Thread will exit when main program exits
    input_thread.start()
    
    images_captured = 0
    
    try:
        while images_captured < num_images and not stop_capture.is_set():
            # Update status in both console and web UI
            status_msg = f"Capturing image {images_captured+1}/{num_images}..."
            print(f"\r{status_msg}", end="", flush=True)
            
            if calibration_state_lock and calibration_state:
                with calibration_state_lock:
                    calibration_state["status"] = status_msg
            
            # Get frame from camera
            frame = None
            for _ in range(5):  # Try a few times to get a valid frame
                if camera.video_frame is not None:
                    with camera.lock:
                        frame = camera.video_frame.copy()
                    break
                time.sleep(0.1)
            
            if frame is None:
                logger.warning("Could not get a valid frame, skipping this capture")
                if calibration_state_lock and calibration_state:
                    with calibration_state_lock:
                        calibration_state["status"] = "Error: Could not get a valid frame"
                time.sleep(interval)
                continue
                
            # Save the image
            filename = os.path.join(output_dir, f"calibration_image_{images_captured:03d}.jpg")
            success = cv2.imwrite(filename, frame)
            
            if success:
                images_captured += 1
                logger.debug(f"Saved calibration image to {filename}")
                
                # Update calibration state
                if calibration_state_lock and calibration_state:
                    with calibration_state_lock:
                        calibration_state["images_captured"] = images_captured
                        calibration_state["just_captured"] = True
            else:
                logger.warning(f"Failed to save image to {filename}")
                if calibration_state_lock and calibration_state:
                    with calibration_state_lock:
                        calibration_state["status"] = "Error: Failed to save image"
                
            # Wait for the specified interval
            countdown = interval
            while countdown > 0 and not stop_capture.is_set():
                if calibration_state_lock and calibration_state:
                    with calibration_state_lock:
                        calibration_state["countdown"] = countdown
                
                if countdown < interval:  # Don't print on first iteration
                    print(f"\rNext capture in {countdown:.1f}s... ", end="", flush=True)
                time.sleep(min(0.1, countdown))
                countdown -= 0.1
    
    except KeyboardInterrupt:
        logger.info("\nCapture process interrupted by user")
    except Exception as e:
        logger.error(f"Error during capture: {e}")
        if calibration_state_lock and calibration_state:
            with calibration_state_lock:
                calibration_state["status"] = f"Error: {str(e)}"
        return False
    finally:
        print("\r" + " " * 50 + "\r", end="", flush=True)  # Clear the current line
        if calibration_state_lock and calibration_state:
            with calibration_state_lock:
                calibration_state["countdown"] = None
                calibration_state["complete"] = True
    
    if images_captured > 0:
        success_msg = f"Successfully captured {images_captured} images in {output_dir}"
        logger.info(success_msg)
        if calibration_state_lock and calibration_state:
            with calibration_state_lock:
                calibration_state["status"] = success_msg
        return True
    else:
        warning_msg = "No images were captured"
        logger.warning(warning_msg)
        if calibration_state_lock and calibration_state:
            with calibration_state_lock:
                calibration_state["status"] = warning_msg
        return False

def calibrate_camera(
    checkerboard_dims: Tuple[int, int],
    square_size: float,
    image_folder: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    """
    Performs camera calibration using chessboard images.

    Args:
        checkerboard_dims: A tuple containing the number of inner corners
                           (columns, rows) of the checkerboard.
        square_size: The size of one checkerboard square in real-world units
                     (e.g., meters).
        image_folder: The path to the directory containing calibration images.

    Returns:
        A tuple containing:
        - K: The camera intrinsic matrix (3x3 numpy array) or None if calibration fails.
        - dist: The distortion coefficients (numpy array) or None if calibration fails.
        - rvecs: Rotation vectors for each image (list of numpy arrays) or None.
        - tvecs: Translation vectors for each image (list of numpy arrays) or None.
    """
    logger.info(f"Starting calibration with checkerboard dimensions: {checkerboard_dims}, square size: {square_size}, image folder: {image_folder}")

    # Prepare object points (3D points in real world space)
    # Create a grid of 3D points for the chessboard corners.
    objp = np.zeros((checkerboard_dims[0] * checkerboard_dims[1], 3), np.float32)
    # Generate (x, y) coordinates for each corner and scale by square size.
    objp[:, :2] = np.mgrid[0:checkerboard_dims[0], 0:checkerboard_dims[1]].T.reshape(-1, 2) * square_size

    # Arrays to store object points and image points from all images.
    objpoints = []  # 3D points in real-world space
    imgpoints = []  # 2D points in the image plane

    # Find all JPEG images in the specified folder.
    image_pattern = os.path.join(image_folder, '*.jpg')
    image_files = glob.glob(image_pattern)
    logger.info(f"Found {len(image_files)} images matching pattern '{image_pattern}'.")

    if not image_files:
        logger.error(f"No calibration images found in directory: {image_folder}")
        return None, None, None, None

    image_size = None # Store image size for calibration function

    # Process each image
    for filename in image_files:
        try:
            img = cv2.imread(filename)
            if img is None:
                logger.warning(f"Could not read image: {filename}. Skipping.")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if image_size is None:
                image_size = gray.shape[::-1] # Get (width, height)
            else:
                if gray.shape[::-1] != image_size:
                    logger.warning(f"Image size {gray.shape[::-1]} does not match expected size {image_size}. Skipping.")
                    continue

            # Find the chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, checkerboard_dims, None)

            # If corners are found, add object points and image points
            if ret:
                logger.debug(f"Chessboard corners found in: {filename}")
                objpoints.append(objp)

                imgpoints.append(corners)

                # --- Optional: Draw and display corners ---
                # cv2.drawChessboardCorners(img, checkerboard_dims, corners, ret)
                # cv2.imshow('Chessboard Corners', img)
                # cv2.waitKey(1000) # Show briefly
            else:
                logger.warning(f"Chessboard corners not found in: {filename}. Skipping.")

        except Exception as e:
            logger.error(f"Error processing image {filename}: {e}")
            continue

    cv2.destroyAllWindows() # Close windows if display was enabled

    if not objpoints or not imgpoints:
        logger.error("Could not find corners in any image. Calibration cannot proceed.")
        return None, None, None, None

    if image_size is None:
         logger.error("Could not determine image size. Calibration cannot proceed.")
         return None, None, None, None

    logger.info(f"Performing calibration using {len(objpoints)} valid image(s) with size {image_size}.")

    # Perform camera calibration
    try:
        ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, image_size, None, None
        )

        if ret:
            logger.info("Camera calibration successful.")
            logger.debug(f"Camera Intrinsic Matrix (K):\n{K}")
            logger.debug(f"Distortion Coefficients:\n{dist}")
            return K, dist, rvecs, tvecs
        else:
            logger.error("cv2.calibrateCamera returned False. Calibration failed.")
            return None, None, None, None

    except Exception as e:
        logger.error(f"An error occurred during cv2.calibrateCamera: {e}")
        return None, None, None, None
