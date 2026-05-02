#!/usr/bin/env python3
"""
Stereo Camera Calibration Utility

This script helps calibrate stereo camera systems for accurate depth calculation.
It captures images from both cameras simultaneously and performs stereo calibration.
"""

import cv2
import numpy as np
import os
import json
import argparse
import logging
import time
from typing import Tuple, List, Optional
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StereoCalibrator:
    """Handles stereo camera calibration process."""
    
    def __init__(self, left_camera_id: int = 0, right_camera_id: int = 1, 
                 image_size: Tuple[int, int] = (640, 480)):
        """
        Initialize stereo calibrator.
        
        Args:
            left_camera_id: Camera ID for left camera
            right_camera_id: Camera ID for right camera
            image_size: Target image size (width, height)
        """
        self.left_camera_id = left_camera_id
        self.right_camera_id = right_camera_id
        self.image_size = image_size
        
        self.left_camera = None
        self.right_camera = None
        
        # Initialize cameras
        self._initialize_cameras()
    
    def _initialize_cameras(self) -> bool:
        """Initialize left and right cameras."""
        try:
            logger.info(f"Initializing left camera (ID: {self.left_camera_id})")
            self.left_camera = cv2.VideoCapture(self.left_camera_id)
            if not self.left_camera.isOpened():
                logger.error(f"Failed to open left camera (ID: {self.left_camera_id})")
                return False
                
            logger.info(f"Initializing right camera (ID: {self.right_camera_id})")
            self.right_camera = cv2.VideoCapture(self.right_camera_id)
            if not self.right_camera.isOpened():
                logger.error(f"Failed to open right camera (ID: {self.right_camera_id})")
                return False
            
            # Set camera properties
            for camera in [self.left_camera, self.right_camera]:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_size[0])
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_size[1])
                camera.set(cv2.CAP_PROP_FPS, 30)
                
            logger.info("Stereo cameras initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing cameras: {e}")
            return False
    
    def capture_stereo_pair(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Capture synchronized frames from both cameras."""
        if not self.left_camera or not self.right_camera:
            return None, None
            
        ret_left, frame_left = self.left_camera.read()
        ret_right, frame_right = self.right_camera.read()
        
        if not ret_left or not ret_right:
            logger.warning("Failed to capture from one or both cameras")
            return None, None
        
        # Resize if necessary
        if frame_left.shape[:2][::-1] != self.image_size:
            frame_left = cv2.resize(frame_left, self.image_size)
        if frame_right.shape[:2][::-1] != self.image_size:
            frame_right = cv2.resize(frame_right, self.image_size)
            
        return frame_left, frame_right
    
    def capture_calibration_images(self, output_dir: str, num_images: int = 20,
                                 checkerboard_size: Tuple[int, int] = (7, 5)) -> bool:
        """
        Capture calibration images interactively.
        
        Args:
            output_dir: Directory to save captured images
            num_images: Number of image pairs to capture
            checkerboard_size: Checkerboard pattern size (cols, rows)
            
        Returns:
            True if successful
        """
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'left'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'right'), exist_ok=True)
        
        captured_count = 0
        
        logger.info(f"Starting calibration image capture. Target: {num_images} pairs")
        logger.info("Instructions:")
        logger.info("- Position checkerboard pattern in view of both cameras")
        logger.info("- Press SPACE to capture image pair")
        logger.info("- Press ESC to exit early")
        logger.info("- Move checkerboard to different positions and orientations between captures")
        
        while captured_count < num_images:
            left_frame, right_frame = self.capture_stereo_pair()
            if left_frame is None or right_frame is None:
                logger.error("Failed to capture frames")
                time.sleep(0.1)
                continue
            
            # Convert to grayscale for checkerboard detection
            left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
            
            # Find checkerboard corners
            left_found, left_corners = cv2.findChessboardCorners(left_gray, checkerboard_size)
            right_found, right_corners = cv2.findChessboardCorners(right_gray, checkerboard_size)
            
            # Draw corners on frames for visualization
            display_left = left_frame.copy()
            display_right = right_frame.copy()
            
            if left_found:
                cv2.drawChessboardCorners(display_left, checkerboard_size, left_corners, left_found)
            if right_found:
                cv2.drawChessboardCorners(display_right, checkerboard_size, right_corners, right_found)
            
            # Create combined display
            combined = np.hstack((display_left, display_right))
            combined_small = cv2.resize(combined, (1280, 480))  # Resize for display
            
            # Add status text
            status_color = (0, 255, 0) if (left_found and right_found) else (0, 0, 255)
            status_text = f"Captured: {captured_count}/{num_images} | "
            status_text += "Ready to capture" if (left_found and right_found) else "Position checkerboard"
            
            cv2.putText(combined_small, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
            cv2.putText(combined_small, "SPACE: Capture | ESC: Exit", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Stereo Calibration - Left | Right', combined_small)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC key
                logger.info("Capture cancelled by user")
                break
            elif key == 32:  # SPACE key
                if left_found and right_found:
                    # Save images
                    left_filename = os.path.join(output_dir, 'left', f'left_{captured_count:03d}.jpg')
                    right_filename = os.path.join(output_dir, 'right', f'right_{captured_count:03d}.jpg')
                    
                    cv2.imwrite(left_filename, left_frame)
                    cv2.imwrite(right_filename, right_frame)
                    
                    captured_count += 1
                    logger.info(f"Captured pair {captured_count}/{num_images}")
                    
                    # Brief pause to prevent accidental multiple captures
                    time.sleep(0.5)
                else:
                    logger.warning("Checkerboard not detected in both cameras. Position it properly and try again.")
        
        cv2.destroyAllWindows()
        
        if captured_count >= 10:  # Minimum for calibration
            logger.info(f"Capture complete. {captured_count} pairs saved to {output_dir}")
            return True
        else:
            logger.error(f"Not enough images captured ({captured_count}). Minimum 10 required.")
            return False
    
    def calibrate_stereo(self, image_dir: str, checkerboard_size: Tuple[int, int] = (7, 5),
                        square_size: float = 0.025) -> Optional[dict]:
        """
        Perform stereo calibration using captured images.
        
        Args:
            image_dir: Directory containing left and right subdirectories with images
            checkerboard_size: Checkerboard pattern size (cols, rows)
            square_size: Size of checkerboard squares in meters
            
        Returns:
            Dictionary containing calibration results or None if failed
        """
        left_dir = os.path.join(image_dir, 'left')
        right_dir = os.path.join(image_dir, 'right')
        
        if not os.path.exists(left_dir) or not os.path.exists(right_dir):
            logger.error(f"Left or right image directories not found in {image_dir}")
            return None
        
        # Get image file lists
        left_images = sorted([f for f in os.listdir(left_dir) if f.endswith(('.jpg', '.png'))])
        right_images = sorted([f for f in os.listdir(right_dir) if f.endswith(('.jpg', '.png'))])
        
        if len(left_images) != len(right_images):
            logger.error("Number of left and right images don't match")
            return None
        
        if len(left_images) < 10:
            logger.error(f"Not enough image pairs for calibration ({len(left_images)}). Minimum 10 required.")
            return None
        
        logger.info(f"Starting stereo calibration with {len(left_images)} image pairs")
        
        # Prepare object points
        objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
        objp *= square_size
        
        # Arrays to store object points and image points
        objpoints = []  # 3d points in real world space
        imgpoints_left = []  # 2d points in left image plane
        imgpoints_right = []  # 2d points in right image plane
        
        logger.info("Detecting checkerboard corners in images...")
        
        for i, (left_name, right_name) in enumerate(zip(left_images, right_images)):
            left_path = os.path.join(left_dir, left_name)
            right_path = os.path.join(right_dir, right_name)
            
            left_img = cv2.imread(left_path)
            right_img = cv2.imread(right_path)
            
            if left_img is None or right_img is None:
                logger.warning(f"Could not load image pair {i+1}")
                continue
            
            left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
            
            # Find checkerboard corners
            left_found, left_corners = cv2.findChessboardCorners(left_gray, checkerboard_size)
            right_found, right_corners = cv2.findChessboardCorners(right_gray, checkerboard_size)
            
            if left_found and right_found:
                objpoints.append(objp)
                
                # Refine corner positions
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                left_corners = cv2.cornerSubPix(left_gray, left_corners, (11, 11), (-1, -1), criteria)
                right_corners = cv2.cornerSubPix(right_gray, right_corners, (11, 11), (-1, -1), criteria)
                
                imgpoints_left.append(left_corners)
                imgpoints_right.append(right_corners)
                
                logger.info(f"✓ Image pair {i+1}/{len(left_images)} - corners detected")
            else:
                logger.warning(f"✗ Image pair {i+1}/{len(left_images)} - corners not detected")
        
        if len(objpoints) < 10:
            logger.error(f"Not enough valid image pairs for calibration ({len(objpoints)})")
            return None
        
        logger.info(f"Using {len(objpoints)} valid image pairs for calibration")
        
        # Calibrate individual cameras first
        logger.info("Calibrating individual cameras...")
        
        ret_left, camera_matrix_left, dist_coeffs_left, _, _ = cv2.calibrateCamera(
            objpoints, imgpoints_left, left_gray.shape[::-1], None, None
        )
        
        ret_right, camera_matrix_right, dist_coeffs_right, _, _ = cv2.calibrateCamera(
            objpoints, imgpoints_right, right_gray.shape[::-1], None, None
        )
        
        logger.info(f"Left camera calibration RMS error: {ret_left:.3f}")
        logger.info(f"Right camera calibration RMS error: {ret_right:.3f}")
        
        # Stereo calibration
        logger.info("Performing stereo calibration...")
        
        flags = cv2.CALIB_FIX_INTRINSIC
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
        
        ret_stereo, camera_matrix_left, dist_coeffs_left, camera_matrix_right, dist_coeffs_right, \
        rotation_matrix, translation_vector, essential_matrix, fundamental_matrix = cv2.stereoCalibrate(
            objpoints, imgpoints_left, imgpoints_right,
            camera_matrix_left, dist_coeffs_left,
            camera_matrix_right, dist_coeffs_right,
            left_gray.shape[::-1],
            criteria=criteria,
            flags=flags
        )
        
        logger.info(f"Stereo calibration RMS error: {ret_stereo:.3f}")
        
        # Calculate baseline (distance between cameras)
        baseline = np.linalg.norm(translation_vector)
        logger.info(f"Calculated baseline: {baseline:.3f} meters")
        
     # Compute stereo rectification
        logger.info("Computing stereo rectification...")
        
        R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(
            camera_matrix_left, dist_coeffs_left,
            camera_matrix_right, dist_coeffs_right,
            left_gray.shape[::-1],
            rotation_matrix, translation_vector,
            alpha=1  # Keep all pixels (alpha=1) or crop (alpha=0)
        )
        
        logger.info("Stereo rectification completed")
        logger.info(f"Q matrix focal length: {Q[2, 3]:.3f}")
        logger.info(f"Q matrix baseline: {-1.0/Q[3, 2]:.3f} meters")        
        # Prepare calibration results
        calibration_data = {
            'camera_matrix_left': camera_matrix_left.tolist(),
            'camera_matrix_right': camera_matrix_right.tolist(),
            'dist_coeffs_left': dist_coeffs_left.tolist(),
            'dist_coeffs_right': dist_coeffs_right.tolist(),
            'rotation_matrix': rotation_matrix.tolist(),
            'translation_vector': translation_vector.tolist(),
            'essential_matrix': essential_matrix.tolist(),
            'fundamental_matrix': fundamental_matrix.tolist(),
            'R1': R1.tolist(),
            'R2': R2.tolist(),
            'P1': P1.tolist(),
            'P2': P2.tolist(),
            'Q': Q.tolist(),
            'roi_left': roi_left,
            'roi_right': roi_right,
            'image_size': list(self.image_size),
            'rms_error': ret_stereo,
            'baseline': baseline,
            'checkerboard_size': list(checkerboard_size),
            'square_size': square_size,
            'num_images_used': len(objpoints)
        }
        
        logger.info("Stereo calibration completed successfully")
        return calibration_data
    
    def save_calibration(self, calibration_data: dict, output_file: str) -> bool:
        """Save calibration data to JSON file."""
        try:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            with open(output_file, 'w') as f:
                json.dump(calibration_data, f, indent=2)
            
            logger.info(f"Calibration data saved to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save calibration data: {e}")
            return False
    
    def _display_calibration_parameters(self, calibration_data: dict):
        """Display intrinsic and extrinsic parameters after calibration."""
        logger.info("\nDetailed Calibration Parameters:")
        logger.info("=" * 50)
        
        # Left camera parameters
        logger.info("Left Camera Matrix:")
        left_matrix = np.array(calibration_data['camera_matrix_left'])
        for row in left_matrix:
            logger.info(f"  {row}")
        
        logger.info(f"Left Camera Distortion Coefficients: {calibration_data['dist_coeffs_left']}")
        
        # Right camera parameters
        logger.info("\nRight Camera Matrix:")
        right_matrix = np.array(calibration_data['camera_matrix_right'])
        for row in right_matrix:
            logger.info(f"  {row}")
        
        logger.info(f"Right Camera Distortion Coefficients: {calibration_data['dist_coeffs_right']}")
        
        # Extrinsic parameters
        logger.info("\nExtrinsic Parameters:")
        logger.info("Rotation Matrix (R):")
        rotation_matrix = np.array(calibration_data['rotation_matrix'])
        for row in rotation_matrix:
            logger.info(f"  {row}")
        
        logger.info(f"Translation Vector (T): {calibration_data['translation_vector']}")
        
        # Additional matrices
        logger.info("\nEssential Matrix:")
        essential_matrix = np.array(calibration_data['essential_matrix'])
        for row in essential_matrix:
            logger.info(f"  {row}")
        
        logger.info("\nFundamental Matrix:")
        fundamental_matrix = np.array(calibration_data['fundamental_matrix'])
        for row in fundamental_matrix:
            logger.info(f"  {row}")
        
        logger.info("=" * 50)
    
    def release(self):
        """Release camera resources."""
        if self.left_camera:
            self.left_camera.release()
        if self.right_camera:
            self.right_camera.release()
        cv2.destroyAllWindows()

def main():
    """Main function for stereo calibration utility."""
    parser = argparse.ArgumentParser(description="Stereo Camera Calibration Utility")
    parser.add_argument('--left-camera', type=int, default=0, 
                       help='Left camera ID (default: 0)')
    parser.add_argument('--right-camera', type=int, default=1,
                       help='Right camera ID (default: 1)')
    parser.add_argument('--output-dir', type=str, default='stereo_calibration',
                       help='Output directory for images and calibration data')
    parser.add_argument('--num-images', type=int, default=20,
                       help='Number of image pairs to capture (default: 20)')
    parser.add_argument('--checkerboard-cols', type=int, default=7,
                       help='Number of checkerboard columns (default: 7)')
    parser.add_argument('--checkerboard-rows', type=int, default=5,
                       help='Number of checkerboard rows (default: 5)')
    parser.add_argument('--square-size', type=float, default=0.025,
                       help='Checkerboard square size in meters (default: 0.025)')
    parser.add_argument('--width', type=int, default=640,
                       help='Image width (default: 640)')
    parser.add_argument('--height', type=int, default=480,
                       help='Image height (default: 480)')
    parser.add_argument('--capture-only', action='store_true',
                       help='Only capture images, skip calibration')
    parser.add_argument('--calibrate-only', action='store_true',
                       help='Only perform calibration on existing images')
    
    args = parser.parse_args()
    
    # Create calibrator
    calibrator = StereoCalibrator(
        left_camera_id=args.left_camera,
        right_camera_id=args.right_camera,
        image_size=(args.width, args.height)
    )
    
    try:
        checkerboard_size = (args.checkerboard_cols, args.checkerboard_rows)
        images_dir = os.path.join(args.output_dir, 'images')
        calibration_file = os.path.join(args.output_dir, 'stereo_calibration.json')
        
        if not args.calibrate_only:
            # Capture calibration images
            logger.info("Starting image capture phase...")
            success = calibrator.capture_calibration_images(
                output_dir=images_dir,
                num_images=args.num_images,
                checkerboard_size=checkerboard_size
            )
            
            if not success:
                logger.error("Image capture failed")
                return 1
        
        if not args.capture_only:
            # Perform calibration
            logger.info("Starting calibration phase...")
            calibration_data = calibrator.calibrate_stereo(
                image_dir=images_dir,
                checkerboard_size=checkerboard_size,
                square_size=args.square_size
            )
            
            if calibration_data is None:
                logger.error("Stereo calibration failed")
                return 1
            
            # Save calibration data
            if calibrator.save_calibration(calibration_data, calibration_file):
                logger.info("="*60)
                logger.info("STEREO CALIBRATION COMPLETED SUCCESSFULLY")
                logger.info("="*60)
                logger.info(f"Calibration file: {calibration_file}")
                logger.info(f"RMS Error: {calibration_data['rms_error']:.3f}")
                logger.info(f"Baseline: {calibration_data['baseline']:.3f} meters")
                logger.info(f"Images used: {calibration_data['num_images_used']}")
                logger.info("")
                
                # Display detailed calibration parameters
                calibrator._display_calibration_parameters(calibration_data)
                
                logger.info("")
                logger.info("To use this calibration with the landing system:")
                logger.info(f"python -m src.app server --stereo --stereo-calibration {calibration_file}")
                return 0
            else:
                logger.error("Failed to save calibration data")
                return 1
        
        logger.info("Image capture completed. Run with --calibrate-only to process images.")
        return 0
        
    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1
    finally:
        calibrator.release()

if __name__ == '__main__':
    exit(main())
