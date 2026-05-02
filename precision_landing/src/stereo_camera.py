import cv2
import numpy as np
import logging
import threading
import time
from typing import Optional, Tuple, Dict, Any

class StereoCamera:
    """
    Stereo camera system for depth calculation using two cameras.
    Handles calibration, rectification, and depth map generation.
    """
    
    def __init__(self, left_camera_id: int = 0, right_camera_id: int = 1, 
                 image_size: Tuple[int, int] = (640, 480)):
        """
        Initialize stereo camera system.
        
        Args:
            left_camera_id: Camera ID for left camera
            right_camera_id: Camera ID for right camera  
            image_size: Target image size (width, height)
        """
        self.logger = logging.getLogger(__name__)
        self.left_camera_id = left_camera_id
        self.right_camera_id = right_camera_id
        self.image_size = image_size
        
        # Camera objects
        self.left_camera = None
        self.right_camera = None
        
        # Calibration data
        self.camera_matrix_left = None
        self.camera_matrix_right = None
        self.dist_coeffs_left = None
        self.dist_coeffs_right = None
        self.rotation_matrix = None
        self.translation_vector = None
        self.essential_matrix = None
        self.fundamental_matrix = None
        
        # Rectification data
        self.rectification_map_left = None
        self.rectification_map_right = None
        self.projection_matrix_left = None
        self.projection_matrix_right = None
        self.disparity_to_depth_map = None
        self.roi_left = None
        self.roi_right = None
        
        # Stereo matching
        self.stereo_matcher = None
        self.wls_filter = None
        
        # Threading
        self.lock = threading.Lock()
        self.latest_left_frame = None
        self.latest_right_frame = None
        self.latest_depth_map = None
        self.latest_disparity_map = None
        
        # Initialize cameras
        self._initialize_cameras()
        self._setup_stereo_matcher()
        
    def _initialize_cameras(self) -> bool:
        """Initialize left and right cameras."""
        try:
            self.logger.info(f"Initializing left camera (ID: {self.left_camera_id})")
            self.left_camera = cv2.VideoCapture(self.left_camera_id)
            if not self.left_camera.isOpened():
                self.logger.error(f"Failed to open left camera (ID: {self.left_camera_id})")
                return False
                
            self.logger.info(f"Initializing right camera (ID: {self.right_camera_id})")
            self.right_camera = cv2.VideoCapture(self.right_camera_id)
            if not self.right_camera.isOpened():
                self.logger.error(f"Failed to open right camera (ID: {self.right_camera_id})")
                return False
            
            # Set camera properties
            for camera in [self.left_camera, self.right_camera]:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_size[0])
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_size[1])
                camera.set(cv2.CAP_PROP_FPS, 30)
                
            self.logger.info("Stereo cameras initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error initializing cameras: {e}")
            return False
    
    def _setup_stereo_matcher(self):
        """Setup stereo matching algorithm."""
        try:
            # SGBM parameters
            min_disparity = 0
            num_disparities = 16 * 5  # Must be divisible by 16
            block_size = 5
            
            # Create SGBM matcher
            self.stereo_matcher = cv2.StereoSGBM_create(
                minDisparity=min_disparity,
                numDisparities=num_disparities,
                blockSize=block_size,
                P1=8 * 3 * block_size ** 2,
                P2=32 * 3 * block_size ** 2,
                disp12MaxDiff=1,
                uniquenessRatio=10,
                speckleWindowSize=100,
                speckleRange=32
            )
            
            # Create WLS filter for post-processing
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(self.stereo_matcher)
            self.wls_filter.setLambda(8000)
            self.wls_filter.setSigmaColor(1.2)
            
            self.logger.info("Stereo matcher setup complete")
            
        except Exception as e:
            self.logger.error(f"Error setting up stereo matcher: {e}")
    
    def load_calibration(self, calibration_file: str) -> bool:
        """
        Load stereo calibration data from file.
        
        Args:
            calibration_file: Path to calibration data file
            
        Returns:
            True if calibration loaded successfully
        """
        try:
            import json
            with open(calibration_file, 'r') as f:
                data = json.load(f)
            
            # Load camera matrices and distortion coefficients
            self.camera_matrix_left = np.array(data['camera_matrix_left'])
            self.camera_matrix_right = np.array(data['camera_matrix_right'])
            self.dist_coeffs_left = np.array(data['dist_coeffs_left'])
            self.dist_coeffs_right = np.array(data['dist_coeffs_right'])
            
            # Load stereo calibration results
            self.rotation_matrix = np.array(data['rotation_matrix'])
            self.translation_vector = np.array(data['translation_vector'])
            self.essential_matrix = np.array(data['essential_matrix'])
            self.fundamental_matrix = np.array(data['fundamental_matrix'])
            
            # Compute rectification
            self._compute_rectification()
            
            self.logger.info(f"Stereo calibration loaded from {calibration_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading calibration: {e}")
            return False
    
    def _compute_rectification(self):
        """Compute rectification maps from calibration data."""
        try:
            # Stereo rectification
            R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
                self.camera_matrix_left, self.dist_coeffs_left,
                self.camera_matrix_right, self.dist_coeffs_right,
                self.image_size,
                self.rotation_matrix, self.translation_vector,
                alpha=0  # 0 = only valid pixels, 1 = all pixels
            )
            
            # Compute rectification maps
            self.rectification_map_left = cv2.initUndistortRectifyMap(
                self.camera_matrix_left, self.dist_coeffs_left, R1, P1,
                self.image_size, cv2.CV_16SC2
            )
            
            self.rectification_map_right = cv2.initUndistortRectifyMap(
                self.camera_matrix_right, self.dist_coeffs_right, R2, P2,
                self.image_size, cv2.CV_16SC2
            )
            
            self.projection_matrix_left = P1
            self.projection_matrix_right = P2
            self.disparity_to_depth_map = Q
            self.roi_left = roi1
            self.roi_right = roi2
            
            self.logger.info("Rectification maps computed successfully")
            
        except Exception as e:
            self.logger.error(f"Error computing rectification: {e}")
    
    def capture_stereo_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Capture synchronized frames from both cameras.
        
        Returns:
            Tuple of (left_frame, right_frame) or (None, None) if failed
        """
        try:
            if not self.left_camera or not self.right_camera:
                return None, None
                
            # Capture frames
            ret_left, frame_left = self.left_camera.read()
            ret_right, frame_right = self.right_camera.read()
            
            if not ret_left or not ret_right:
                self.logger.warning("Failed to capture from one or both cameras")
                return None, None
            
            # Resize if necessary
            if frame_left.shape[:2][::-1] != self.image_size:
                frame_left = cv2.resize(frame_left, self.image_size)
            if frame_right.shape[:2][::-1] != self.image_size:
                frame_right = cv2.resize(frame_right, self.image_size)
            
            with self.lock:
                self.latest_left_frame = frame_left.copy()
                self.latest_right_frame = frame_right.copy()
            
            return frame_left, frame_right
            
        except Exception as e:
            self.logger.error(f"Error capturing stereo frames: {e}")
            return None, None
    
    def rectify_frames(self, left_frame: np.ndarray, right_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Rectify stereo frames using calibration data.
        
        Args:
            left_frame: Left camera frame
            right_frame: Right camera frame
            
        Returns:
            Tuple of (rectified_left, rectified_right)
        """
        if self.rectification_map_left is None or self.rectification_map_right is None:
            self.logger.warning("No rectification maps available, returning original frames")
            return left_frame, right_frame
        
        try:
            rectified_left = cv2.remap(left_frame, *self.rectification_map_left, cv2.INTER_LINEAR)
            rectified_right = cv2.remap(right_frame, *self.rectification_map_right, cv2.INTER_LINEAR)
            
            return rectified_left, rectified_right
            
        except Exception as e:
            self.logger.error(f"Error rectifying frames: {e}")
            return left_frame, right_frame
    
    def compute_disparity(self, left_frame: np.ndarray, right_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute disparity map from rectified stereo frames.
        
        Args:
            left_frame: Rectified left frame
            right_frame: Rectified right frame
            
        Returns:
            Disparity map or None if failed
        """
        if self.stereo_matcher is None:
            self.logger.error("Stereo matcher not initialized")
            return None
        
        try:
            # Convert to grayscale if needed
            if len(left_frame.shape) == 3:
                left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
                right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
            else:
                left_gray = left_frame
                right_gray = right_frame
            
            # Compute disparity
            disparity = self.stereo_matcher.compute(left_gray, right_gray)
            
            # Apply WLS filter if available
            if self.wls_filter is not None:
                # Create right matcher for WLS filter
                right_matcher = cv2.ximgproc.createRightMatcher(self.stereo_matcher)
                disparity_right = right_matcher.compute(right_gray, left_gray)
                disparity = self.wls_filter.filter(disparity, left_gray, disparity_map_right=disparity_right)
            
            # Convert to float and normalize
            disparity = disparity.astype(np.float32) / 16.0
            
            with self.lock:
                self.latest_disparity_map = disparity.copy()
            
            return disparity
            
        except Exception as e:
            self.logger.error(f"Error computing disparity: {e}")
            return None
    
    def disparity_to_depth(self, disparity_map: np.ndarray) -> Optional[np.ndarray]:
        """
        Convert disparity map to depth map.
        
        Args:
            disparity_map: Disparity map
            
        Returns:
            Depth map in meters or None if failed
        """
        if self.disparity_to_depth_map is None:
            self.logger.error("No disparity-to-depth mapping available")
            return None
        
        try:
            # Avoid division by zero
            valid_disparity = disparity_map > 0
            depth_map = np.zeros_like(disparity_map, dtype=np.float32)
            
            # Use the Q matrix to convert disparity to depth
            # Depth = baseline * focal_length / disparity
            baseline = abs(self.disparity_to_depth_map[3, 2])  # From Q matrix
            focal_length = abs(self.disparity_to_depth_map[2, 3])  # From Q matrix
            
            depth_map[valid_disparity] = (baseline * focal_length) / disparity_map[valid_disparity]
            
            # Clamp unrealistic depth values
            depth_map = np.clip(depth_map, 0.1, 100.0)  # 10cm to 100m
            
            with self.lock:
                self.latest_depth_map = depth_map.copy()
            
            return depth_map
            
        except Exception as e:
            self.logger.error(f"Error converting disparity to depth: {e}")
            return None
    
    def get_depth_at_point(self, x: int, y: int) -> Optional[float]:
        """
        Get depth value at specific pixel coordinates.
        
        Args:
            x: X coordinate (pixel)
            y: Y coordinate (pixel)
            
        Returns:
            Depth in meters or None if not available
        """
        with self.lock:
            if self.latest_depth_map is None:
                return None
            
            try:
                height, width = self.latest_depth_map.shape
                if 0 <= x < width and 0 <= y < height:
                    depth = self.latest_depth_map[y, x]
                    return float(depth) if depth > 0 else None
                else:
                    return None
                    
            except Exception as e:
                self.logger.error(f"Error getting depth at point ({x}, {y}): {e}")
                return None
    
    def process_stereo_frame(self) -> Dict[str, Any]:
        """
        Complete stereo processing pipeline.
        
        Returns:
            Dictionary containing processed frames and depth data
        """
        result = {
            'left_frame': None,
            'right_frame': None,
            'rectified_left': None,
            'rectified_right': None,
            'disparity_map': None,
            'depth_map': None,
            'success': False
        }
        
        try:
            # Capture frames
            left_frame, right_frame = self.capture_stereo_frames()
            if left_frame is None or right_frame is None:
                return result
            
            # Update latest frames for streaming endpoints
            with self.lock:
                self.latest_left_frame = left_frame.copy()
                self.latest_right_frame = right_frame.copy()

            result['left_frame'] = left_frame
            result['right_frame'] = right_frame
            
            # Rectify frames
            rectified_left, rectified_right = self.rectify_frames(left_frame, right_frame)
            result['rectified_left'] = rectified_left
            result['rectified_right'] = rectified_right
            
            # Compute disparity
            disparity_map = self.compute_disparity(rectified_left, rectified_right)
            if disparity_map is not None:
                result['disparity_map'] = disparity_map
                
                # Compute depth
                depth_map = self.disparity_to_depth(disparity_map)
                if depth_map is not None:
                    result['depth_map'] = depth_map
                    result['success'] = True
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in stereo processing pipeline: {e}")
            return result
    
    def get_latest_frames(self) -> Dict[str, Optional[np.ndarray]]:
        """Get the latest captured frames and depth data."""
        with self.lock:
            return {
                'left_frame': self.latest_left_frame.copy() if self.latest_left_frame is not None else None,
                'right_frame': self.latest_right_frame.copy() if self.latest_right_frame is not None else None,
                'depth_map': self.latest_depth_map.copy() if self.latest_depth_map is not None else None,
                'disparity_map': self.latest_disparity_map.copy() if self.latest_disparity_map is not None else None
            }
    
    def release(self):
        """Release camera resources."""
        try:
            if self.left_camera:
                self.left_camera.release()
                self.logger.info("Left camera released")
                
            if self.right_camera:
                self.right_camera.release()
                self.logger.info("Right camera released")
                
        except Exception as e:
            self.logger.error(f"Error releasing cameras: {e}")
    
    def __del__(self):
        """Destructor to ensure cameras are released."""
        self.release()
