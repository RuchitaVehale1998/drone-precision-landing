#!/usr/bin/env python3
"""
Test script for stereo camera functionality
"""

import cv2
import numpy as np
import time
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_camera_access():
    """Test if cameras are accessible"""
    logger.info("Testing camera access...")
    
    cameras_found = []
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                cameras_found.append(i)
                logger.info(f"✓ Camera {i} is working - Frame shape: {frame.shape}")
            else:
                logger.info(f"✗ Camera {i} opened but no frame")
        else:
            logger.info(f"✗ Camera {i} failed to open")
        cap.release()
    
    return cameras_found

def test_stereo_capture(left_id=0, right_id=1):
    """Test capturing from two cameras simultaneously"""
    logger.info(f"Testing stereo capture with cameras {left_id} and {right_id}...")
    
    left_cap = cv2.VideoCapture(left_id)
    right_cap = cv2.VideoCapture(right_id)
    
    if not left_cap.isOpened() or not right_cap.isOpened():
        logger.error("Failed to open one or both cameras")
        return False
    
    # Set properties
    for cap in [left_cap, right_cap]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    
    logger.info("Press 'q' to quit, 'c' to capture a frame pair")
    
    frame_count = 0
    while True:
        ret_left, frame_left = left_cap.read()
        ret_right, frame_right = right_cap.read()
        
        if not ret_left or not ret_right:
            logger.warning("Failed to capture from one or both cameras")
            continue
        
        # Resize frames for display
        frame_left_small = cv2.resize(frame_left, (320, 240))
        frame_right_small = cv2.resize(frame_right, (320, 240))
        
        # Create side-by-side display
        combined = np.hstack((frame_left_small, frame_right_small))
        
        # Add labels
        cv2.putText(combined, "Left Camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, "Right Camera", (330, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, "Press 'q' to quit, 'c' to capture", (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Stereo Camera Test', combined)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Save captured frames
            cv2.imwrite(f'test_left_{frame_count:03d}.jpg', frame_left)
            cv2.imwrite(f'test_right_{frame_count:03d}.jpg', frame_right)
            logger.info(f"Saved frame pair {frame_count}")
            frame_count += 1
    
    left_cap.release()
    right_cap.release()
    cv2.destroyAllWindows()
    
    return True

def test_simulated_stereo(camera_id):
    """Test stereo functionality using a single camera (simulated)"""
    logger.info(f"Testing simulated stereo with camera {camera_id}...")
    
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        logger.error("Failed to open camera")
        return False
    
    # Set properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    logger.info("Press 'q' to quit, 's' to test stereo processing")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to capture frame")
            continue
        
        # Simulate stereo by creating left and right views
        height, width = frame.shape[:2]
        left_frame = frame[:, :width//2]  # Left half
        right_frame = frame[:, width//2:]  # Right half
        
        # Resize to same size
        left_frame = cv2.resize(left_frame, (320, 240))
        right_frame = cv2.resize(right_frame, (320, 240))
        
        # Create side-by-side display
        combined = np.hstack((left_frame, right_frame))
        
        # Add labels
        cv2.putText(combined, "Simulated Left", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, "Simulated Right", (330, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, "Press 'q' to quit, 's' to test stereo", (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Simulated Stereo Test', combined)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Test stereo processing with simulated data
            logger.info("Testing stereo processing...")
            try:
                from src.stereo_camera import StereoCamera
                
                # Create mock stereo processing
                stereo = StereoCamera(left_camera_id=camera_id, right_camera_id=camera_id)
                
                # This will likely fail gracefully, but tests the import
                result = stereo.process_stereo_frame()
                logger.info(f"Stereo processing result: {result['success']}")
                
                stereo.release()
            except Exception as e:
                logger.info(f"Stereo processing test completed (expected error): {e}")
    
    cap.release()
    cv2.destroyAllWindows()
    return True

def test_stereo_module():
    """Test the stereo camera module"""
    try:
        from src.stereo_camera import StereoCamera
        logger.info("✓ Stereo camera module imported successfully")
        
        # Test initialization (might fail if cameras not available)
        try:
            stereo = StereoCamera(left_camera_id=0, right_camera_id=1)
            logger.info("✓ Stereo camera initialized")
            
            # Test capture
            result = stereo.process_stereo_frame()
            if result['success']:
                logger.info("✓ Stereo processing successful")
                if result['depth_map'] is not None:
                    logger.info(f"✓ Depth map generated - Shape: {result['depth_map'].shape}")
                else:
                    logger.info("⚠ Depth map is None (expected without calibration)")
            else:
                logger.info("⚠ Stereo processing failed (expected without calibration)")
            
            stereo.release()
            return True
            
        except Exception as e:
            logger.error(f"Stereo camera test failed: {e}")
            return False
            
    except ImportError as e:
        logger.error(f"Failed to import stereo camera module: {e}")
        return False

def main():
    logger.info("=== Stereo Camera Test Suite ===")
    
    # Test 1: Camera access
    cameras = test_camera_access()
    if len(cameras) < 2:
        logger.error("Need at least 2 cameras for stereo vision")
        logger.info(f"Available cameras: {cameras}")
        
        # For testing with single camera, we can simulate stereo
        if len(cameras) == 1:
            logger.info("Testing with simulated stereo using single camera...")
            test_simulated_stereo(cameras[0])
        return
    
    logger.info(f"Found {len(cameras)} working cameras: {cameras}")
    
    # Test 2: Stereo module
    test_stereo_module()
    
    # Test 3: Manual stereo capture (optional)
    response = input("\nDo you want to test live stereo capture? (y/n): ")
    if response.lower() == 'y':
        test_stereo_capture(cameras[0], cameras[1] if len(cameras) > 1 else cameras[0])

if __name__ == "__main__":
    main()
