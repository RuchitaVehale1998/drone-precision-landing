#!/usr/bin/env python3
"""
Basic camera test script to diagnose frame issues
"""
import cv2
import numpy as np
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
    print("Picamera2 import successful")
except ImportError as e:
    PICAMERA2_AVAILABLE = False
    print(f"Picamera2 import failed: {e}")

def test_camera_basic():
    print("Testing basic camera functionality...")
    
    if PICAMERA2_AVAILABLE:
        print("\n=== Testing Picamera2 ===")
        try:
            picam = Picamera2()
            print(f"Camera modes available: {len(picam.sensor_modes)} modes")
            for i, mode in enumerate(picam.sensor_modes[:3]):  # Show first 3 modes
                print(f"  Mode {i}: {mode}")
            
            # Test with default configuration first
            print(f"Using default configuration...")
            picam.start()
            
            # Let camera stabilize
            import time
            time.sleep(2)
            
            # Capture multiple frames to check consistency
            for i in range(3):
                frame = picam.capture_array()
                print(f"Frame {i+1}:")
                print(f"  Shape: {frame.shape}")
                print(f"  Dtype: {frame.dtype}")
                print(f"  Size: {frame.size}")
                print(f"  Min/Max values: {frame.min()}/{frame.max()}")
                
                # Check if frame is valid for encoding
                if len(frame.shape) == 3:
                    height, width, channels = frame.shape
                    print(f"  Dimensions: {width}x{height}x{channels}")
                    if height > 65500 or width > 65500:
                        print(f"  WARNING: Dimensions too large for encoding!")
                elif len(frame.shape) == 2:
                    height, width = frame.shape
                    print(f"  Dimensions: {width}x{height} (grayscale)")
                    if height > 65500 or width > 65500:
                        print(f"  WARNING: Dimensions too large for encoding!")
                else:
                    print(f"  ERROR: Unexpected frame shape!")
                
                # Test basic encoding
                try:
                    ret, buffer = cv2.imencode(".jpg", frame)
                    if ret:
                        print(f"  Encoding: SUCCESS (buffer size: {len(buffer)} bytes)")
                    else:
                        print(f"  Encoding: FAILED")
                except Exception as e:
                    print(f"  Encoding: ERROR - {e}")
                
                print()
            
            picam.stop()
            picam.close()
            print("Picamera2 test completed.")
            
        except Exception as e:
            print(f"Picamera2 error: {e}")
    else:
        print("Picamera2 not available")
    
    print("\n=== Testing OpenCV Camera ===")
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open OpenCV camera")
            return
        
        # Get camera properties
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"Camera properties: {width}x{height} @ {fps}fps")
        
        for i in range(3):
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"Frame {i+1}:")
                print(f"  Shape: {frame.shape}")
                print(f"  Dtype: {frame.dtype}")
                print(f"  Size: {frame.size}")
                print(f"  Min/Max values: {frame.min()}/{frame.max()}")
                
                # Check dimensions
                height, width = frame.shape[:2]
                if height > 65500 or width > 65500:
                    print(f"  WARNING: Dimensions too large for encoding!")
                
                # Test encoding
                try:
                    ret_enc, buffer = cv2.imencode(".jpg", frame)
                    if ret_enc:
                        print(f"  Encoding: SUCCESS (buffer size: {len(buffer)} bytes)")
                    else:
                        print(f"  Encoding: FAILED")
                except Exception as e:
                    print(f"  Encoding: ERROR - {e}")
                
                print()
            else:
                print(f"Failed to capture frame {i+1}")
        
        cap.release()
        print("OpenCV camera test completed.")
        
    except Exception as e:
        print(f"OpenCV camera error: {e}")

if __name__ == "__main__":
    test_camera_basic()