#!/usr/bin/env python3
"""
Minimal camera processing test to isolate frame corruption issues
"""
import cv2
import time
import numpy as np
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
    print("Picamera2 available for testing")
except ImportError as e:
    PICAMERA2_AVAILABLE = False
    print(f"Picamera2 not available: {e}")

def validate_frame(frame, context=""):
    """Validate frame and log detailed information"""
    if frame is None:
        print(f"{context}: Frame is None")
        return False
    
    print(f"{context}: Frame validation:")
    print(f"  Shape: {frame.shape}")
    print(f"  Dtype: {frame.dtype}")
    print(f"  Size: {frame.size}")
    print(f"  Memory: {frame.nbytes / (1024*1024):.2f} MB")
    
    if hasattr(frame, 'flags'):
        print(f"  Contiguous: {frame.flags.c_contiguous}")
        print(f"  Writeable: {frame.flags.writeable}")
    
    if len(frame.shape) not in [2, 3]:
        print(f"  ERROR: Invalid frame dimensions")
        return False
    
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        print(f"  ERROR: Invalid frame size")
        return False
    
    if height > 65000 or width > 65000:
        print(f"  WARNING: Frame too large for processing ({width}x{height})")
        return False
    
    # Check for reasonable values
    if len(frame.shape) == 3:
        channels = frame.shape[2]
        print(f"  Channels: {channels}")
        if channels not in [1, 3, 4]:
            print(f"  WARNING: Unusual number of channels")
    
    # Check data range
    try:
        min_val, max_val = frame.min(), frame.max()
        print(f"  Value range: {min_val} to {max_val}")
        
        # Check for suspicious values
        if frame.dtype == np.uint8 and (min_val < 0 or max_val > 255):
            print(f"  WARNING: Values outside uint8 range")
        
        # Check for all-zero or all-same frames
        if min_val == max_val:
            print(f"  WARNING: All pixels have same value ({min_val})")
        
    except Exception as e:
        print(f"  ERROR: Could not check value range: {e}")
        return False
    
    print(f"  ✓ Frame appears valid")
    return True

def test_picamera2_minimal():
    """Test Picamera2 with minimal processing"""
    if not PICAMERA2_AVAILABLE:
        print("Picamera2 not available")
        return
    
    print("=== Testing Picamera2 Minimal Processing ===")
    
    try:
        picam = Picamera2()
        print(f"Available sensor modes: {picam.sensor_modes}")
        
        # Try different configurations
        configs = [
            None,  # Default config
            picam.create_preview_configuration(),
            picam.create_still_configuration(),
        ]
        
        for i, config in enumerate(configs):
            print(f"\n--- Configuration {i+1} ---")
            if config:
                print(f"Config: {config}")
                picam.configure(config)
            
            picam.start()
            time.sleep(2)  # Let camera settle
            
            # Capture multiple frames
            for frame_num in range(5):
                print(f"\nFrame {frame_num + 1}:")
                
                try:
                    frame = picam.capture_array()
                    
                    if not validate_frame(frame, f"Picamera2-Config{i+1}"):
                        continue
                    
                    # Test basic operations
                    try:
                        # Test color conversion if needed
                        if len(frame.shape) == 3 and frame.shape[2] == 3:
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            print(f"  Color conversion successful: {gray.shape}")
                        elif len(frame.shape) == 2:
                            print(f"  Already grayscale")
                        
                        # Test encoding
                        ret, buffer = cv2.imencode(".jpg", frame)
                        if ret:
                            print(f"  Encoding successful: {len(buffer)} bytes")
                        else:
                            print(f"  Encoding failed")
                        
                    except Exception as e:
                        print(f"  Processing error: {e}")
                    
                    time.sleep(0.5)
                    
                except Exception as e:
                    print(f"  Capture error: {e}")
            
            picam.stop()
        
        picam.close()
        
    except Exception as e:
        print(f"Picamera2 setup error: {e}")

def test_opencv_minimal():
    """Test OpenCV camera with minimal processing"""
    print("\n=== Testing OpenCV Minimal Processing ===")
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open OpenCV camera")
            return
        
        # Get and display properties
        properties = {
            'width': cv2.CAP_PROP_FRAME_WIDTH,
            'height': cv2.CAP_PROP_FRAME_HEIGHT,
            'fps': cv2.CAP_PROP_FPS,
            'format': cv2.CAP_PROP_FORMAT,
            'fourcc': cv2.CAP_PROP_FOURCC,
        }
        
        print("Camera properties:")
        for name, prop in properties.items():
            value = cap.get(prop)
            print(f"  {name}: {value}")
        
        # Try different resolutions
        resolutions = [
            (640, 480),
            (1280, 720),
            (1920, 1080),
        ]
        
        for width, height in resolutions:
            print(f"\n--- Testing resolution {width}x{height} ---")
            
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            # Let camera adjust
            time.sleep(1)
            
            # Capture frames
            for frame_num in range(3):
                ret, frame = cap.read()
                
                if not ret or frame is None:
                    print(f"  Frame {frame_num + 1}: Capture failed")
                    continue
                
                print(f"\nFrame {frame_num + 1}:")
                if validate_frame(frame, f"OpenCV-{width}x{height}"):
                    try:
                        # Test encoding
                        ret_enc, buffer = cv2.imencode(".jpg", frame)
                        if ret_enc:
                            print(f"  Encoding successful: {len(buffer)} bytes")
                        else:
                            print(f"  Encoding failed")
                    except Exception as e:
                        print(f"  Encoding error: {e}")
                
                time.sleep(0.2)
        
        cap.release()
        
    except Exception as e:
        print(f"OpenCV camera error: {e}")

def test_memory_usage():
    """Test memory usage patterns"""
    print("\n=== Testing Memory Usage ===")
    
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    
    print(f"Initial memory usage: {process.memory_info().rss / (1024*1024):.1f} MB")
    
    # Create frames of different sizes and monitor memory
    sizes = [(640, 480), (1920, 1080), (4000, 3000)]
    
    for width, height in sizes:
        print(f"\nCreating {width}x{height} frame...")
        
        mem_before = process.memory_info().rss / (1024*1024)
        
        try:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            mem_after = process.memory_info().rss / (1024*1024)
            
            print(f"  Memory before: {mem_before:.1f} MB")
            print(f"  Memory after: {mem_after:.1f} MB")
            print(f"  Memory increase: {mem_after - mem_before:.1f} MB")
            print(f"  Expected frame size: {frame.nbytes / (1024*1024):.1f} MB")
            
            # Clean up
            del frame
            
        except Exception as e:
            print(f"  Error creating frame: {e}")

if __name__ == "__main__":
    test_picamera2_minimal()
    test_opencv_minimal()
    test_memory_usage()