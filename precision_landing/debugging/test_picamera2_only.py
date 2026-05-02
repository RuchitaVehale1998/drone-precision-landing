#!/usr/bin/env python3
"""
Test picamera2 specifically to see if it resolves the frame dimension issues
"""
import cv2
import time
import numpy as np

try:
    from picamera2 import Picamera2
    print("✓ Picamera2 imported successfully")
except ImportError as e:
    print(f"✗ Picamera2 import failed: {e}")
    exit(1)

def test_picamera2():
    print("\n=== Testing Picamera2 Camera ===")
    
    try:
        # Initialize camera
        picam = Picamera2()
        print(f"Camera initialized successfully")
        
        # Show available sensor modes
        print(f"\nAvailable sensor modes: {len(picam.sensor_modes)}")
        for i, mode in enumerate(picam.sensor_modes):
            print(f"  Mode {i}: {mode}")
        
        # Test different configurations
        configs_to_test = [
            ("Default", None),
            ("Preview", picam.create_preview_configuration()),
            ("Still", picam.create_still_configuration()),
        ]
        
        for config_name, config in configs_to_test:
            print(f"\n--- Testing {config_name} Configuration ---")
            
            try:
                if config:
                    print(f"Configuration: {config}")
                    picam.configure(config)
                else:
                    print("Using default configuration")
                
                # Start camera
                picam.start()
                print("Camera started")
                
                # Let camera stabilize
                time.sleep(2)
                print("Camera stabilized")
                
                # Capture and test multiple frames
                for frame_num in range(3):
                    try:
                        frame = picam.capture_array()
                        
                        print(f"\nFrame {frame_num + 1}:")
                        print(f"  Shape: {frame.shape}")
                        print(f"  Dtype: {frame.dtype}")
                        print(f"  Size: {frame.size}")
                        print(f"  Memory: {frame.nbytes / (1024*1024):.2f} MB")
                        
                        if len(frame.shape) >= 2:
                            height, width = frame.shape[:2]
                            channels = frame.shape[2] if len(frame.shape) == 3 else 1
                            print(f"  Dimensions: {width}x{height} ({channels} channels)")
                            
                            # Check if dimensions are reasonable
                            if height > 0 and width > 0 and height < 65000 and width < 65000:
                                print(f"  ✓ Frame dimensions look good")
                                
                                # Test encoding
                                try:
                                    ret, buffer = cv2.imencode(".jpg", frame)
                                    if ret:
                                        print(f"  ✓ JPEG encoding successful: {len(buffer)} bytes")
                                    else:
                                        print(f"  ✗ JPEG encoding failed")
                                except Exception as e:
                                    print(f"  ✗ JPEG encoding exception: {e}")
                            else:
                                print(f"  ✗ Frame dimensions look problematic")
                        else:
                            print(f"  ✗ Unexpected frame shape")
                        
                        # Check data integrity
                        try:
                            min_val, max_val = frame.min(), frame.max()
                            print(f"  Value range: {min_val} to {max_val}")
                            
                            if min_val == max_val == 0:
                                print(f"  ⚠ Warning: All-zero frame")
                            elif min_val == max_val:
                                print(f"  ⚠ Warning: All pixels same value")
                            else:
                                print(f"  ✓ Frame has varying pixel values")
                                
                        except Exception as e:
                            print(f"  ✗ Error checking pixel values: {e}")
                        
                        time.sleep(0.5)
                        
                    except Exception as e:
                        print(f"  ✗ Frame capture {frame_num + 1} failed: {e}")
                
                picam.stop()
                print(f"{config_name} configuration test completed")
                
            except Exception as e:
                print(f"✗ {config_name} configuration failed: {e}")
                try:
                    picam.stop()
                except:
                    pass
        
        picam.close()
        print("\nPicamera2 testing completed successfully")
        
    except Exception as e:
        print(f"✗ Picamera2 setup failed: {e}")

def test_vs_opencv():
    print("\n=== Comparison: Picamera2 vs OpenCV ===")
    
    # Test Picamera2
    print("\nPicamera2 single frame test:")
    try:
        picam = Picamera2()
        picam.start()
        time.sleep(2)
        frame = picam.capture_array()
        print(f"  Picamera2 frame shape: {frame.shape}")
        picam.stop()
        picam.close()
    except Exception as e:
        print(f"  Picamera2 failed: {e}")
    
    # Test OpenCV
    print("\nOpenCV single frame test:")
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"  OpenCV frame shape: {frame.shape}")
            else:
                print(f"  OpenCV capture failed")
        else:
            print(f"  OpenCV camera not opened")
        cap.release()
    except Exception as e:
        print(f"  OpenCV failed: {e}")

if __name__ == "__main__":
    test_picamera2()
    test_vs_opencv()
    
    print("\n" + "="*50)
    print("Test completed!")
    print("If picamera2 shows proper frame dimensions (like 640x480x3)")
    print("but OpenCV shows malformed dimensions (like 1x921600),")
    print("then using picamera2 should fix your encoding issues.")
    print("="*50)