#!/usr/bin/env python3
"""
Test JPEG encoding with various frame sizes to find the limit
"""
import cv2
import numpy as np

def test_encoding():
    print("Testing JPEG encoding with various frame sizes...")
    
    # Test different frame sizes
    test_sizes = [
        (640, 480),      # VGA
        (1280, 720),     # HD
        (1920, 1080),    # Full HD
        (3840, 2160),    # 4K
        (4000, 3000),    # High res
        (8000, 6000),    # Very high res
        (16000, 12000),  # Extremely high res
        (32000, 24000),  # Beyond reasonable
        (65000, 48000),  # Near limit
        (65500, 49000),  # At the reported limit
    ]
    
    for width, height in test_sizes:
        print(f"\nTesting {width}x{height}...")
        try:
            # Create test frame
            print(f"  Creating frame...")
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Add some content to make it more realistic
            cv2.putText(frame, f"{width}x{height}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
            cv2.rectangle(frame, (100, 200), (width-100, height-100), (128, 128, 128), 2)
            
            print(f"  Frame created successfully")
            print(f"  Frame shape: {frame.shape}")
            print(f"  Frame size: {frame.size} pixels")
            print(f"  Memory usage: {frame.nbytes / (1024*1024):.1f} MB")
            
            # Try encoding
            print(f"  Attempting JPEG encoding...")
            ret, buffer = cv2.imencode(".jpg", frame)
            
            if ret:
                print(f"  ✓ Encoding successful!")
                print(f"  Buffer size: {len(buffer)} bytes ({len(buffer)/(1024*1024):.1f} MB)")
            else:
                print(f"  ✗ Encoding failed (ret=False)")
                
        except Exception as e:
            print(f"  ✗ Exception during encoding: {e}")
            print(f"  Exception type: {type(e).__name__}")
        
        # Test memory cleanup
        try:
            del frame
        except:
            pass

def test_grayscale_encoding():
    print("\n\nTesting grayscale encoding...")
    
    test_sizes = [
        (640, 480),
        (4000, 3000),
        (65000, 48000),
        (65500, 49000),
    ]
    
    for width, height in test_sizes:
        print(f"\nTesting grayscale {width}x{height}...")
        try:
            # Create grayscale test frame
            frame = np.zeros((height, width), dtype=np.uint8)
            cv2.putText(frame, f"{width}x{height}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, 255, 8)
            
            print(f"  Frame shape: {frame.shape}")
            print(f"  Frame size: {frame.size} pixels")
            
            # Try encoding
            ret, buffer = cv2.imencode(".jpg", frame)
            
            if ret:
                print(f"  ✓ Grayscale encoding successful!")
                print(f"  Buffer size: {len(buffer)} bytes")
            else:
                print(f"  ✗ Grayscale encoding failed")
                
        except Exception as e:
            print(f"  ✗ Exception: {e}")

def test_different_formats():
    print("\n\nTesting different image formats...")
    
    # Create a test frame
    width, height = 1920, 1080
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(frame, "Format Test", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
    
    formats = ['.jpg', '.png', '.bmp', '.tiff']
    
    for fmt in formats:
        try:
            print(f"  Testing {fmt} format...")
            ret, buffer = cv2.imencode(fmt, frame)
            if ret:
                print(f"    ✓ {fmt} encoding successful, buffer size: {len(buffer)} bytes")
            else:
                print(f"    ✗ {fmt} encoding failed")
        except Exception as e:
            print(f"    ✗ {fmt} exception: {e}")

if __name__ == "__main__":
    test_encoding()
    test_grayscale_encoding()
    test_different_formats()