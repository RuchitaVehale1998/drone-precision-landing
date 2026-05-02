#!/usr/bin/env python3
"""
System diagnostics script to check camera and system status
"""
import subprocess
import sys
import os

def run_command(command, description):
    """Run a system command and display results"""
    print(f"\n=== {description} ===")
    print(f"Command: {command}")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=10)
        if result.stdout:
            print("STDOUT:")
            print(result.stdout)
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        print(f"Return code: {result.returncode}")
    except subprocess.TimeoutExpired:
        print("Command timed out")
    except Exception as e:
        print(f"Error running command: {e}")

def check_python_packages():
    """Check installed Python packages relevant to camera/CV"""
    print("\n=== Python Package Versions ===")
    packages = ['opencv-python', 'numpy', 'picamera2', 'ultralytics', 'psutil']
    
    for package in packages:
        try:
            if package == 'opencv-python':
                import cv2
                print(f"OpenCV: {cv2.__version__}")
            elif package == 'numpy':
                import numpy as np
                print(f"NumPy: {np.__version__}")
            elif package == 'picamera2':
                try:
                    from picamera2 import Picamera2
                    picam = Picamera2()
                    print(f"Picamera2: Available (modes: {len(picam.sensor_modes)})")
                    picam.close()
                except ImportError:
                    print(f"Picamera2: Not available")
                except Exception as e:
                    print(f"Picamera2: Available but error: {e}")
            elif package == 'ultralytics':
                try:
                    from ultralytics import YOLO
                    print(f"Ultralytics: Available")
                except ImportError:
                    print(f"Ultralytics: Not available")
            elif package == 'psutil':
                try:
                    import psutil
                    print(f"psutil: {psutil.__version__}")
                except ImportError:
                    print(f"psutil: Not available")
        except Exception as e:
            print(f"{package}: Error - {e}")

def check_system_info():
    """Check system information"""
    print(f"\n=== System Information ===")
    print(f"Python version: {sys.version}")
    print(f"Platform: {sys.platform}")
    
    try:
        import platform
        print(f"Machine: {platform.machine()}")
        print(f"System: {platform.system()}")
        print(f"Release: {platform.release()}")
    except:
        pass

def main():
    """Run all diagnostics"""
    print("Running system diagnostics for camera issues...")
    
    check_system_info()
    check_python_packages()
    
    # Raspberry Pi specific checks
    if os.path.exists('/opt/vc/bin/vcgencmd'):
        run_command('vcgencmd get_camera', 'Camera Detection (Raspberry Pi)')
        run_command('vcgencmd get_mem arm && vcgencmd get_mem gpu', 'Memory Split (Raspberry Pi)')
        run_command('vcgencmd measure_temp', 'CPU Temperature')
    
    # General system checks
    run_command('free -h', 'Memory Usage')
    run_command('df -h', 'Disk Usage')
    run_command('lsusb', 'USB Devices')
    run_command('dmesg | grep -i camera | tail -10', 'Camera-related kernel messages')
    run_command('dmesg | grep -i error | tail -10', 'Recent kernel errors')
    
    # Check for camera devices
    run_command('ls -la /dev/video*', 'Video Devices')
    run_command('v4l2-ctl --list-devices', 'V4L2 Devices')
    
    # Process information
    run_command('ps aux | grep python', 'Python processes')
    run_command('top -bn1 | head -20', 'System load')
    
    print("\n=== Diagnostics Complete ===")
    print("Please run the test scripts:")
    print("1. python3 test_camera_basic.py")
    print("2. python3 test_encoding.py") 
    print("3. python3 test_minimal_processing.py")

if __name__ == "__main__":
    main()