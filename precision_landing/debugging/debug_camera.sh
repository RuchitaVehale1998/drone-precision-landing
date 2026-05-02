#!/bin/bash

echo "==================================="
echo "Camera Debugging Script"
echo "==================================="
echo ""

# Make scripts executable
chmod +x test_camera_basic.py
chmod +x test_encoding.py
chmod +x test_minimal_processing.py
chmod +x run_diagnostics.py

echo "Step 1: Running system diagnostics..."
python3 run_diagnostics.py > diagnostics_output.txt 2>&1
echo "Diagnostics saved to diagnostics_output.txt"
echo ""

echo "Step 2: Testing basic camera functionality..."
python3 test_camera_basic.py > camera_basic_output.txt 2>&1
echo "Basic camera test results saved to camera_basic_output.txt"
echo ""

echo "Step 3: Testing JPEG encoding limits..."
python3 test_encoding.py > encoding_output.txt 2>&1
echo "Encoding test results saved to encoding_output.txt"
echo ""

echo "Step 4: Testing picamera2 specifically..."
python3 test_picamera2_only.py > picamera2_test_output.txt 2>&1
echo "Picamera2 test results saved to picamera2_test_output.txt"
echo ""

echo "Step 5: Testing minimal processing..."
python3 test_minimal_processing.py > minimal_processing_output.txt 2>&1
echo "Minimal processing test results saved to minimal_processing_output.txt"
echo ""

echo "==================================="
echo "All tests completed!"
echo "==================================="
echo ""
echo "Output files created:"
echo "- diagnostics_output.txt"
echo "- camera_basic_output.txt"
echo "- encoding_output.txt"
echo "- picamera2_test_output.txt"
echo "- minimal_processing_output.txt"
echo ""
echo "Please review these files for debugging information."
echo "Look for:"
echo "- Frame dimensions that seem unusually large"
echo "- Error messages about encoding failures"
echo "- Memory usage patterns"
echo "- Camera configuration issues"
echo ""