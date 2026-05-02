import cv2
import numpy as np
from ultralytics import YOLO

# --- Configuration ---
MOTION_THRESHOLD = 20       # Sensitivity for frame differencing (0-255, lower is more sensitive)
MIN_CONTOUR_AREA = 200      # Minimum pixel area to consider a contour as valid motion (Increased slightly)
def _make_odd(x):
    """Ensure a blur kernel size is odd and >= 1 (OpenCV requires odd kernel sizes)."""
    return x if x % 2 == 1 else x + 1

BLUR_SIZE = (_make_odd(3), _make_odd(3))        # Gaussian blur kernel size (reduced from (11, 11)), now always odd
MIN_AVERAGE_BRIGHTNESS = 120 # Minimum average brightness within a contour (lowered from 180)
BRIGHTNESS_DIRECT_THRESHOLD = 235 # Threshold for direct brightness detection (increased for tighter bounding box)

# --- State ---
# prev_gray managed by Camera class

# Accept detection_mode parameter
def process_frame_for_drone(frame, prev_gray, detection_mode='motion'):
    """
    Processes a single frame based on the specified detection mode.

    Args:
        frame (np.ndarray): The current color frame (BGR format expected).
        prev_gray (np.ndarray or None): The previous frame's grayscale version.
        detection_mode (str): 'motion', 'motion-center', or 'brightness'.

    Returns:
        tuple: A tuple containing:
            - processed_frame (np.ndarray): The original frame with detection drawings.
            - target_coords (tuple or None): (x, y) coordinates of the detected target's center.
            - current_gray (np.ndarray): The grayscale version of the current frame.
    """
    if frame is None:
        return None, None, prev_gray

    processed_frame = frame.copy()
    height, width = frame.shape[:2]
    detected_target_coords = None
    contours = [] # Initialize contours list

    # 1. Convert to Grayscale and Blur
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        # BGR frame, convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif len(frame.shape) == 2 or (len(frame.shape) == 3 and frame.shape[2] == 1):
        # Already grayscale, use as is
        gray = frame if len(frame.shape) == 2 else frame[:, :, 0]
    else:
        raise ValueError(f"Unsupported frame format: shape {frame.shape}")
    # Ensure BLUR_SIZE is always odd (OpenCV requirement)
    blur_size = (_make_odd(BLUR_SIZE[0]), _make_odd(BLUR_SIZE[1]))
    gray = cv2.GaussianBlur(gray, blur_size, 0)
    current_gray = gray

    # 2. Generate Threshold Image and Find Contours based on Mode
    motion_detected_in_frame = False # Relevant mainly for 'motion' mode status text
    thresh = None # Initialize thresh for potential visualization later if needed

    if detection_mode == 'motion':
        # --- New logic: prioritize by brightness, then check for motion overlap ---
        motion_contours = []
        if prev_gray is not None:
            # Calculate difference for motion
            frame_delta = cv2.absdiff(prev_gray, gray)
            _, motion_thresh = cv2.threshold(frame_delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
            motion_thresh = cv2.dilate(motion_thresh, None, iterations=2)
            motion_contours, _ = cv2.findContours(motion_thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Find bright contours
        _, bright_thresh = cv2.threshold(gray, BRIGHTNESS_DIRECT_THRESHOLD, 255, cv2.THRESH_BINARY)
        bright_contours, _ = cv2.findContours(bright_thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Analyze bright contours, sort by brightness
        bright_infos = []
        for contour in bright_contours:
            contour_area = cv2.contourArea(contour)
            if contour_area < MIN_CONTOUR_AREA:
                continue
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
            try:
                mean_brightness = cv2.mean(gray, mask=mask)[0]
            except cv2.error:
                mean_brightness = 0
            if mean_brightness >= MIN_AVERAGE_BRIGHTNESS:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    center_x = int(M["m10"] / M["m00"])
                    center_y = int(M["m01"] / M["m00"])
                else:
                    (x, y, w, h) = cv2.boundingRect(contour)
                    center_x = x + w // 2
                    center_y = y + h // 2
                bright_infos.append((mean_brightness, center_x, center_y, contour))

        # Sort by brightness descending
        bright_infos.sort(reverse=True, key=lambda x: x[0])

        # For each bright contour, check if it overlaps with any motion contour
        detected_target_coords = None
        target_contour = None
        for mean_brightness, center_x, center_y, bright_contour in bright_infos:
            bright_mask = np.zeros_like(gray)
            cv2.drawContours(bright_mask, [bright_contour], -1, 255, thickness=cv2.FILLED)
            for motion_contour in motion_contours:
                motion_mask = np.zeros_like(gray)
                cv2.drawContours(motion_mask, [motion_contour], -1, 255, thickness=cv2.FILLED)
                overlap = cv2.bitwise_and(bright_mask, motion_mask)
                if np.any(overlap):
                    detected_target_coords = (center_x, center_y)
                    target_contour = bright_contour
                    break
            if detected_target_coords is not None:
                break

        # Draw results for the first bright+motion contour found
        if detected_target_coords and target_contour is not None:
            (x, y, w, h) = cv2.boundingRect(target_contour)
            cv2.rectangle(processed_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(processed_frame, detected_target_coords, 5, (0, 0, 255), -1)
            cv2.putText(processed_frame, f"Target: {detected_target_coords}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Overlay x, y, z (depth) near the bounding box (top right)
            z_val = None  # Placeholder, will be set by Camera
            overlay_text = f"x: {detected_target_coords[0]}, y: {detected_target_coords[1]}, z: {z_val} m"
            cv2.putText(processed_frame, overlay_text, (x + w + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        # For status text logic below
        motion_detected_in_frame = len(motion_contours) > 0
        brightest_contour_info = (None, None, None, None)
        if detected_target_coords and target_contour is not None:
            brightest_contour_info = (0, detected_target_coords[0], detected_target_coords[1], target_contour)
        contours = bright_contours

    elif detection_mode == 'motion-center':
        # Find motion contours
        motion_contours = []
        if prev_gray is not None:
            # Calculate difference for motion
            frame_delta = cv2.absdiff(prev_gray, gray)
            _, motion_thresh = cv2.threshold(frame_delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
            motion_thresh = cv2.dilate(motion_thresh, None, iterations=2)
            motion_contours, _ = cv2.findContours(motion_thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            thresh = motion_thresh  # Save for visualization if needed
        
        # Find the largest motion contour that meets the minimum area requirement
        largest_motion_contour = None
        largest_area = 0
        
        for contour in motion_contours:
            contour_area = cv2.contourArea(contour)
            if contour_area > MIN_CONTOUR_AREA and contour_area > largest_area:
                largest_area = contour_area
                largest_motion_contour = contour
        
        # Use the center of the largest motion contour
        if largest_motion_contour is not None:
            # Calculate center using moments
            M = cv2.moments(largest_motion_contour)
            if M["m00"] != 0:
                center_x = int(M["m10"] / M["m00"])
                center_y = int(M["m01"] / M["m00"])
            else:
                # Fallback to bounding box center if moments calculation fails
                (x, y, w, h) = cv2.boundingRect(largest_motion_contour)
                center_x = x + w // 2
                center_y = y + h // 2
            
            detected_target_coords = (center_x, center_y)
            target_contour = largest_motion_contour
            
            # Draw the results
            (x, y, w, h) = cv2.boundingRect(target_contour)
            cv2.rectangle(processed_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(processed_frame, detected_target_coords, 5, (0, 0, 255), -1)
            cv2.putText(processed_frame, f"Target: {detected_target_coords}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Overlay x, y, z (depth) near the bounding box (top right)
            z_val = None  # Placeholder, will be set by Camera
            overlay_text = f"x: {detected_target_coords[0]}, y: {detected_target_coords[1]}, z: {z_val} m"
            cv2.putText(processed_frame, overlay_text, (x + w + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # For status text logic
        motion_detected_in_frame = len(motion_contours) > 0
        brightest_contour_info = (None, None, None, None)
        if detected_target_coords and target_contour is not None:
            brightest_contour_info = (0, detected_target_coords[0], detected_target_coords[1], target_contour)
        contours = motion_contours

    elif detection_mode == 'brightness':
        # Directly threshold the current grayscale frame
        _, thresh = cv2.threshold(gray, BRIGHTNESS_DIRECT_THRESHOLD, 255, cv2.THRESH_BINARY)
        # Find contours on the brightness threshold image
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # In brightness mode, we consider "motion" detected if bright spots are found (for status text consistency)
        motion_detected_in_frame = len(contours) > 0

        # 3. Analyze Contours (as before)
        brightest_contour_info = None # Store (mean_brightness, center_x, center_y, contour)
        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if contour_area < MIN_CONTOUR_AREA:
                continue
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
            try:
                mean_brightness = cv2.mean(gray, mask=mask)[0]
            except cv2.error:
                mean_brightness = 0
            if mean_brightness >= MIN_AVERAGE_BRIGHTNESS:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    center_x = int(M["m10"] / M["m00"])
                    center_y = int(M["m01"] / M["m00"])
                else:
                    (x, y, w, h) = cv2.boundingRect(contour)
                    center_x = x + w // 2
                    center_y = y + h // 2
                if brightest_contour_info is None or mean_brightness > brightest_contour_info[0]:
                    brightest_contour_info = (mean_brightness, center_x, center_y, contour)

        # 4. Draw results for the brightest contour found
        if brightest_contour_info:
            mean_brightness, center_x, center_y, contour = brightest_contour_info
            detected_target_coords = (center_x, center_y)
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(processed_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(processed_frame, detected_target_coords, 5, (0, 0, 255), -1)
            cv2.putText(processed_frame, f"Target: {detected_target_coords}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Overlay x, y, z (depth) near the bounding box (top right)
            z_val = None  # Placeholder, will be set by Camera
            overlay_text = f"x: {detected_target_coords[0]}, y: {detected_target_coords[1]}, z: {z_val} m"
            cv2.putText(processed_frame, overlay_text, (x + w + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    else:
        print(f"Warning: Unknown detection mode '{detection_mode}'. Defaulting to motion.")
        # Fallback to motion detection logic (or handle error differently)
        if prev_gray is not None:
            frame_delta = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(frame_delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=2)
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        brightest_contour_info = None


    # 5. Update Status Text based on findings and mode
    status_text = f"Mode: {detection_mode} | Status: Initializing..."
    status_color = (255, 0, 0) # Blue for init

    # Determine status based on mode and findings
    if detection_mode == 'motion':
        if prev_gray is not None: # Only show status after first frame diff
            if not motion_detected_in_frame:
                status_text = f"Mode: {detection_mode} | Status: No Motion Detected"
                status_color = (255, 255, 0) # Cyan
            elif brightest_contour_info is None:
                status_text = f"Mode: {detection_mode} | Status: Motion Detected, No Bright Target"
                status_color = (0, 255, 255) # Yellow
            else:
                status_text = f"Mode: {detection_mode} | Status: Target Detected"
                status_color = (0, 255, 0) # Green
    elif detection_mode == 'motion-center':
        if prev_gray is not None: # Only show status after first frame diff
            if not motion_detected_in_frame:
                status_text = f"Mode: {detection_mode} | Status: No Motion Detected"
                status_color = (255, 255, 0) # Cyan
            elif detected_target_coords is None:
                status_text = f"Mode: {detection_mode} | Status: Motion Detected, No Valid Target"
                status_color = (0, 255, 255) # Yellow
            else:
                status_text = f"Mode: {detection_mode} | Status: Target Detected"
                status_color = (0, 255, 0) # Green
    elif detection_mode == 'brightness':
         if not contours: # No contours found means nothing met the brightness threshold
             status_text = f"Mode: {detection_mode} | Status: No Bright Objects Found"
             status_color = (255, 255, 0) # Cyan
         elif brightest_contour_info is None:
             # Bright objects found, but none met MIN_AVG_BRIGHTNESS or MIN_AREA
             status_text = f"Mode: {detection_mode} | Status: Bright Objects Found, None Qualified as Target"
             status_color = (0, 255, 255) # Yellow
         else:
             status_text = f"Mode: {detection_mode} | Status: Target Detected"
             status_color = (0, 255, 0) # Green

    cv2.putText(processed_frame, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2) # Slightly smaller font


    return processed_frame, detected_target_coords, current_gray


def process_frame_for_drone_yolo(frame, model, prev_gray=None, confidence_threshold=0.5):
    """
    Processes a single frame using YOLO model for drone detection.

    Args:
        frame (np.ndarray): The current color frame (BGR format expected).
        model (YOLO): The loaded YOLO model for drone detection.
        prev_gray (np.ndarray or None): The previous frame's grayscale version (for compatibility).
        confidence_threshold (float): Minimum confidence threshold for detections.

    Returns:
        tuple: A tuple containing:
            - processed_frame (np.ndarray): The original frame with detection drawings.
            - target_coords (tuple or None): (x, y) coordinates of the detected target's center.
            - current_gray (np.ndarray): The grayscale version of the current frame.
    """
    if frame is None:
        return None, None, prev_gray

    processed_frame = frame.copy()
    height, width = frame.shape[:2]
    detected_target_coords = None
    
    # Convert to grayscale for compatibility with existing code
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        # BGR frame, convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif len(frame.shape) == 2 or (len(frame.shape) == 3 and frame.shape[2] == 1):
        # Already grayscale, use as is
        gray = frame if len(frame.shape) == 2 else frame[:, :, 0]
    else:
        raise ValueError(f"Unsupported frame format: shape {frame.shape}")
    current_gray = gray

    try:
        # Validate frame before YOLO inference
        if frame.size == 0:
            print(f"Warning: Empty frame provided to YOLO, shape: {frame.shape}")
            return processed_frame, None, current_gray
        
        if len(frame.shape) < 2 or frame.shape[0] == 0 or frame.shape[1] == 0:
            print(f"Warning: Invalid frame dimensions for YOLO, shape: {frame.shape}")
            return processed_frame, None, current_gray
        
        # For grayscale frames, convert to BGR for YOLO (which expects color input)
        if len(frame.shape) == 2:
            frame_for_yolo = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif len(frame.shape) == 3 and frame.shape[2] == 1:
            frame_for_yolo = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        else:
            frame_for_yolo = frame
        
        # Run YOLO inference
        results = model(frame_for_yolo, verbose=False)
        
        # Process results
        best_detection = None
        best_confidence = 0
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get confidence and class
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    
                    # Only consider detections above confidence threshold
                    if confidence >= confidence_threshold:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        
                        # Calculate center
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        
                        # Keep track of the best detection (highest confidence)
                        if confidence > best_confidence:
                            best_confidence = confidence
                            best_detection = {
                                'bbox': (x1, y1, x2, y2),
                                'center': (center_x, center_y),
                                'confidence': confidence,
                                'class_id': class_id,
                                'class_name': model.names[class_id] if hasattr(model, 'names') else f'class_{class_id}'
                            }
        
        # Draw the best detection
        if best_detection:
            x1, y1, x2, y2 = best_detection['bbox']
            center_x, center_y = best_detection['center']
            confidence = best_detection['confidence']
            class_name = best_detection['class_name']
            
            detected_target_coords = (center_x, center_y)
            
            # Draw bounding box
            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(processed_frame, detected_target_coords, 5, (0, 0, 255), -1)
            
            # Draw label with confidence
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(processed_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw target coordinates
            cv2.putText(processed_frame, f"Target: {detected_target_coords}", (x1, y2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Overlay x, y, z (depth) near the bounding box (top right)
            z_val = None  # Placeholder, will be set by Camera
            overlay_text = f"x: {detected_target_coords[0]}, y: {detected_target_coords[1]}, z: {z_val} m"
            cv2.putText(processed_frame, overlay_text, (x2 + 10, y1),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    except Exception as e:
        print(f"YOLO detection error: {e}")
    
    # Update status text
    status_text = "Mode: YOLO | Status: "
    status_color = (255, 0, 0)  # Blue for default
    
    if detected_target_coords:
        status_text += f"Target Detected (conf: {best_confidence:.2f})"
        status_color = (0, 255, 0)  # Green
    else:
        status_text += "No Target Detected"
        status_color = (0, 255, 255)  # Yellow
    
    cv2.putText(processed_frame, status_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    return processed_frame, detected_target_coords, current_gray
