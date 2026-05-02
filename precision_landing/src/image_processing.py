import math
# numpy is no longer needed
# import numpy as np
from typing import Tuple

def pixel_to_angles(
    pixel: Tuple[int, int],
    frame_shape: Tuple[int, int, int],
    fov_deg: Tuple[float, float]
) -> Tuple[float, float]:
    """
    Convert a pixel coordinate in the image to angular offsets (radians) from the camera optical axis.

    Args:
        pixel: (x, y) pixel coordinates (origin at top-left, x right, y down).
        frame_shape: (height, width, channels) of the image.
        fov_deg: (horizontal_fov_deg, vertical_fov_deg) - field of view in degrees.

    Returns:
        (angle_x, angle_y): Tuple of angles in radians.
            angle_x > 0: target is to camera-right (east in image-up-is-north).
            angle_y > 0: target is below image centre (south).
    """
    x, y = pixel
    height, width = frame_shape[:2]
    hfov_deg, vfov_deg = fov_deg

    # Convert FOV to radians
    hfov_rad = math.radians(hfov_deg)
    vfov_rad = math.radians(vfov_deg)

    # Principal point (image center)
    cx = width / 2.0
    cy = height / 2.0

    # Focal lengths in pixels
    # Handle potential division by zero if FOV is 180 degrees or more (though unlikely for cameras)
    if abs(hfov_rad) >= math.pi:
        fx = 0.0 # Or handle as an error/special case
    else:
        fx = (width / 2.0) / math.tan(hfov_rad / 2.0)

    if abs(vfov_rad) >= math.pi:
        fy = 0.0 # Or handle as an error/special case
    else:
        fy = (height / 2.0) / math.tan(vfov_rad / 2.0)

    # Avoid division by zero if focal length is zero
    if fx == 0.0 or fy == 0.0:
        # Cannot calculate angles if focal length is zero (e.g., 180 deg FOV)
        # Return angles indicating center or raise an error
        return 0.0, 0.0 # Or raise ValueError("Cannot calculate angles for 180 deg FOV")


    # Pixel offsets from center
    dx = x - cx
    dy = y - cy

    # Angles: atan2(offset, focal_length)
    angle_x = math.atan2(dx, fx)
    angle_y = math.atan2(dy, fy)

    return angle_x, angle_y

def angles_to_ned_offset(
    angle_x: float,
    angle_y: float,
    altitude: float
) -> Tuple[float, float, float]:
    """
    Convert angular offsets and altitude to the drone's position offset relative
    to the camera in the local NED (North, East, Down) frame.
    Assumes camera is at origin (0,0,0), looking up, top of frame is North.

    Args:
        angle_x: Horizontal angle (radians), >0 is east (camera-right).
        angle_y: Vertical angle (radians), >0 is south (below image center).
        altitude: Altitude of the drone above the camera (metres, positive).

    Returns:
        (drone_north, drone_east, drone_down): Tuple of the drone's position offsets relative to the camera (metres).
            drone_north: Drone's North offset from camera (+N).
            drone_east: Drone's East offset from camera (+E).
            drone_down: Drone's Down offset from camera (+D, should be -altitude).
    """
    # tan(angle) = opposite / adjacent = offset / altitude
    east = math.tan(angle_x) * altitude
    # +angle_y points South (down in image), so tan(angle_y) * altitude gives South offset.
    # North offset is the negative of the South offset.
    north = -math.tan(angle_y) * altitude
    # Drone is 'altitude' meters *above* the camera. In NED frame (origin at camera),
    # the drone's Z coordinate (Down) is negative altitude.
    down = -altitude

    return north, east, down

def get_target_local_offset_ned(
    pixel: Tuple[int, int],
    frame_shape: Tuple[int, int, int],
    fov_deg: Tuple[float, float],
    altitude: float,
    depth_value: float = None,
) -> Tuple[float, float, float, float, float]:
    """
    Calculates the target (camera) position relative to the drone in the
    local NED frame (MAV_FRAME_LOCAL_OFFSET_NED).

    Args:
        pixel: (x, y) pixel coordinates of the target in the image.
        frame_shape: (height, width, channels) of the image.
        fov_deg: (horizontal_fov_deg, vertical_fov_deg) of the camera.
        altitude: Altitude of the drone above the camera (metres, positive).

    Returns:
        (angle_x, angle_y, offset_n, offset_e, offset_d):
            angle_x: Horizontal angle of target relative to camera center (rad).
            angle_y: Vertical angle of target relative to camera center (rad).
            offset_n: Target position offset North relative to drone (m).
            offset_e: Target position offset East relative to drone (m).
            offset_d: Target position offset Down relative to drone (m).
    """
    # 1. Convert pixel coordinates to angles relative to camera center
    angle_x, angle_y = pixel_to_angles(pixel, frame_shape, fov_deg)

    # 2. Calculate drone's position offset relative to the camera in NED frame
    #    (Origin at camera, +N, +E, +D)
    drone_north, drone_east, drone_down = angles_to_ned_offset(
        angle_x, angle_y, altitude
    )
    # drone_down should be -altitude.

    # 3. Calculate the target's position relative to the drone in NED frame
    #    Vector from drone to target = target_pos_ned - drone_pos_ned
    #                               = (0, 0, 0) - (drone_north, drone_east, drone_down)
    #                               = (-drone_north, -drone_east, -drone_down)
    offset_n = -drone_north
    offset_e = -drone_east
    offset_d = -drone_down  # This equals altitude (positive Down)

    return angle_x, angle_y, offset_n, offset_e, offset_d

# Removed get_target_body_frd function
