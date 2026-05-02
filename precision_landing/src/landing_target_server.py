import threading
import logging
import time
import math
from typing import Optional, Tuple

from pymavlink import mavutil

# Import the updated function
from .image_processing import get_target_local_offset_ned


class LandingTargetServer:
    """
    Publishes LANDING_TARGET MAVLink messages using MAV_FRAME_LOCAL_OFFSET_NED.
    Calculates the target's position (camera center) relative to the drone
    in the North-East-Down frame.
    Assumes a fixed ground camera looking up, with the top of the frame oriented North.
    Listens for altitude updates from the vehicle unless a fixed altitude is provided.
    Uses image_processing module for coordinate transformations.
    """

    def __init__(
        self,
        camera,
        connection_string: str,
        fov_deg: Tuple[float, float],
        publish_hz: float = 10.0,
        fixed_altitude: Optional[float] = None,  # Added fixed_altitude parameter
        mav_id: int = 0,  # Added mav_id parameter for target_num
    ):
        """
        Args:
            camera: Camera object with get_detected_target() method.
            connection_string: MAVLink connection string (e.g., "udpout:127.0.0.1:14550").
            fov_deg: (horizontal_fov_deg, vertical_fov_deg) for the camera.
            publish_hz: Frequency to publish LANDING_TARGET messages. Must be > 0.
            fixed_altitude: If provided, use this altitude (m) instead of listening via MAVLink.
            mav_id: The MAVLink target_num to use for LANDING_TARGET messages.
        """
        self.camera = camera
        self.connection_string = connection_string
        self.fov_deg = fov_deg
        if publish_hz <= 0:
            logging.getLogger("LandingTargetServer").warning(
                f"Invalid publish_hz ({publish_hz}). Setting to 10.0 Hz."
            )
            self.publish_hz = 10.0
        else:
            self.publish_hz = publish_hz
        self._fixed_altitude = fixed_altitude  # Store the fixed altitude
        self._mav_id = mav_id  # Store the MAVLink target_num

        self._mav = None
        self._altitude: Optional[float] = None  # Relative altitude from MAVLink (m)
        self._alt_lock = threading.Lock()  # Lock for MAVLink altitude access
        self._stop_event = threading.Event()
        self._receiver_thread = None
        self._publisher_thread = None

        self._latest_data: dict | None = None
        self._data_lock = threading.Lock()

        self.logger = logging.getLogger("LandingTargetServer")
        self.logger.setLevel(logging.INFO)

    def start(self):
        """Start the MAVLink connection and start publisher/receiver threads."""
        self.logger.info("Starting LandingTargetServer...")
        try:
            # Specify source_system for clarity if needed, e.g., source_system=255
            # Connection is still needed for publishing, even with fixed altitude
            self._mav = mavutil.mavlink_connection(
                self.connection_string, autoreconnect=True
            )
        except Exception as e:
            self.logger.error(f"Failed to establish MAVLink connection: {e}")
            # Allow continuing without connection if fixed altitude is set,
            # but log a warning. Publishing will fail silently later.
            if self._fixed_altitude is None:
                self.logger.error(
                    "Cannot proceed without MAVLink connection when using MAVLink altitude."
                )
                return
            else:
                self.logger.warning(
                    "MAVLink connection failed, but fixed altitude is set. Publishing will likely fail."
                )

        self._stop_event.clear()

        # Wait for heartbeat only if we need the connection for receiving altitude
        # or if the connection was successful.
        if self._mav and self._mav.fd is not None:
            self.logger.info("Waiting for MAVLink heartbeat...")
            if not self._mav.wait_heartbeat(timeout=5):  # Reduced timeout
                self.logger.warning(
                    "MAVLink heartbeat not received. Publishing might fail."
                )
                # Don't exit if fixed altitude is set
                if self._fixed_altitude is None:
                    self.logger.error(
                        "Heartbeat required when using MAVLink altitude. Stopping."
                    )
                    self.stop()
                    return
            else:
                self.logger.info(
                    f"Heartbeat received. Target system: {self._mav.target_system}, component: {self._mav.target_component}"
                )
        elif self._fixed_altitude is None:
            self.logger.error(
                "MAVLink connection failed and is required for altitude updates. Stopping."
            )
            self.stop()
            return

        # Start publisher thread regardless
        self._publisher_thread = threading.Thread(
            target=self._publisher_loop, daemon=True
        )
        self._publisher_thread.start()

        # Only start receiver thread if NOT using fixed altitude
        if self._fixed_altitude is None:
            self.logger.info(
                "Using MAVLink for altitude updates. Starting receiver thread."
            )
            self._receiver_thread = threading.Thread(
                target=self._receiver_loop, daemon=True
            )
            self._receiver_thread.start()
        else:
            self.logger.info(
                f"Using fixed altitude: {self._fixed_altitude:.2f} m. MAVLink altitude updates disabled."
            )

        self.logger.info("LandingTargetServer started.")

    def stop(self):
        """Stop both threads and close the MAVLink connection."""
        self.logger.info("Stopping LandingTargetServer...")
        self._stop_event.set()
        if self._receiver_thread and self._receiver_thread.is_alive():
            self._receiver_thread.join(timeout=2)
        if self._publisher_thread and self._publisher_thread.is_alive():
            self._publisher_thread.join(timeout=2)

        if self._mav:
            try:
                self._mav.close()
                self.logger.info("MAVLink connection closed.")
            except Exception as e:
                self.logger.warning(f"Error closing MAVLink connection: {e}")
        self.logger.info("LandingTargetServer stopped.")

    def _receiver_loop(self):
        """Thread: Listen for altitude messages. Only runs if fixed_altitude is None."""
        self.logger.info("Receiver thread started.")
        while not self._stop_event.is_set():
            # Check if MAVLink connection is still valid
            if not self._mav or self._mav.fd is None:
                self.logger.warning("MAVLink connection lost in receiver loop.")
                time.sleep(5)  # Wait longer before retrying or exiting
                # Re-check connection status after sleep
                if not self._mav or self._mav.fd is None:
                    self.logger.error(
                        "MAVLink connection seems permanently lost. Exiting receiver thread."
                    )
                    break  # Exit thread if connection is gone
                else:
                    continue  # Try receiving again if connection re-established

            try:
                # Listen only for GLOBAL_POSITION_INT (for relative altitude)
                msg = self._mav.recv_match(
                    type="GLOBAL_POSITION_INT",
                    blocking=True,
                    timeout=1,
                    # source_system=self._mav.target_system # Optional: Filter by source system
                )
                if msg is None:
                    # Timeout is normal, just continue
                    continue

                msg_type = msg.get_type()  # Should always be GLOBAL_POSITION_INT now

                with self._alt_lock:
                    if msg_type == "GLOBAL_POSITION_INT":
                        rel_alt_mm = getattr(msg, "relative_alt", None)
                        if rel_alt_mm is not None:
                            # Basic sanity check for altitude value
                            if (
                                rel_alt_mm < -10000 or rel_alt_mm > 1000000
                            ):  # e.g., -10m to 1000m
                                self.logger.warning(
                                    f"Received potentially invalid relative altitude: {rel_alt_mm} mm"
                                )
                            else:
                                self._altitude = rel_alt_mm / 1000.0
                                self.logger.debug(
                                    f"Updated relative altitude via MAVLink: {self._altitude:.2f} m"
                                )
                        else:
                            self.logger.warning(
                                "Received GLOBAL_POSITION_INT without relative_alt field."
                            )
                    # Removed ATTITUDE handling

            except mavutil.mavlink.MAVError as e:
                self.logger.error(f"MAVLink error in receiver thread: {e}")
                time.sleep(2)
            except OSError as e:
                self.logger.error(
                    f"OS error in receiver thread (connection issue?): {e}"
                )
                # Assume connection lost, let the check at the start of the loop handle it
                time.sleep(2)  # Short sleep before loop restarts and checks connection
            except Exception as e:
                self.logger.error(f"Exception in receiver thread: {e}", exc_info=True)
                time.sleep(1)

        self.logger.info("Receiver thread exiting.")

    def _get_latest_altitude(self) -> Optional[float]:
        """Get the latest altitude safely. Returns fixed altitude if set, otherwise MAVLink altitude."""
        if self._fixed_altitude is not None:
            return self._fixed_altitude
        else:
            with self._alt_lock:
                return self._altitude

    def _publisher_loop(self):
        """Thread: Publish LANDING_TARGET messages at publish_hz."""
        self.logger.info("Publisher thread started.")
        rate = 1.0 / self.publish_hz
        last_publish_time = 0

        while not self._stop_event.is_set():
            loop_start_time = time.monotonic()
            try:
                # Get latest detected target from camera
                target_pixel = self.camera.get_detected_target()
                if target_pixel is None:
                    self.logger.debug("No target detected by camera.")
                    # Optional: Send target lost message if MAVLink connection exists
                    if self._mav and self._mav.fd is not None:
                        self._send_landing_target(
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, position_valid=0
                        )
                    else:
                        # Clear latest data if no target and no MAVLink to send "lost" message
                        with self._data_lock:
                            self._latest_data = None
                    time.sleep(rate)  # Wait before next check
                    continue

                # Get frame shape from camera
                frame = getattr(self.camera, "video_frame", None)
                if frame is None:
                    self.logger.warning("No video frame available for shape info.")
                    time.sleep(rate)
                    continue
                frame_shape = frame.shape
                if len(frame_shape) < 2 or frame_shape[0] <= 0 or frame_shape[1] <= 0:
                    self.logger.warning(f"Invalid frame shape received: {frame_shape}")
                    time.sleep(rate)
                    continue

                # Get latest altitude (either fixed or from MAVLink)
                altitude = self._get_latest_altitude()

                if altitude is None or altitude <= 0:
                    # Log differently based on whether fixed altitude is used
                    if self._fixed_altitude is not None:
                        self.logger.warning(
                            f"Fixed altitude is invalid ({altitude}). Skipping publish."
                        )
                    else:
                        self.logger.debug(
                            f"No valid MAVLink altitude available ({altitude}). Skipping publish."
                        )
                    time.sleep(rate)
                    continue
                # Yaw check removed

                # --- Calculate LOCAL_OFFSET_NED using image_processing ---
                try:
                    # Get depth information if available from stereo camera
                    depth_value = None
                    if hasattr(self.camera, 'get_depth_at_target'):
                        depth_value = self.camera.get_depth_at_target()
                        if depth_value is not None:
                            self.logger.debug(f"Using stereo depth: {depth_value:.2f}m")
                            # Use depth value instead of altitude for more accurate positioning
                            altitude = depth_value
                    
                    # Yaw is no longer needed
                    angle_x, angle_y, offset_n, offset_e, offset_d = (
                        get_target_local_offset_ned(
                            target_pixel, frame_shape, self.fov_deg, altitude, depth_value
                        )
                    )
                except Exception as calc_e:
                    self.logger.error(
                        f"Error during local offset calculation: {calc_e}",
                        exc_info=True,
                    )
                    time.sleep(rate)
                    continue
                # --- End Calculation ---

                # Build and send LANDING_TARGET in LOCAL_OFFSET_NED frame
                # Pass altitude as the 'distance' parameter for the message
                # This will only succeed if the MAVLink connection is active
                self._send_landing_target(
                    angle_x,
                    angle_y,
                    altitude,
                    offset_n,
                    offset_e,
                    offset_d,
                    position_valid=1,
                )
                last_publish_time = time.monotonic()

            except Exception as e:
                self.logger.error(f"Exception in publisher thread: {e}", exc_info=True)
                # Avoid busy-looping on persistent errors
                time.sleep(1)

            # Maintain publish rate
            elapsed = time.monotonic() - loop_start_time
            sleep_time = rate - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            elif (
                last_publish_time != 0
                and time.monotonic() - last_publish_time > 2.0 / self.publish_hz
            ):
                self.logger.warning(
                    f"Publisher loop running slower than target rate ({self.publish_hz} Hz). Last publish was {time.monotonic() - last_publish_time:.2f}s ago."
                )

        self.logger.info("Publisher thread exiting.")

    def get_latest(self) -> Optional[dict]:
        """Returns a copy of the most recently published landing target data."""
        with self._data_lock:
            # Return None if no valid data has been calculated/published yet
            return None if self._latest_data is None else self._latest_data.copy()

    def _send_landing_target(
        self,
        angle_x: float,  # Horizontal angle of target relative to camera center (rad)
        angle_y: float,  # Vertical angle of target relative to camera center (rad)
        distance: float,  # Altitude / Distance to target (m)
        offset_n: float,  # Target position offset North relative to drone (m)
        offset_e: float,  # Target position offset East relative to drone (m)
        offset_d: float,  # Target position offset Down relative to drone (m)
        position_valid: int = 1,  # 0 = invalid/lost, 1 = valid
    ):
        """
        Send a LANDING_TARGET message using MAV_FRAME_LOCAL_OFFSET_NED.
        Also updates the internal _latest_data cache.

        Args:
            angle_x: Horizontal angle of target relative to camera center (rad).
            angle_y: Vertical angle of target relative to camera center (rad).
            distance: Distance to target (usually altitude for ground target) (m).
            offset_n: Target position offset North relative to drone (m).
            offset_e: Target position offset East relative to drone (m).
            offset_d: Target position offset Down relative to drone (m).
            position_valid: 0 if target lost, 1 if position fields (x,y,z) are valid.
        """
        # Update internal state first, regardless of MAVLink connection status
        # This ensures get_latest() works even in fixed altitude mode without connection
        current_time = time.time()
        if position_valid == 1:
            with self._data_lock:
                self._latest_data = {
                    "time": current_time,
                    "angle_x": angle_x,
                    "angle_y": angle_y,
                    "altitude": distance,  # Use 'altitude' key consistent with web UI
                    "offset_n": offset_n,
                    "offset_e": offset_e,
                    "offset_d": offset_d,
                }
        else:
            with self._data_lock:
                self._latest_data = None  # Clear data if target is lost

        # Now, attempt to send via MAVLink if connection exists
        if not self._mav or self._mav.fd is None:
            if position_valid == 1:  # Only warn if we had valid data to send
                self.logger.debug(
                    "MAVLink connection not available, cannot send LANDING_TARGET."
                )
            return  # Don't proceed if no connection

        try:
            time_usec = int(current_time * 1e6)
            target_num = self._mav_id
            # *** Use MAV_FRAME_LOCAL_OFFSET_NED ***
            frame = mavutil.mavlink.MAV_FRAME_LOCAL_OFFSET_NED
            size_x = 0.0  # Not used for position-based landing target
            size_y = 0.0  # Not used for position-based landing target
            # x, y, z are position offsets from drone to target in NED frame
            x = offset_n
            y = offset_e
            z = offset_d
            q = [1.0, 0.0, 0.0, 0.0]  # Neutral orientation quaternion
            type_ = (
                mavutil.mavlink.LANDING_TARGET_TYPE_VISION_OTHER
            )  # Generic vision target

            # Log message sending attempt (useful for debugging)
            # Log even if position_valid is 0, to see "target lost" messages being sent
            self.logger.debug(
                f"Sending LANDING_TARGET (LOCAL_OFFSET_NED): time_usec={time_usec}, target_num={target_num}, frame={frame}, "
                f"angle_x={angle_x:.3f}, angle_y={angle_y:.3f}, distance={distance:.2f}, "
                f"size_x={size_x:.2f}, size_y={size_y:.2f}, x(N)={x:.2f}, y(E)={y:.2f}, z(D)={z:.2f}, "
                f"pos_valid={position_valid}"
            )

            self._mav.mav.landing_target_send(
                time_usec,
                target_num,
                frame,
                angle_x,  # Angle of target relative to camera X-axis (rad)
                angle_y,  # Angle of target relative to camera Y-axis (rad)
                distance,  # Distance to target (altitude) (m)
                size_x,  # Optional angular size X (rad)
                size_y,  # Optional angular size Y (rad)
                x,  # Target position offset North from drone (m)
                y,  # Target position offset East from drone (m)
                z,  # Target position offset Down from drone (m)
                q,  # Optional target orientation (quaternion)
                type_,  # Optional target type
            )

        except OSError as e:
            self.logger.error(
                f"OS error sending LANDING_TARGET (connection issue?): {e}"
            )
            # Consider the connection lost, subsequent sends will likely fail until reconnected
            # No need to close the connection here, mavutil handles autoreconnect
        except Exception as e:
            self.logger.error(f"Failed to send LANDING_TARGET: {e}", exc_info=True)


class DebugLandingTargetServer(LandingTargetServer):
    """
    A debug version of LandingTargetServer that sends predefined target locations.
    Initially sends a target at the specified initial position relative to the drone.
    After pressing 'Enter' in the console, it sends a target directly relative
    to the drone's origin (0,0 offset in North-East).
    Altitude is obtained from MAVLink (or fixed_altitude if provided).
    The MAV_FRAME_LOCAL_OFFSET_NED is used, so offsets are relative to the drone.
    """

    def __init__(
        self,
        connection_string: str,
        publish_hz: float = 10.0,
        fixed_altitude: Optional[float] = None,
        mav_id: int = 0,
        initial_offset_n: float = 0.0,
        initial_offset_e: float = -1.0,
        start_invalid: bool = False,
    ):
        """
        Args:
            connection_string: MAVLink connection string.
            publish_hz: Frequency to publish LANDING_TARGET messages.
            fixed_altitude: If provided, use this altitude (m) instead of listening via MAVLink.
            mav_id: The MAVLink target_num to use for LANDING_TARGET messages.
            initial_offset_n: Initial North offset in meters (positive = North).
            initial_offset_e: Initial East offset in meters (positive = East).
            start_invalid: If True, start in invalid mode (position_valid=0) until Enter is pressed.
        """
        # Call parent constructor. Pass None for camera and dummy fov,
        # as _publisher_loop will be overridden and not use them.
        super().__init__(
            camera=None,  # Not used by this debug class
            connection_string=connection_string,
            fov_deg=(0.0, 0.0),  # Not used by this debug class
            publish_hz=publish_hz,
            fixed_altitude=fixed_altitude,
            mav_id=mav_id,
        )
        self.logger = logging.getLogger("DebugLandingTargetServer")
        self.logger.setLevel(logging.INFO)  # Ensure logger level is set
        self._initial_offset_n = initial_offset_n
        self._initial_offset_e = initial_offset_e
        self._start_invalid = start_invalid
        self._send_initial_target = True
        self._is_invalid_mode = start_invalid
        self._debug_input_thread = None
        self._debug_input_stop_event = threading.Event()
        self._last_known_altitude = None

    def _debug_input_listener_loop(self):
        """Thread: Listens for 'Enter' key press to change target behavior."""
        if self._start_invalid:
            self.logger.info(
                "Debug mode active (INVALID): Press 'Enter' in the console to make target valid and switch to (0,0) NE offset."
            )
        else:
            self.logger.info(
                f"Debug mode active: Press 'Enter' in the console (where this server is running) "
                f"to switch landing target from ({self._initial_offset_n:.1f}N, {self._initial_offset_e:.1f}E) to (0,0) NE offset."
            )
        try:
            input()  # Blocks until Enter is pressed or EOF
            if not self._debug_input_stop_event.is_set():
                if self._start_invalid:
                    self.logger.info(
                        "Enter pressed. Debug target now VALID and switching to (0,0) NE offset."
                    )
                    self._is_invalid_mode = False
                else:
                    self.logger.info(
                        "Enter pressed. Debug target switching to (0,0) NE offset."
                    )
                self._send_initial_target = False
            else:
                self.logger.info(
                    "Debug input listener was signalled to stop while waiting for input."
                )
        except EOFError:
            self.logger.info("EOF received on input; debug input listener stopping.")
        except Exception as e:
            if not self._debug_input_stop_event.is_set():
                self.logger.error(
                    f"Exception in debug input listener: {e}", exc_info=True
                )
        finally:
            self.logger.info("Debug input listener thread finished.")

    def start(self):
        """Start the MAVLink connection, publisher, and debug input listener."""
        # Parent start will initialize MAVLink, receiver, and our overridden _publisher_loop
        super().start()

        # Check if the parent's start sequence (which starts our publisher) was successful
        if self._publisher_thread and self._publisher_thread.is_alive():
            self.logger.info("Starting debug input listener thread...")
            self._debug_input_stop_event.clear()
            self._debug_input_thread = threading.Thread(
                target=self._debug_input_listener_loop, daemon=True
            )
            self._debug_input_thread.start()
        else:
            # This case implies super().start() failed to start the publisher thread.
            # The parent class logs errors during its start sequence.
            self.logger.error(
                "Parent server start did not successfully start publisher thread. "
                "Debug input listener will not be started."
            )

    def stop(self):
        """Stop all threads and close the MAVLink connection."""
        self.logger.info("Stopping DebugLandingTargetServer...")
        self._debug_input_stop_event.set()

        # Call parent's stop method. It handles _stop_event for publisher/receiver,
        # joins those threads, and closes MAVLink.
        super().stop()

        # The _debug_input_thread is a daemon. If input() is blocking,
        # it will be terminated when the main program exits.
        # Explicitly joining could hang if input() is active.
        if self._debug_input_thread and self._debug_input_thread.is_alive():
            self.logger.info(
                "Debug input listener thread is a daemon and will terminate if it was waiting on input."
            )
        self.logger.info("DebugLandingTargetServer stop sequence complete.")

    def _publisher_loop(self):
        """Thread: Publish LANDING_TARGET messages with debug values."""
        self.logger.info("Debug Publisher thread started.")
        rate = 1.0 / self.publish_hz
        last_publish_time = 0

        while not self._stop_event.is_set():  # _stop_event is from parent
            loop_start_time = time.monotonic()
            try:
                altitude = self._get_latest_altitude()
                
                # Update last known altitude if we have a valid one
                if altitude is not None and altitude > 0:
                    self._last_known_altitude = altitude

                # Use last known altitude if current is not available
                altitude_to_send = altitude if altitude is not None else self._last_known_altitude
                
                # Check if we're in invalid mode
                if self._is_invalid_mode:
                    self.logger.debug(
                        "Debug: Sending INVALID target (position_valid=0)."
                    )
                    if self._mav and self._mav.fd is not None:
                        self._send_landing_target(
                            0.0, 0.0, altitude_to_send if altitude_to_send else 0.0, 0.0, 0.0, 0.0, position_valid=0
                        )
                    else:
                        with self._data_lock:
                            self._latest_data = None
                    time.sleep(rate)
                    continue

                if altitude is None:
                    self.logger.debug(
                        "No current MAVLink altitude available. Using last known altitude with invalid position."
                    )
                    if self._mav and self._mav.fd is not None:
                        self._send_landing_target(
                            0.0, 0.0, altitude_to_send if altitude_to_send else 0.0, 0.0, 0.0, 0.0, position_valid=0
                        )
                    else:  # Clear internal data if no MAVLink to send "lost"
                        with self._data_lock:
                            self._latest_data = None
                    time.sleep(rate)
                    continue

                if (
                    altitude <= 0
                ):  # Altitude must be positive for meaningful angles/distance
                    self.logger.warning(
                        f"Altitude is not positive ({altitude:.2f}m). Sending invalid target with last known altitude."
                    )
                    if self._mav and self._mav.fd is not None:
                        self._send_landing_target(
                            0.0, 0.0, altitude_to_send if altitude_to_send else 0.0, 0.0, 0.0, 0.0, position_valid=0
                        )
                    else:
                        with self._data_lock:
                            self._latest_data = None
                    time.sleep(rate)
                    continue

                offset_d = 0.0  # Down offset (target on same horizontal plane as drone's origin)
                distance = altitude  # Distance to target is the altitude

                if self._send_initial_target:
                    offset_n = self._initial_offset_n
                    offset_e = self._initial_offset_e
                    self.logger.debug(
                        f"Debug: Sending initial target (N:{offset_n:.1f}, E:{offset_e:.1f}) at altitude {altitude:.2f}m."
                    )
                else:
                    offset_n = 0.0  # North offset
                    offset_e = 0.0  # Directly overhead (East offset = 0)
                    self.logger.debug(
                        f"Debug: Sending target (N:0, E:0) at altitude {altitude:.2f}m."
                    )

                # Calculate camera frame angles based on offsets and altitude.
                # angle_x: Horizontal angular offset from center. Positive to the right. (Corresponds to East)
                # angle_y: Vertical angular offset from center. Positive downwards. (Corresponds to North, if North is "down" in image)
                # For a downward-facing camera where image +X is vehicle +East, image +Y is vehicle +North:
                # angle_x_rad = math.atan2(offset_e, altitude)
                # angle_y_rad = math.atan2(offset_n, altitude)
                # The LANDING_TARGET angles are from the center of the image.
                # If camera X is East, Y is North (looking down):
                angle_x_rad = math.atan2(
                    offset_e, altitude
                )  # Angle for Easting component
                angle_y_rad = math.atan2(
                    offset_n, altitude
                )  # Angle for Northing component

                self._send_landing_target(
                    angle_x_rad,
                    angle_y_rad,
                    distance,  # This is the altitude
                    offset_n,
                    offset_e,
                    offset_d,
                    position_valid=1,
                )
                last_publish_time = time.monotonic()

            except Exception as e:
                self.logger.error(
                    f"Exception in debug publisher thread: {e}", exc_info=True
                )
                time.sleep(1)  # Avoid busy-looping on persistent errors

            # Maintain publish rate
            elapsed = time.monotonic() - loop_start_time
            sleep_time = rate - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            elif (
                last_publish_time != 0
                and time.monotonic() - last_publish_time > 2.0 / self.publish_hz
            ):
                self.logger.warning(
                    f"Debug Publisher loop running slower than target rate ({self.publish_hz} Hz). "
                    f"Last publish was {time.monotonic() - last_publish_time:.2f}s ago."
                )

        self.logger.info("Debug Publisher thread exiting.")
