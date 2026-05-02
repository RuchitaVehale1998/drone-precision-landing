#!/usr/bin/env python3
"""
Run script for YOLOv8 + DeepSORT Drone Tracking
"""

import os
import sys
import argparse
from yolov8_deepsort_local import YOLOv8DeepSORTTracker


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 + DeepSORT Drone Tracking")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--model", default=None, help="Path to YOLOv8 model (.pt). Defaults to best_drone.pt if found.")
    parser.add_argument("--output", default="drone_tracking_output.mp4", help="Output video path (default: drone_tracking_output.mp4)")
    parser.add_argument("--confidence", type=float, default=0.3, help="Detection confidence threshold (default: 0.3)")
    parser.add_argument("--no-display", action="store_true", help="Disable live preview window")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)

    # Resolve model path: use --model flag, else look for best_drone.pt alongside this script
    model_path = args.model
    if model_path is None:
        default_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/best_drone.pt")
        if os.path.exists(default_model):
            model_path = default_model
            print(f"Using model: {default_model}")
        else:
            print("No custom model found, using default YOLOv8n")

    config = {
        "confidence_threshold": args.confidence,
        "max_age": 30,
        "n_init": 3,
        "max_cosine_distance": 0.2,
    }

    print("Initializing tracker...")
    try:
        tracker = YOLOv8DeepSORTTracker(model_path=model_path, **config)
    except Exception as e:
        print(f"Failed to initialize tracker: {e}")
        sys.exit(1)

    print(f"Processing: {args.video}")
    print(f"Output:     {args.output}")
    print("Press 'q' to quit during playback\n")

    try:
        success = tracker.process_video(
            video_path=args.video,
            output_path=args.output,
            display=not args.no_display,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"Error during processing: {e}")
        sys.exit(1)

    if success:
        stats = tracker.get_tracking_stats()
        print(f"\nTracking complete.")
        print(f"  Frames processed:       {stats['frames_processed']}")
        print(f"  Unique drones tracked:  {stats['total_tracks_created']}")
        print(f"  Output saved to:        {args.output}")
        if os.path.exists(args.output):
            size_mb = os.path.getsize(args.output) / (1024 * 1024)
            print(f"  Output file size:       {size_mb:.1f} MB")
    else:
        print("Tracking failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
