#!/usr/bin/env python3
"""
Complete YOLOv8 + Custom DeepSORT Drone Tracking System
This script integrates YOLOv8 drone detection with a custom DeepSORT tracker
Updated to work with local files
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
import torch
from deepsort_tracker import DeepSORT, Detection, draw_tracks

class YOLOv8DeepSORTTracker:
    """Complete tracking system combining YOLOv8 detection and DeepSORT tracking"""
    
    def __init__(self, 
                 model_path=None,
                 confidence_threshold=0.3,
                 max_age=30,
                 n_init=3,
                 max_cosine_distance=0.2):
        """
        Initialize the tracking system
        
        Args:
            model_path: Path to trained YOLOv8 model
            confidence_threshold: Detection confidence threshold
            max_age: Maximum age of tracks
            n_init: Number of consecutive detections for track confirmation
            max_cosine_distance: Maximum cosine distance for appearance matching
        """
        self.confidence_threshold = confidence_threshold
        
        # Initialize YOLOv8 model
        if model_path and os.path.exists(model_path):
            print(f"Loading custom model from {model_path}")
            self.model = YOLO(model_path)
        else:
            print("Loading default YOLOv8 model")
            self.model = YOLO("yolov8n.pt")
        
        # Initialize DeepSORT tracker
        self.tracker = DeepSORT(
            max_age=max_age,
            n_init=n_init,
            max_cosine_distance=max_cosine_distance
        )
        
        # Statistics
        self.frame_count = 0
        self.total_tracks = 0
        
    def detect_objects(self, frame):
        """
        Detect objects (drones) in frame using YOLOv8
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            List of Detection objects
        """
        # Run YOLOv8 detection - no class filtering to detect all objects
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            imgsz=640,
            verbose=False
        )
        
        detections = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            scores = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy()
            
            for box, score, class_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = box
                
                # Create Detection object
                detection = Detection(
                    bbox=[x1, y1, x2, y2],
                    confidence=score,
                    class_id=int(class_id)
                )
                detections.append(detection)
        
        return detections
    
    def track_frame(self, frame):
        """
        Process single frame for tracking
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            Annotated frame with tracking results
        """
        self.frame_count += 1
        
        # Detect objects (drones)
        detections = self.detect_objects(frame)
        
        # Update tracker
        tracks = self.tracker.update(frame, detections)
        
        # Draw tracking results
        annotated_frame = draw_tracks(frame.copy(), tracks, show_id=True)
        
        # Add frame statistics
        confirmed_tracks = self.tracker.get_confirmed_tracks()
        cv2.putText(annotated_frame, f"Frame: {self.frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Active Tracks: {len(confirmed_tracks)}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Detections: {len(detections)}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return annotated_frame
    
    def draw_detections(self, frame, detections):
        """
        Draw only detection boxes (no tracking info) on the frame.
        """
        for det in detections:
            x1, y1, x2, y2 = [int(x) for x in det.bbox]
            conf = det.confidence
            class_id = det.class_id
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            label = f"Drone {class_id} {conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        return frame
    
    def process_video(self, video_path, output_path=None, detection_output_path=None, display=False):
        """
        Process entire video for tracking and detection-only output
        Args:
            video_path: Path to input video
            output_path: Path to save tracked output video (optional)
            detection_output_path: Path to save detection-only video (optional)
            display: Whether to display video while processing
        Returns:
            Success status
        """
        if not os.path.exists(video_path):
            print(f"Error: Video file not found: {video_path}")
            return False
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video: {video_path}")
            return False
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        out = None
        det_out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if detection_output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            det_out = cv2.VideoWriter(detection_output_path, fourcc, fps, (width, height))
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                detections = self.detect_objects(frame)
                annotated_frame = self.track_frame(frame)
                if out is not None:
                    out.write(annotated_frame)
                if det_out is not None:
                    det_frame = self.draw_detections(frame.copy(), detections)
                    det_out.write(det_frame)
                if display:
                    cv2.imshow('YOLOv8 + DeepSORT Tracking', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                if self.frame_count % 30 == 0:
                    progress = (self.frame_count / total_frames) * 100
                    print(f"Processed {self.frame_count}/{total_frames} frames ({progress:.1f}%)")
            print(f"Processing complete! Processed {self.frame_count} frames")
        except KeyboardInterrupt:
            print("Processing interrupted by user")
        finally:
            cap.release()
            if out is not None:
                out.release()
            if det_out is not None:
                det_out.release()
            if display:
                cv2.destroyAllWindows()
        return True
    
    def get_tracking_stats(self):
        """Get tracking statistics"""
        confirmed_tracks = self.tracker.get_confirmed_tracks()
        return {
            'frames_processed': self.frame_count,
            'active_tracks': len(confirmed_tracks),
            'total_tracks_created': self.tracker.next_id - 1
        }


def main():
    """Main function demonstrating the tracking system"""
    
    # Configuration
    config = {
        'confidence_threshold': 0.3,
        'max_age': 30,
        'n_init': 3,
        'max_cosine_distance': 0.2
    }
    
    # Get current directory (where this script is located)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Local file paths
    model_path = os.path.join(current_dir, "best_drone.pt")
    video_path = os.path.join(current_dir, "IMG_1155 2.MOV")
    output_path = os.path.join(current_dir, "tracked_output.mp4")
    detection_output_path = os.path.join(current_dir, "detection_output.mp4")
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}")
        print("Will use default YOLOv8 model instead")
        model_path = None
    else:
        print(f"✅ Found model file: {model_path}")
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found at {video_path}")
        print("Please make sure 'coverr-construction-work-9214-1080p.mp4' is in the same directory as this script")
        return
    else:
        print(f"✅ Found video file: {video_path}")
    
    # Initialize tracker
    print("🚀 Initializing YOLOv8 + DeepSORT tracker...")
    tracker = YOLOv8DeepSORTTracker(
        model_path=model_path,
        **config
    )
    
    # Process video
    print("🎥 Starting video processing...")
    success = tracker.process_video(
        video_path=video_path,
        output_path=output_path,
        detection_output_path=detection_output_path,
        display=True  # Set to False if you don't want to display
    )
    
    if success:
        print("✅ Video processing completed successfully!")
        
        # Print statistics
        stats = tracker.get_tracking_stats()
        print(f"\n📊 Tracking Statistics:")
        print(f"   • Frames processed: {stats['frames_processed']}")
        print(f"   • Active tracks: {stats['active_tracks']}")
        print(f"   • Total tracks created: {stats['total_tracks_created']}")
        
        if output_path:
            print(f"   • Output saved to: {output_path}")
        if detection_output_path:
            print(f"   • Detection-only output saved to: {detection_output_path}")
    else:
        print("❌ Video processing failed!")


if __name__ == "__main__":
    main()
