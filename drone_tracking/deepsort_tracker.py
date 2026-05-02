import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import os


class FeatureExtractor(nn.Module):
    """Simple CNN feature extractor for appearance features"""
    def __init__(self, feature_dim=128):
        super(FeatureExtractor, self).__init__()
        self.feature_dim = feature_dim
        
        # Simple CNN architecture
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Adaptive pooling to handle different input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 2))
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 2, 256)
        self.fc2 = nn.Linear(256, feature_dim)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        
        x = F.relu(self.conv4(x))
        x = self.adaptive_pool(x)
        
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        # L2 normalization
        x = F.normalize(x, p=2, dim=1)
        
        return x


class KalmanFilter:
    """Kalman filter for tracking object motion"""
    def __init__(self):
        # State transition matrix (constant velocity model)
        self.F = np.array([[1, 0, 0, 0, 1, 0, 0, 0],
                          [0, 1, 0, 0, 0, 1, 0, 0],
                          [0, 0, 1, 0, 0, 0, 1, 0],
                          [0, 0, 0, 1, 0, 0, 0, 1],
                          [0, 0, 0, 0, 1, 0, 0, 0],
                          [0, 0, 0, 0, 0, 1, 0, 0],
                          [0, 0, 0, 0, 0, 0, 1, 0],
                          [0, 0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
        
        # Measurement matrix
        self.H = np.array([[1, 0, 0, 0, 0, 0, 0, 0],
                          [0, 1, 0, 0, 0, 0, 0, 0],
                          [0, 0, 1, 0, 0, 0, 0, 0],
                          [0, 0, 0, 1, 0, 0, 0, 0]], dtype=np.float32)
        
        # Process noise covariance
        self.Q = np.eye(8, dtype=np.float32) * 0.01
        
        # Measurement noise covariance
        self.R = np.eye(4, dtype=np.float32) * 0.1
        
        # Initial state covariance
        self.P = np.eye(8, dtype=np.float32) * 1000
        
        # Initial state
        self.x = np.zeros((8, 1), dtype=np.float32)
        
    def predict(self):
        """Predict next state"""
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x[:4].flatten()
    
    def update(self, measurement):
        """Update state with measurement"""
        measurement = np.array(measurement, dtype=np.float32).reshape(-1, 1)
        
        # Innovation
        y = measurement - np.dot(self.H, self.x)
        
        # Innovation covariance
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        
        # Kalman gain
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        # Update state
        self.x = self.x + np.dot(K, y)
        
        # Update covariance
        I = np.eye(8, dtype=np.float32)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)
        
        return self.x[:4].flatten()
    
    def initiate(self, measurement):
        """Initialize filter with first measurement"""
        self.x[:4] = np.array(measurement, dtype=np.float32).reshape(-1, 1)
        self.x[4:] = 0  # Initial velocity is zero


class Track:
    """Individual track representation"""
    def __init__(self, detection, track_id, max_age=30, n_init=3):
        self.track_id = track_id
        self.max_age = max_age
        self.n_init = n_init
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 1
        self.state = 'tentative'  # 'tentative', 'confirmed', 'deleted'
        
        # Initialize Kalman filter
        self.kf = KalmanFilter()
        self.kf.initiate(self._detection_to_xyah(detection))
        
        # Feature history for appearance matching
        self.features = []
        if hasattr(detection, 'feature'):
            self.features.append(detection.feature)
        
        # Store detection info
        self.detection = detection
        
    def _detection_to_xyah(self, detection):
        """Convert detection to [x, y, a, h] format"""
        bbox = detection.bbox
        x = (bbox[0] + bbox[2]) / 2.0
        y = (bbox[1] + bbox[3]) / 2.0
        a = (bbox[2] - bbox[0]) / (bbox[3] - bbox[1])
        h = bbox[3] - bbox[1]
        return [x, y, a, h]
    
    def predict(self):
        """Predict next position using Kalman filter"""
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        
    def update(self, detection):
        """Update track with new detection"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        
        # Update Kalman filter
        self.kf.update(self._detection_to_xyah(detection))
        
        # Update features
        if hasattr(detection, 'feature'):
            self.features.append(detection.feature)
            # Keep only recent features
            if len(self.features) > 100:
                self.features = self.features[-100:]
        
        # Update state
        if self.state == 'tentative' and self.hits >= self.n_init:
            self.state = 'confirmed'
        
        self.detection = detection
        
    def mark_missed(self):
        """Mark track as missed"""
        if self.state == 'tentative':
            self.state = 'deleted'
        elif self.time_since_update > self.max_age:
            self.state = 'deleted'
            
    def is_confirmed(self):
        """Check if track is confirmed"""
        return self.state == 'confirmed'
    
    def is_deleted(self):
        """Check if track is deleted"""
        return self.state == 'deleted'
    
    def is_tentative(self):
        """Check if track is tentative"""
        return self.state == 'tentative'
    
    def to_tlbr(self):
        """Get current bounding box in [x1, y1, x2, y2] format"""
        state = self.kf.x[:4].flatten()
        x, y, a, h = state
        w = a * h
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return [x1, y1, x2, y2]


class Detection:
    """Detection representation"""
    def __init__(self, bbox, confidence, class_id=None, feature=None):
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.confidence = confidence
        self.class_id = class_id
        self.feature = feature


class DeepSORT:
    """Main DeepSORT tracker class"""
    def __init__(self, max_age=30, n_init=3, max_cosine_distance=0.2, nn_budget=100):
        self.max_age = max_age
        self.n_init = n_init
        self.max_cosine_distance = max_cosine_distance
        self.nn_budget = nn_budget
        
        self.tracks = []
        self.next_id = 1
        
        # Initialize feature extractor
        self.feature_extractor = FeatureExtractor()
        self.feature_extractor.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def extract_features(self, image, bboxes):
        """Extract appearance features from detections"""
        features = []
        h_img, w_img = image.shape[:2]
        
        for bbox in bboxes:
            x1, y1, x2, y2 = [int(x) for x in bbox]
            
            # Clamp bounding box coordinates to image dimensions
            x1 = max(0, min(x1, w_img-1))
            x2 = max(0, min(x2, w_img-1))
            y1 = max(0, min(y1, h_img-1))
            y2 = max(0, min(y2, h_img-1))
            
            # Extract crop
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0 or x1 >= x2 or y1 >= y2:
                features.append(np.zeros(128))
                continue
                
            # Preprocess
            crop_tensor = self.transform(crop).unsqueeze(0)
            
            # Extract features
            with torch.no_grad():
                feature = self.feature_extractor(crop_tensor)
                features.append(feature.numpy().flatten())
        
        return features
    
    def _cosine_distance(self, a, b):
        """Calculate cosine distance between two feature vectors"""
        return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def _iou(self, bbox1, bbox2):
        """Calculate IoU between two bounding boxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
            
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        return intersection / (area1 + area2 - intersection)
    
    def _associate_detections_to_tracks(self, detections, tracks):
        """Associate detections to tracks using appearance and motion"""
        if len(tracks) == 0:
            return [], list(range(len(detections))), []
        
        # Calculate cost matrix
        cost_matrix = np.zeros((len(detections), len(tracks)))
        
        for i, detection in enumerate(detections):
            for j, track in enumerate(tracks):
                # Motion-based cost (IoU)
                predicted_bbox = track.to_tlbr()
                iou = self._iou(detection.bbox, predicted_bbox)
                motion_cost = 1 - iou
                
                # Appearance-based cost
                appearance_cost = 1.0
                if detection.feature is not None and len(track.features) > 0:
                    # Use average of recent features
                    track_feature = np.mean(track.features[-10:], axis=0)
                    appearance_cost = self._cosine_distance(detection.feature, track_feature)
                
                # Combined cost
                if appearance_cost > self.max_cosine_distance:
                    cost_matrix[i, j] = 1e5  # Very high cost
                else:
                    cost_matrix[i, j] = 0.5 * motion_cost + 0.5 * appearance_cost
        
        # Hungarian algorithm for optimal assignment
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        # Filter out invalid assignments
        matches = []
        unmatched_detections = []
        unmatched_tracks = []
        
        for i in range(len(detections)):
            if i not in row_indices:
                unmatched_detections.append(i)
        
        for j in range(len(tracks)):
            if j not in col_indices:
                unmatched_tracks.append(j)
        
        for i, j in zip(row_indices, col_indices):
            if cost_matrix[i, j] > 0.3:  # Threshold for valid match
                unmatched_detections.append(i)
                unmatched_tracks.append(j)
            else:
                matches.append((i, j))
        
        return matches, unmatched_detections, unmatched_tracks
    
    def update(self, image, detections):
        """Update tracker with new detections"""
        # Extract features for all detections
        if len(detections) > 0:
            bboxes = [det.bbox for det in detections]
            features = self.extract_features(image, bboxes)
            
            for det, feature in zip(detections, features):
                det.feature = feature
        
        # Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # Associate detections to tracks
        matches, unmatched_detections, unmatched_tracks = \
            self._associate_detections_to_tracks(detections, self.tracks)
        
        # Update matched tracks
        for det_idx, track_idx in matches:
            self.tracks[track_idx].update(detections[det_idx])
        
        # Mark unmatched tracks as missed
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            new_track = Track(detections[det_idx], self.next_id, 
                            self.max_age, self.n_init)
            self.tracks.append(new_track)
            self.next_id += 1
        
        # Remove deleted tracks
        self.tracks = [t for t in self.tracks if not t.is_deleted()]
        
        return self.tracks
    
    def get_confirmed_tracks(self):
        """Get all confirmed tracks"""
        return [t for t in self.tracks if t.is_confirmed()]


def draw_tracks(image, tracks, show_id=True):
    """Draw tracks on image"""
    for track in tracks:
        if not track.is_confirmed():
            continue
            
        bbox = track.to_tlbr()
        x1, y1, x2, y2 = [int(x) for x in bbox]
        
        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw track ID
        if show_id:
            label = f"ID: {track.track_id}"
            cv2.putText(image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return image
