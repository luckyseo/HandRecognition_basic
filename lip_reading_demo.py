import cv2
import mediapipe as mp
import numpy as np
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Initialize MediaPipe Face Landmarker
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.FaceLandmarker.create_from_options(options)

# Lip landmark indices (MediaPipe Face Mesh)
# Upper lip: 61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291
# Lower lip: 146, 91, 181, 84, 17, 314, 405, 321, 375, 291
# Mouth corners: 61 (left), 291 (right)
# Top lip center: 0
# Bottom lip center: 17

UPPER_LIP_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
LOWER_LIP_INDICES = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
LEFT_CORNER = 61
RIGHT_CORNER = 291

def calculate_mouth_opening(landmarks):
    """Calculate the vertical distance between upper and lower lips"""
    if len(landmarks) < 468:  # Face mesh has 468 landmarks
        return 0
    
    # Get key points
    upper_lip = landmarks[MOUTH_TOP]
    lower_lip = landmarks[MOUTH_BOTTOM]
    left_corner = landmarks[LEFT_CORNER]
    right_corner = landmarks[RIGHT_CORNER]
    
    # Calculate vertical distance (mouth opening)
    vertical_distance = abs(lower_lip.y - upper_lip.y)
    
    # Calculate horizontal distance (mouth width) for normalization
    horizontal_distance = abs(right_corner.x - left_corner.x)
    
    # Normalize by mouth width to account for different face sizes
    if horizontal_distance > 0:
        ratio = vertical_distance / horizontal_distance
    else:
        ratio = 0
    
    return ratio

def is_mouth_open(landmarks, threshold=0.15):
    """Check if mouth is open based on lip distance"""
    ratio = calculate_mouth_opening(landmarks)
    return ratio > threshold

def is_smiling(landmarks):
    """Detect if person is smiling"""
    if len(landmarks) < 468:
        return False
    
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_lip_center = landmarks[0]
    
    # Calculate if corners are higher than center (smile)
    left_raised = left_corner.y < upper_lip_center.y
    right_raised = right_corner.y < upper_lip_center.y
    
    return left_raised and right_raised

# Video Capture
cap = cv2.VideoCapture(0)

print("=" * 50)
print("LIP READING & MOUTH DETECTION DEMO")
print("=" * 50)
print("This demo detects:")
print("  - Mouth Open/Closed")
print("  - Smile Detection")
print("  - Lip Movement Visualization")
print("=" * 50)
print("Press 'q' to quit")
print("=" * 50)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    # Convert to RGB for MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    # Detect face
    detection_result = detector.detect(mp_image)
    
    if detection_result.face_landmarks:
        face_landmarks = detection_result.face_landmarks[0]
        
        # Draw lip landmarks
        for idx in UPPER_LIP_INDICES + LOWER_LIP_INDICES:
            if idx < len(face_landmarks):
                landmark = face_landmarks[idx]
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)
        
        # Draw key points
        mouth_top = face_landmarks[MOUTH_TOP]
        mouth_bottom = face_landmarks[MOUTH_BOTTOM]
        left_corner = face_landmarks[LEFT_CORNER]
        right_corner = face_landmarks[RIGHT_CORNER]
        
        cv2.circle(frame, (int(mouth_top.x * w), int(mouth_top.y * h)), 4, (255, 0, 0), -1)
        cv2.circle(frame, (int(mouth_bottom.x * w), int(mouth_bottom.y * h)), 4, (0, 0, 255), -1)
        cv2.circle(frame, (int(left_corner.x * w), int(left_corner.y * h)), 4, (255, 255, 0), -1)
        cv2.circle(frame, (int(right_corner.x * w), int(right_corner.y * h)), 4, (255, 255, 0), -1)
        
        # Draw line showing mouth opening
        cv2.line(frame, 
                (int(mouth_top.x * w), int(mouth_top.y * h)),
                (int(mouth_bottom.x * w), int(mouth_bottom.y * h)),
                (0, 255, 255), 2)
        
        # Calculate mouth state
        mouth_ratio = calculate_mouth_opening(face_landmarks)
        mouth_is_open = is_mouth_open(face_landmarks)
        is_smile = is_smiling(face_landmarks)
        
        # Display status
        y_offset = 30
        
        if mouth_is_open:
            cv2.putText(frame, "MOUTH: OPEN", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            # Visual indicator
            cv2.rectangle(frame, (w - 100, 10), (w - 10, 50), (0, 255, 0), -1)
        else:
            cv2.putText(frame, "MOUTH: CLOSED", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.rectangle(frame, (w - 100, 10), (w - 10, 50), (0, 0, 255), -1)
        
        y_offset += 40
        cv2.putText(frame, f"Opening: {mouth_ratio:.3f}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 40
        if is_smile:
            cv2.putText(frame, "SMILING! :)", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Draw mouth opening bar
        bar_width = int(mouth_ratio * 300)
        bar_width = min(bar_width, 300)
        cv2.rectangle(frame, (10, h - 50), (10 + bar_width, h - 20), (0, 255, 255), -1)
        cv2.rectangle(frame, (10, h - 50), (310, h - 20), (255, 255, 255), 2)
        cv2.putText(frame, "Mouth Opening", (10, h - 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
    else:
        cv2.putText(frame, "No face detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    cv2.imshow('Lip Reading Demo', frame)
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
