import cv2
import mediapipe as mp
import numpy as np
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import time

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

# Lip landmark indices
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
LEFT_CORNER = 61
RIGHT_CORNER = 291
UPPER_LIP_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
LOWER_LIP_INDICES = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

# Caption buffer
caption_history = deque(maxlen=30)
current_word = []
last_phoneme = ""
last_phoneme_time = 0

def calculate_mouth_metrics(landmarks):
    """Calculate mouth opening and aspect ratio"""
    if len(landmarks) < 468:
        return 0, 0, 0
    
    upper_lip = landmarks[MOUTH_TOP]
    lower_lip = landmarks[MOUTH_BOTTOM]
    left_corner = landmarks[LEFT_CORNER]
    right_corner = landmarks[RIGHT_CORNER]
    
    # Vertical distance (height)
    height = abs(lower_lip.y - upper_lip.y)
    
    # Horizontal distance (width)
    width = abs(right_corner.x - left_corner.x)
    
    # Aspect ratio
    ratio = height / width if width > 0 else 0
    
    return height, width, ratio

def detect_mouth_shape(landmarks):
    """Detect mouth shape and infer possible phoneme"""
    height, width, ratio = calculate_mouth_metrics(landmarks)
    
    # Thresholds for different mouth shapes
    if ratio > 0.35:
        # Wide open mouth - vowels like "A", "Ah"
        return "A/Ah", (0, 255, 0)
    elif ratio > 0.20 and width > 0.08:
        # Wide but not as open - "E", "I"
        return "E/I", (255, 255, 0)
    elif ratio > 0.25 and width < 0.08:
        # Rounded, open - "O", "Oh"
        return "O/Oh", (255, 165, 0)
    elif ratio < 0.08 and width < 0.06:
        # Lips pressed - "M", "P", "B"
        return "M/P/B", (255, 0, 255)
    elif ratio < 0.12:
        # Lips together or nearly closed - "N", "T", "D"
        return "N/T/D", (0, 255, 255)
    else:
        # Neutral position
        return "Neutral", (180, 180, 180)

def get_lip_protrusion(landmarks):
    """Detect if lips are protruded (like "OO" or "W")"""
    if len(landmarks) < 468:
        return False
    
    # Check if lips are pushed forward
    upper_lip = landmarks[0]
    lower_lip = landmarks[17]
    
    # Simple check based on z-coordinate (depth)
    # This is approximate as 2D tracking doesn't give perfect depth
    return False  # Simplified for 2D

# Video Capture
cap = cv2.VideoCapture(0)

print("=" * 50)
print("VISUAL PHONEME DETECTION (Simplified Lip Reading)")
print("=" * 50)
print("Detects mouth shapes and suggests possible sounds:")
print("  A/Ah - Wide open mouth")
print("  E/I  - Wide, less open")
print("  O/Oh - Rounded, open")
print("  M/P/B - Lips pressed together")
print("  N/T/D - Lips nearly closed")
print("=" * 50)
print("NOTE: True lip reading requires specialized AI models.")
print("This is a simplified shape-based detector.")
print("=" * 50)
print("Press 'q' to quit, 'c' to clear captions")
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
        
        # Draw lip outline
        lip_points = []
        for idx in UPPER_LIP_INDICES:
            landmark = face_landmarks[idx]
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            lip_points.append([cx, cy])
            cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)
        
        for idx in LOWER_LIP_INDICES:
            landmark = face_landmarks[idx]
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)
        
        # Detect mouth shape
        phoneme, color = detect_mouth_shape(face_landmarks)
        current_time = time.time()
        
        # Add to caption if phoneme changed and held for a moment
        if phoneme != "Neutral" and phoneme != last_phoneme:
            if current_time - last_phoneme_time > 0.3:  # 300ms debounce
                caption_history.append(phoneme)
                last_phoneme = phoneme
                last_phoneme_time = current_time
        elif phoneme == "Neutral":
            last_phoneme = ""
        
        # Draw current phoneme
        cv2.rectangle(frame, (10, 10), (400, 100), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, 10), (400, 100), color, 3)
        cv2.putText(frame, f"Detected: {phoneme}", (20, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Draw mouth metrics
        height, width, ratio = calculate_mouth_metrics(face_landmarks)
        cv2.putText(frame, f"Ratio: {ratio:.3f}", (20, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw caption history
        cv2.rectangle(frame, (10, h - 150), (w - 10, h - 10), (30, 30, 30), -1)
        cv2.putText(frame, "Caption History:", (20, h - 125), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show recent phonemes
        caption_text = " -> ".join(list(caption_history)[-8:])
        cv2.putText(frame, caption_text, (20, h - 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, "Try saying: 'HELLO', 'MAMA', 'OH NO'", (20, h - 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, "Press 'C' to clear", (20, h - 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
    else:
        cv2.putText(frame, "No face detected - Please face the camera", (50, h//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    cv2.imshow('Visual Phoneme Detection', frame)
    
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        caption_history.clear()
        print("Captions cleared")

cap.release()
cv2.destroyAllWindows()
