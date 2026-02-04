import cv2
import mediapipe as mp
import numpy as np
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Download the hand landmarker model if needed
# You'll need to download hand_landmarker.task from:
# https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

# Initialize MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Load the image to be manipulated
image_path = 'test_image.jpg'
img_to_manipulate = cv2.imread(image_path)
if img_to_manipulate is None:
    print(f"Error: Could not load image from {image_path}")
    # Create a black image as a fallback
    img_to_manipulate = np.zeros((600, 800, 3), dtype=np.uint8)
    cv2.putText(img_to_manipulate, 'Put test_image.jpg here', (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

h, w, _ = img_to_manipulate.shape

# Video Capture
cap = cv2.VideoCapture(0)

# Initial values
zoom_level = 1.0
angle = 0
prev_dist = -1
prev_angle_rad = -1

def calculate_distance(p1, p2):
    return math.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2)

def calculate_angle(p1, p2):
    return math.atan2(p2.y - p1.y, p2.x - p1.x)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    
    # Convert to RGB and create MediaPipe Image
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    # Detect hands
    detection_result = detector.detect(mp_image)
    
    if detection_result.hand_landmarks:
        landmarks = []
        
        # Draw landmarks on frame
        for hand_landmarks_list in detection_result.hand_landmarks:
            for landmark in hand_landmarks_list:
                h_frame, w_frame, _ = frame.shape
                cx, cy = int(landmark.x * w_frame), int(landmark.y * h_frame)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                landmarks.append(landmark)

        if len(landmarks) > 21: # Two hands detected
            # Left hand for rotation (landmarks 0-20)
            wrist_l = landmarks[0]
            index_finger_tip_l = landmarks[8]
            
            # Right hand for zoom (landmarks 21-41)
            thumb_tip_r = landmarks[21+4]
            index_finger_tip_r = landmarks[21+8]

            # --- Rotation ---
            current_angle_rad = calculate_angle(wrist_l, index_finger_tip_l)
            if prev_angle_rad != -1:
                angle_diff = math.degrees(current_angle_rad - prev_angle_rad)
                # *** ROTATION SENSITIVITY (Two Hands): Change 0.5 to adjust rotation speed ***
                angle += angle_diff * 0.5
            prev_angle_rad = current_angle_rad

            # --- Zoom ---
            current_dist = calculate_distance(thumb_tip_r, index_finger_tip_r)
            if prev_dist != -1:
                zoom_change = (current_dist - prev_dist)
                # *** ZOOM SENSITIVITY (Two Hands): Change 2 to adjust zoom speed ***
                zoom_level += zoom_change * 2
                zoom_level = np.clip(zoom_level, 0.1, 5.0)
            prev_dist = current_dist

        elif len(landmarks) > 8: # One hand detected
            thumb_tip = landmarks[4]
            index_finger_tip = landmarks[8]
            wrist = landmarks[0]

            # --- Zoom with one hand ---
            current_dist = calculate_distance(thumb_tip, index_finger_tip)
            if prev_dist != -1:
                zoom_change = (current_dist - prev_dist)
                # *** ZOOM SENSITIVITY (One Hand): Change 2 to adjust zoom speed ***
                zoom_level += zoom_change * 2
                zoom_level = np.clip(zoom_level, 0.1, 5.0)
            prev_dist = current_dist

            # --- Rotation with one hand ---
            current_angle_rad = calculate_angle(wrist, index_finger_tip)
            if prev_angle_rad != -1:
                angle_diff = math.degrees(current_angle_rad - prev_angle_rad)
                # *** ROTATION SENSITIVITY (One Hand): Change 0.5 to adjust rotation speed ***
                angle += angle_diff * 0.5
            prev_angle_rad = current_angle_rad
    else:
        prev_dist = -1
        prev_angle_rad = -1


    # --- Apply transformations to the image ---
    # Zoom
    new_h, new_w = int(h * zoom_level), int(w * zoom_level)
    zoomed_img = cv2.resize(img_to_manipulate, (new_w, new_h))

    # Rotation
    center = (new_w // 2, new_h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Adjust rotation matrix to prevent cropping
    cos = np.abs(rot_mat[0, 0])
    sin = np.abs(rot_mat[0, 1])
    
    new_bound_w = int((new_h * sin) + (new_w * cos))
    new_bound_h = int((new_h * cos) + (new_w * sin))
    
    rot_mat[0, 2] += (new_bound_w / 2) - center[0]
    rot_mat[1, 2] += (new_bound_h / 2) - center[1]

    rotated_img = cv2.warpAffine(zoomed_img, rot_mat, (new_bound_w, new_bound_h))

    # Display
    cv2.imshow('Hand Tracking', frame)
    cv2.imshow('Manipulated Image', rotated_img)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
