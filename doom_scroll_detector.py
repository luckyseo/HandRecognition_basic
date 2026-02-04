import cv2
import mediapipe as mp
import numpy as np
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

# Initialize MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Doom-scrolling detection parameters
SCROLL_DETECTION_WINDOW = 30  # Track last 30 frames
SCROLL_THRESHOLD = 15  # Number of scrolls to trigger lock
LOCK_DURATION = 60  # Lock for 60 seconds
WARNING_THRESHOLD = 10  # Warn at 10 scrolls

# State variables
hand_positions = deque(maxlen=SCROLL_DETECTION_WINDOW)
scroll_count = 0
last_direction = None
direction_changes = 0
lock_until = 0
is_locked = False
last_scroll_time = 0
session_start = time.time()

def detect_scroll_gesture(hand_y_positions):
    """Detect if user is doing scrolling motion"""
    if len(hand_y_positions) < 10:
        return None
    
    # Calculate movement over last 10 frames
    recent = list(hand_y_positions)[-10:]
    
    # Check for significant vertical movement
    movement = recent[-1] - recent[0]
    
    # Threshold for scroll detection
    if abs(movement) > 0.05:  # 5% of screen height
        if movement > 0:
            return "DOWN"
        else:
            return "UP"
    return None

def draw_lock_screen(frame):
    """Draw the lock screen overlay"""
    h, w = frame.shape[:2]
    
    # Semi-transparent dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
    
    # Lock icon (simplified)
    center_x, center_y = w // 2, h // 2 - 100
    
    # Lock body
    cv2.rectangle(frame, (center_x - 60, center_y + 20), (center_x + 60, center_y + 100), (200, 200, 200), -1)
    cv2.rectangle(frame, (center_x - 60, center_y + 20), (center_x + 60, center_y + 100), (255, 255, 255), 3)
    
    # Lock shackle
    cv2.ellipse(frame, (center_x, center_y + 20), (50, 50), 0, 180, 360, (200, 200, 200), 15)
    cv2.ellipse(frame, (center_x, center_y + 20), (50, 50), 0, 180, 360, (255, 255, 255), 3)
    
    # Keyhole
    cv2.circle(frame, (center_x, center_y + 50), 10, (50, 50, 50), -1)
    cv2.rectangle(frame, (center_x - 4, center_y + 50), (center_x + 4, center_y + 75), (50, 50, 50), -1)
    
    # Text
    time_remaining = int(lock_until - time.time())
    
    cv2.putText(frame, "SCREEN LOCKED", (center_x - 200, center_y - 150), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    
    cv2.putText(frame, "Excessive Doom-Scrolling Detected!", (center_x - 280, center_y + 150), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 100), 2)
    
    cv2.putText(frame, f"Take a break for {time_remaining} seconds", (center_x - 250, center_y + 200), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    
    cv2.putText(frame, "Look away from screen, stretch, breathe...", (center_x - 280, center_y + 250), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
    
    # Progress bar
    progress = 1 - (time_remaining / LOCK_DURATION)
    bar_width = int(400 * progress)
    cv2.rectangle(frame, (center_x - 200, center_y + 280), (center_x + 200, center_y + 310), (100, 100, 100), 2)
    cv2.rectangle(frame, (center_x - 200, center_y + 280), (center_x - 200 + bar_width, center_y + 310), (100, 255, 100), -1)
    
    return frame

def draw_warning_overlay(frame, scroll_count):
    """Draw warning when approaching lock threshold"""
    h, w = frame.shape[:2]
    
    # Warning banner at top
    cv2.rectangle(frame, (0, 0), (w, 100), (0, 100, 255), -1)
    
    scrolls_remaining = SCROLL_THRESHOLD - scroll_count
    cv2.putText(frame, f"WARNING: Doom-Scrolling Detected!", (50, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"{scrolls_remaining} scrolls until screen lock", (50, 75), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Warning icon (exclamation mark)
    cv2.circle(frame, (w - 60, 50), 30, (255, 255, 0), 3)
    cv2.putText(frame, "!", (w - 70, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)
    
    return frame

def draw_stats_panel(frame, scroll_count, session_time):
    """Draw statistics panel"""
    h, w = frame.shape[:2]
    
    # Stats panel background
    cv2.rectangle(frame, (10, h - 150), (300, h - 10), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, h - 150), (300, h - 10), (200, 200, 200), 2)
    
    # Title
    cv2.putText(frame, "Session Stats", (20, h - 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Scroll count with color coding
    color = (0, 255, 0) if scroll_count < WARNING_THRESHOLD else (0, 165, 255) if scroll_count < SCROLL_THRESHOLD else (0, 0, 255)
    cv2.putText(frame, f"Scrolls: {scroll_count}/{SCROLL_THRESHOLD}", (20, h - 85), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Session time
    minutes = int(session_time // 60)
    seconds = int(session_time % 60)
    cv2.putText(frame, f"Time: {minutes}m {seconds}s", (20, h - 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Progress bar
    progress = scroll_count / SCROLL_THRESHOLD
    bar_width = int(270 * progress)
    cv2.rectangle(frame, (20, h - 40), (280, h - 25), (100, 100, 100), 1)
    cv2.rectangle(frame, (20, h - 40), (20 + bar_width, h - 25), color, -1)
    
    return frame

# Video Capture
cap = cv2.VideoCapture(0)

print("=" * 60)
print("DOOM-SCROLLING DETECTOR & SCREEN LOCK")
print("=" * 60)
print("This app monitors your scrolling behavior and locks")
print("the screen when excessive doom-scrolling is detected.")
print()
print("SETTINGS:")
print(f"  - Warning at {WARNING_THRESHOLD} scrolls")
print(f"  - Lock triggers at {SCROLL_THRESHOLD} scrolls")
print(f"  - Lock duration: {LOCK_DURATION} seconds")
print()
print("HOW IT WORKS:")
print("  1. Show your hand to the camera")
print("  2. Make scrolling motions (up/down)")
print("  3. Excessive scrolling triggers warnings")
print("  4. Screen locks after threshold reached")
print()
print("Press 'R' to reset counter, 'Q' to quit")
print("=" * 60)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    current_time = time.time()
    session_time = current_time - session_start
    
    # Check if screen is locked
    if is_locked and current_time < lock_until:
        frame = draw_lock_screen(frame)
    elif is_locked and current_time >= lock_until:
        # Unlock
        is_locked = False
        scroll_count = 0
        print("Screen unlocked! Counter reset.")
    else:
        # Normal mode - detect scrolling
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = detector.detect(mp_image)
        
        if detection_result.hand_landmarks:
            landmarks = detection_result.hand_landmarks[0]
            
            # Draw hand landmarks
            for landmark in landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
            
            # Track index finger tip position (landmark 8)
            index_tip = landmarks[8]
            hand_positions.append(index_tip.y)
            
            # Detect scroll gesture
            scroll_direction = detect_scroll_gesture(hand_positions)
            
            if scroll_direction:
                # Check if direction changed (indicating scrolling back and forth)
                if scroll_direction != last_direction and last_direction is not None:
                    # Cooldown between scrolls (prevent double counting)
                    if current_time - last_scroll_time > 0.5:
                        scroll_count += 1
                        last_scroll_time = current_time
                        print(f"Scroll detected! Count: {scroll_count}/{SCROLL_THRESHOLD}")
                        
                        # Check if we should lock
                        if scroll_count >= SCROLL_THRESHOLD:
                            is_locked = True
                            lock_until = current_time + LOCK_DURATION
                            print(f"\n🔒 SCREEN LOCKED for {LOCK_DURATION} seconds!")
                            print("Take a break from scrolling!\n")
                
                last_direction = scroll_direction
                
                # Visual feedback for scroll detection
                arrow_y = int(index_tip.y * h)
                if scroll_direction == "DOWN":
                    cv2.arrowedLine(frame, (w - 80, arrow_y - 30), (w - 80, arrow_y + 30), (255, 0, 0), 5)
                else:
                    cv2.arrowedLine(frame, (w - 80, arrow_y + 30), (w - 80, arrow_y - 30), (0, 0, 255), 5)
        
        # Draw warning if approaching threshold
        if scroll_count >= WARNING_THRESHOLD:
            frame = draw_warning_overlay(frame, scroll_count)
        
        # Draw stats panel
        frame = draw_stats_panel(frame, scroll_count, session_time)
        
        # Instructions
        if len(hand_positions) == 0:
            cv2.putText(frame, "Show your hand and make scrolling motions", (50, h // 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    cv2.imshow('Doom-Scrolling Detector', frame)
    
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r') and not is_locked:
        scroll_count = 0
        hand_positions.clear()
        session_start = time.time()
        print("Counter reset!")

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 60)
print("Session ended")
print(f"Total scrolls detected: {scroll_count}")
print(f"Session duration: {int(session_time // 60)}m {int(session_time % 60)}s")
print("=" * 60)
