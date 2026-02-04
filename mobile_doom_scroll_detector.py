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

# Screen detection zone (simulates phone screen area)
SCREEN_ZONE = {
    'x': 0.3,      # 30% from left
    'y': 0.15,     # 15% from top
    'width': 0.4,  # 40% of screen width
    'height': 0.7  # 70% of screen height
}

# Doom-scrolling detection parameters
SWIPE_HISTORY = deque(maxlen=50)  # Track last 50 touch points
SCROLL_THRESHOLD = 12  # Number of swipes to trigger lock
WARNING_THRESHOLD = 8   # Warn at 8 swipes
LOCK_DURATION = 60      # Lock for 60 seconds
SWIPE_MIN_DISTANCE = 0.08  # Minimum swipe distance (8% of screen)

# State variables
swipe_count = 0
touch_active = False
touch_start_pos = None
last_touch_pos = None
touch_trail = deque(maxlen=20)
lock_until = 0
is_locked = False
session_start = time.time()
last_swipe_time = 0

def is_in_screen_zone(x, y):
    """Check if touch point is in screen zone"""
    return (SCREEN_ZONE['x'] <= x <= SCREEN_ZONE['x'] + SCREEN_ZONE['width'] and
            SCREEN_ZONE['y'] <= y <= SCREEN_ZONE['y'] + SCREEN_ZONE['height'])

def detect_swipe():
    """Detect swipe gesture from touch trail"""
    if len(touch_trail) < 5:
        return None
    
    # Get first and last points
    start = touch_trail[0]
    end = touch_trail[-1]
    
    # Calculate vertical movement
    vertical_dist = abs(end[1] - start[1])
    
    if vertical_dist > SWIPE_MIN_DISTANCE:
        if end[1] > start[1]:
            return "DOWN"
        else:
            return "UP"
    return None

def calculate_finger_distance(landmarks):
    """Calculate distance from index finger to thumb (pinch detection)"""
    if len(landmarks) < 21:
        return 1.0
    
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    
    distance = ((thumb_tip.x - index_tip.x)**2 + 
                (thumb_tip.y - index_tip.y)**2 + 
                (thumb_tip.z - index_tip.z)**2)**0.5
    
    return distance

def draw_screen_zone(frame):
    """Draw the virtual phone screen zone"""
    h, w = frame.shape[:2]
    
    x1 = int(SCREEN_ZONE['x'] * w)
    y1 = int(SCREEN_ZONE['y'] * h)
    x2 = int((SCREEN_ZONE['x'] + SCREEN_ZONE['width']) * w)
    y2 = int((SCREEN_ZONE['y'] + SCREEN_ZONE['height']) * h)
    
    # Screen background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (50, 50, 50), -1)
    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
    
    # Screen border with phone-like rounded corners effect
    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 3)
    
    # Screen indicators (notch, home bar)
    notch_w = 80
    notch_h = 20
    cv2.rectangle(frame, (int((x1+x2)/2 - notch_w/2), y1), 
                 (int((x1+x2)/2 + notch_w/2), y1 + notch_h), (100, 100, 100), -1)
    
    # Home bar at bottom
    bar_w = 100
    bar_h = 4
    cv2.rectangle(frame, (int((x1+x2)/2 - bar_w/2), y2 - 15), 
                 (int((x1+x2)/2 + bar_w/2), y2 - 15 + bar_h), (200, 200, 200), -1)
    
    # Label
    cv2.putText(frame, "PHONE SCREEN ZONE", (x1 + 10, y1 - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    
    return frame

def draw_touch_feedback(frame, x, y, w, h):
    """Draw visual feedback for touch"""
    # Ripple effect
    cv2.circle(frame, (int(x * w), int(y * h)), 30, (0, 255, 255), 2)
    cv2.circle(frame, (int(x * w), int(y * h)), 20, (0, 255, 255), 2)
    cv2.circle(frame, (int(x * w), int(y * h)), 10, (0, 255, 255), -1)

def draw_touch_trail(frame):
    """Draw the swipe trail"""
    h, w = frame.shape[:2]
    
    if len(touch_trail) > 1:
        points = np.array([[int(p[0] * w), int(p[1] * h)] for p in touch_trail], np.int32)
        cv2.polylines(frame, [points], False, (0, 255, 255), 3)
        
        # Draw gradient dots along trail
        for i, (tx, ty) in enumerate(touch_trail):
            alpha = i / len(touch_trail)
            radius = int(5 + alpha * 5)
            cv2.circle(frame, (int(tx * w), int(ty * h)), radius, (0, int(255*alpha), 255), -1)

def draw_lock_screen(frame):
    """Draw the lock screen overlay"""
    h, w = frame.shape[:2]
    
    # Semi-transparent dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
    
    # Phone mockup in lock state
    phone_x = w // 2
    phone_y = h // 2 - 80
    
    # Lock icon
    cv2.rectangle(frame, (phone_x - 60, phone_y + 20), (phone_x + 60, phone_y + 100), (200, 200, 200), -1)
    cv2.ellipse(frame, (phone_x, phone_y + 20), (50, 50), 0, 180, 360, (200, 200, 200), 15)
    cv2.circle(frame, (phone_x, phone_y + 50), 10, (50, 50, 50), -1)
    cv2.rectangle(frame, (phone_x - 4, phone_y + 50), (phone_x + 4, phone_y + 75), (50, 50, 50), -1)
    
    # Messages
    time_remaining = int(lock_until - time.time())
    
    cv2.putText(frame, "📱 PHONE LOCKED", (phone_x - 200, phone_y - 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    
    cv2.putText(frame, "Excessive Mobile Scrolling Detected!", (phone_x - 280, phone_y + 140), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 100), 2)
    
    cv2.putText(frame, f"⏱️  {time_remaining} seconds remaining", (phone_x - 200, phone_y + 190), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    
    cv2.putText(frame, "Put your phone down. Touch some grass 🌱", (phone_x - 280, phone_y + 240), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
    
    # Progress bar
    progress = 1 - (time_remaining / LOCK_DURATION)
    bar_width = int(400 * progress)
    cv2.rectangle(frame, (phone_x - 200, phone_y + 270), (phone_x + 200, phone_y + 300), (100, 100, 100), 2)
    cv2.rectangle(frame, (phone_x - 200, phone_y + 270), (phone_x - 200 + bar_width, phone_y + 300), (100, 255, 100), -1)
    
    return frame

def draw_warning_overlay(frame, swipe_count):
    """Draw warning banner"""
    h, w = frame.shape[:2]
    
    cv2.rectangle(frame, (0, 0), (w, 80), (0, 100, 255), -1)
    
    swipes_remaining = SCROLL_THRESHOLD - swipe_count
    cv2.putText(frame, f"⚠️  Doom-Scrolling Alert! {swipes_remaining} swipes until lock", (30, 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

def draw_stats_panel(frame, swipe_count, session_time, touch_active):
    """Draw statistics panel"""
    h, w = frame.shape[:2]
    
    # Stats panel
    cv2.rectangle(frame, (10, h - 180), (320, h - 10), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, h - 180), (320, h - 10), (200, 200, 200), 2)
    
    cv2.putText(frame, "📊 Session Stats", (20, h - 150), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Swipe count with color
    color = (0, 255, 0) if swipe_count < WARNING_THRESHOLD else (0, 165, 255) if swipe_count < SCROLL_THRESHOLD else (0, 0, 255)
    cv2.putText(frame, f"Swipes: {swipe_count}/{SCROLL_THRESHOLD}", (20, h - 115), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Touch status
    touch_status = "TOUCHING 👆" if touch_active else "Not touching"
    touch_color = (0, 255, 255) if touch_active else (150, 150, 150)
    cv2.putText(frame, f"Status: {touch_status}", (20, h - 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, touch_color, 1)
    
    # Session time
    minutes = int(session_time // 60)
    seconds = int(session_time % 60)
    cv2.putText(frame, f"Time: {minutes}m {seconds}s", (20, h - 65), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Progress bar
    progress = swipe_count / SCROLL_THRESHOLD
    bar_width = int(290 * progress)
    cv2.rectangle(frame, (20, h - 45), (300, h - 25), (100, 100, 100), 1)
    cv2.rectangle(frame, (20, h - 45), (20 + bar_width, h - 25), color, -1)

# Video Capture
cap = cv2.VideoCapture(0)

print("=" * 70)
print("MOBILE DOOM-SCROLLING DETECTOR WITH TOUCH DETECTION")
print("=" * 70)
print("This app simulates mobile screen touch detection!")
print()
print("HOW TO USE:")
print("  1. Place your hand in the 'PHONE SCREEN ZONE'")
print("  2. Touch screen by bringing index finger close to thumb (pinch)")
print("  3. Swipe up/down while touching")
print("  4. App counts swipes just like real phone scrolling!")
print()
print("DETECTION:")
print(f"  - Pinch fingers together = Touch detected")
print(f"  - Swipe in screen zone = Counts as scroll")
print(f"  - Warning at {WARNING_THRESHOLD} swipes")
print(f"  - Lock at {SCROLL_THRESHOLD} swipes for {LOCK_DURATION}s")
print()
print("Press 'R' to reset, 'Q' to quit")
print("=" * 70)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    current_time = time.time()
    session_time = current_time - session_start
    
    # Check lock status
    if is_locked and current_time < lock_until:
        frame = draw_lock_screen(frame)
    elif is_locked and current_time >= lock_until:
        is_locked = False
        swipe_count = 0
        print("📱 Screen unlocked! Counter reset.")
    else:
        # Draw screen zone
        frame = draw_screen_zone(frame)
        
        # Detect hand
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = detector.detect(mp_image)
        
        if detection_result.hand_landmarks:
            landmarks = detection_result.hand_landmarks[0]
            
            # Draw hand skeleton
            for landmark in landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)
            
            # Get index finger tip position
            index_tip = landmarks[8]
            
            # Check if "touching" (pinch gesture)
            finger_distance = calculate_finger_distance(landmarks)
            is_touching = finger_distance < 0.05  # Fingers close together = touch
            
            # Check if touch is in screen zone
            in_zone = is_in_screen_zone(index_tip.x, index_tip.y)
            
            if is_touching and in_zone:
                touch_active = True
                
                # Draw touch feedback
                draw_touch_feedback(frame, index_tip.x, index_tip.y, w, h)
                
                # Add to touch trail
                touch_trail.append((index_tip.x, index_tip.y))
                
                # Detect swipe
                swipe_direction = detect_swipe()
                
                if swipe_direction and current_time - last_swipe_time > 0.6:
                    swipe_count += 1
                    last_swipe_time = current_time
                    touch_trail.clear()
                    
                    print(f"📲 Swipe {swipe_direction}! Count: {swipe_count}/{SCROLL_THRESHOLD}")
                    
                    if swipe_count >= SCROLL_THRESHOLD:
                        is_locked = True
                        lock_until = current_time + LOCK_DURATION
                        print(f"\n🔒 PHONE LOCKED for {LOCK_DURATION} seconds!")
                        print("Stop doom-scrolling!\n")
            else:
                if touch_active:
                    touch_trail.clear()
                touch_active = False
            
            # Draw touch trail
            draw_touch_trail(frame)
            
        else:
            touch_active = False
            touch_trail.clear()
        
        # Draw warning
        if swipe_count >= WARNING_THRESHOLD:
            frame = draw_warning_overlay(frame, swipe_count)
        
        # Draw stats
        draw_stats_panel(frame, swipe_count, session_time, touch_active)
        
        # Instructions
        if not detection_result.hand_landmarks:
            cv2.putText(frame, "Show your hand in the screen zone", (w//2 - 200, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    cv2.imshow('Mobile Doom-Scroll Detector', frame)
    
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r') and not is_locked:
        swipe_count = 0
        touch_trail.clear()
        session_start = time.time()
        print("Counter reset!")

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 70)
print("Session Summary")
print(f"Total swipes detected: {swipe_count}")
print(f"Session duration: {int(session_time // 60)}m {int(session_time % 60)}s")
print("=" * 70)
