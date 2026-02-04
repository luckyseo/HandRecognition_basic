import cv2
import mediapipe as mp
import numpy as np
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import random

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

# Eye blink detection settings
BLINK_THRESHOLD = 0.21  # Eye Aspect Ratio threshold
NO_BLINK_WARNING = 5    # Warn after 5 seconds (TEST MODE)
NO_BLINK_TRIGGER = 10   # Trigger game after 10 seconds (TEST MODE)
BLINK_CONSECUTIVE_FRAMES = 2

# Game settings
GAME_DURATION = 45  # 45 seconds of eye exercise
BLINKS_REQUIRED = 20  # User must blink 20 times
OBSTACLES_TO_AVOID = 15  # Must avoid 15 obstacles
OBSTACLE_SPEED = 5

# State variables
last_blink_time = time.time()
time_since_blink = 0
blink_counter = 0
previous_ear = 0.3
blink_frames = 0
game_active = False
game_start_time = 0
game_blinks = 0
game_score = 0
obstacles = []
plane_y = 0.5
plane_velocity = 0.0  # Vertical velocity for jumping
last_blink_for_jump = time.time()

# Eye tracking for gaze direction
gaze_history = deque(maxlen=5)

class Obstacle:
    def __init__(self, screen_w, screen_h):
        self.x = screen_w
        self.y = random.uniform(0.2, 0.8)
        self.width = 60
        self.height = random.randint(80, 150)
        self.passed = False
        self.type = random.choice(['top', 'bottom', 'middle'])
        
    def update(self, speed):
        self.x -= speed
        
    def draw(self, frame):
        h, w = frame.shape[:2]
        x = int(self.x)
        y = int(self.y * h)
        
        if self.type == 'top':
            # Obstacle from top
            cv2.rectangle(frame, (x, 0), (x + self.width, y), (0, 100, 255), -1)
            cv2.rectangle(frame, (x, 0), (x + self.width, y), (255, 255, 255), 2)
        elif self.type == 'bottom':
            # Obstacle from bottom
            cv2.rectangle(frame, (x, y), (x + self.width, h), (0, 100, 255), -1)
            cv2.rectangle(frame, (x, y), (x + self.width, h), (255, 255, 255), 2)
        else:
            # Middle obstacle
            cv2.rectangle(frame, (x, y - self.height//2), (x + self.width, y + self.height//2), 
                         (255, 100, 0), -1)
            cv2.rectangle(frame, (x, y - self.height//2), (x + self.width, y + self.height//2), 
                         (255, 255, 255), 2)
    
    def is_off_screen(self):
        return self.x < -self.width
    
    def check_collision(self, plane_y, plane_size=40):
        h = 480  # Approximate height
        plane_pixel_y = int(plane_y * h)
        obstacle_pixel_y = int(self.y * h)
        
        # Check if plane is in x range of obstacle
        if self.x < 150 and self.x + self.width > 50:
            if self.type == 'top':
                if plane_pixel_y - plane_size < obstacle_pixel_y:
                    return True
            elif self.type == 'bottom':
                if plane_pixel_y + plane_size > obstacle_pixel_y:
                    return True
            else:
                if abs(plane_pixel_y - obstacle_pixel_y) < (self.height//2 + plane_size):
                    return True
        return False

def calculate_eye_aspect_ratio(landmarks, eye_indices):
    """Calculate Eye Aspect Ratio (EAR) for blink detection"""
    if not landmarks:
        return 0.3
    
    # Get eye landmarks
    eye_points = [landmarks[i] for i in eye_indices]
    
    # Vertical distances
    v1 = ((eye_points[1].x - eye_points[5].x)**2 + (eye_points[1].y - eye_points[5].y)**2)**0.5
    v2 = ((eye_points[2].x - eye_points[4].x)**2 + (eye_points[2].y - eye_points[4].y)**2)**0.5
    
    # Horizontal distance
    h = ((eye_points[0].x - eye_points[3].x)**2 + (eye_points[0].y - eye_points[3].y)**2)**0.5
    
    # EAR calculation
    if h == 0:
        return 0.3
    ear = (v1 + v2) / (2.0 * h)
    
    return ear

def get_gaze_direction(landmarks):
    """Track pupil position within the eye socket for vertical gaze"""
    if len(landmarks) < 474:
        return 0.5
    
    # Left eye boundaries (white part of eye)
    left_eye_top = landmarks[159].y      # Top of eye
    left_eye_bottom = landmarks[145].y   # Bottom of eye
    
    # Right eye boundaries  
    right_eye_top = landmarks[386].y
    right_eye_bottom = landmarks[374].y
    
    # Iris/pupil center landmarks (the colored part)
    left_iris_y = landmarks[468].y   # Left iris center
    right_iris_y = landmarks[473].y  # Right iris center
    
    # Calculate pupil position within the eye socket for each eye
    left_eye_height = abs(left_eye_bottom - left_eye_top)
    right_eye_height = abs(right_eye_bottom - right_eye_top)
    
    # Where is the pupil positioned? (0 = top of eye, 1 = bottom of eye)
    if left_eye_height > 0.01:
        left_pupil_ratio = (left_iris_y - left_eye_top) / left_eye_height
    else:
        left_pupil_ratio = 0.5
        
    if right_eye_height > 0.01:
        right_pupil_ratio = (right_iris_y - right_eye_top) / right_eye_height
    else:
        right_pupil_ratio = 0.5
    
    # Average both eyes
    avg_pupil_ratio = (left_pupil_ratio + right_pupil_ratio) / 2
    
    # Map to plane position
    # Pupil at top of eye (ratio ~0.3) = looking up = plane at 0.2
    # Pupil at center (ratio ~0.5) = looking straight = plane at 0.5  
    # Pupil at bottom (ratio ~0.7) = looking down = plane at 0.8
    
    # Linear mapping with some adjustment
    plane_position = 0.2 + (avg_pupil_ratio - 0.3) * 1.5
    
    # Clamp to safe bounds
    return max(0.15, min(0.85, plane_position))

def draw_monitoring_ui(frame, time_since_blink, blink_counter):
    """Draw the monitoring interface"""
    h, w = frame.shape[:2]
    
    # Top panel
    panel_height = 120
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_height), (40, 40, 40), -1)
    frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
    
    # Title
    cv2.putText(frame, "👁️ EYE HEALTH GUARDIAN", (20, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 255, 255), 2)
    
    # Time since last blink
    blink_color = (0, 255, 0) if time_since_blink < NO_BLINK_WARNING else \
                  (0, 200, 255) if time_since_blink < NO_BLINK_TRIGGER else (0, 0, 255)
    
    cv2.putText(frame, f"Last blink: {int(time_since_blink)}s ago", (20, 75), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, blink_color, 2)
    
    # Blink counter
    cv2.putText(frame, f"Blinks: {blink_counter}", (20, 105), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    # Progress bar
    progress = min(time_since_blink / NO_BLINK_TRIGGER, 1.0)
    bar_width = int(300 * progress)
    cv2.rectangle(frame, (w - 320, 30), (w - 20, 50), (100, 100, 100), 2)
    cv2.rectangle(frame, (w - 320, 30), (w - 320 + bar_width, 50), blink_color, -1)
    
    # Warning message
    if time_since_blink >= NO_BLINK_WARNING:
        warning_text = "⚠️ BLINK YOUR EYES!" if time_since_blink < NO_BLINK_TRIGGER else "🎮 STARTING EYE EXERCISE GAME!"
        cv2.putText(frame, warning_text, (w - 500, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    return frame

def draw_game_ui(frame, game_blinks, game_score, obstacles_avoided, time_remaining):
    """Draw the game interface"""
    h, w = frame.shape[:2]
    
    # Game background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (20, 40, 60), -1)
    frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
    
    # Title
    cv2.putText(frame, "🎮 EYE EXERCISE GAME!", (w//2 - 200, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 100), 2)
    
    # Instructions at top
    cv2.putText(frame, "BLINK to jump | Move EYES up/down to steer", (w//2 - 250, 70), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    # Stats panel
    stats_y = 110
    cv2.putText(frame, f"⏱️  {int(time_remaining)}s", (20, stats_y), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)
    cv2.putText(frame, f"👁️ Blinks: {game_blinks}/{BLINKS_REQUIRED}", (20, stats_y + 35), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 100), 1)
    cv2.putText(frame, f"✅ Avoided: {obstacles_avoided}/{OBSTACLES_TO_AVOID}", (20, stats_y + 65), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 255), 1)
    
    # Progress bars
    blink_progress = game_blinks / BLINKS_REQUIRED
    blink_bar = int(200 * blink_progress)
    cv2.rectangle(frame, (w - 220, 100), (w - 20, 120), (100, 100, 100), 2)
    cv2.rectangle(frame, (w - 220, 100), (w - 220 + blink_bar, 120), (255, 255, 100), -1)
    cv2.putText(frame, "Blink Goal", (w - 210, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    obstacle_progress = obstacles_avoided / OBSTACLES_TO_AVOID
    obstacle_bar = int(200 * obstacle_progress)
    cv2.rectangle(frame, (w - 220, 135), (w - 20, 155), (100, 100, 100), 2)
    cv2.rectangle(frame, (w - 220, 135), (w - 220 + obstacle_bar, 155), (100, 255, 255), -1)
    cv2.putText(frame, "Avoidance Goal", (w - 210, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame

def draw_plane(frame, y_pos):
    """Draw the player plane"""
    h, w = frame.shape[:2]
    x = 100
    y = int(y_pos * h)
    
    # Plane body (simple triangle + rectangle)
    pts = np.array([
        [x + 40, y],
        [x - 30, y - 15],
        [x - 30, y + 15]
    ], np.int32)
    
    cv2.fillPoly(frame, [pts], (255, 200, 0))
    cv2.polylines(frame, [pts], True, (255, 255, 255), 2)
    
    # Wings
    wing_pts = np.array([
        [x - 10, y - 30],
        [x - 10, y + 30],
        [x + 10, y]
    ], np.int32)
    cv2.fillPoly(frame, [wing_pts], (255, 150, 0))
    
    # Window
    cv2.circle(frame, (x, y), 8, (100, 200, 255), -1)
    cv2.circle(frame, (x, y), 8, (255, 255, 255), 1)
    
    # Thruster effect
    for i in range(3):
        offset = random.randint(-5, 5)
        cv2.circle(frame, (x - 35 - i*8, y + offset), 4, (255, 100 + i*50, 0), -1)

def draw_game_over(frame, success, game_blinks, obstacles_avoided):
    """Draw game over screen"""
    h, w = frame.shape[:2]
    
    # Dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
    
    if success:
        cv2.putText(frame, "🎉 EXERCISE COMPLETE!", (w//2 - 280, h//2 - 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 255, 100), 3)
        cv2.putText(frame, "Your eyes are refreshed!", (w//2 - 200, h//2 - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    else:
        cv2.putText(frame, "💥 CRASHED!", (w//2 - 150, h//2 - 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 100, 255), 3)
        cv2.putText(frame, "Try again for better eye health!", (w//2 - 250, h//2 - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    
    # Stats
    cv2.putText(frame, f"Blinks: {game_blinks}/{BLINKS_REQUIRED}", (w//2 - 150, h//2 + 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 100), 2)
    cv2.putText(frame, f"Obstacles avoided: {obstacles_avoided}/{OBSTACLES_TO_AVOID}", (w//2 - 200, h//2 + 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 255), 2)
    
    cv2.putText(frame, "Game will restart monitoring in 3 seconds...", (w//2 - 280, h//2 + 140), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
    
    return frame

def spawn_obstacle(obstacles, frame_w, frame_h):
    """Spawn a new obstacle"""
    obstacles.append(Obstacle(frame_w, frame_h))

# Video Capture
cap = cv2.VideoCapture(0)

# Eye landmark indices for left and right eyes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

print("=" * 70)
print("👁️  EYE HEALTH GUARDIAN - Blink Monitor + Exercise Game")
print("=" * 70)
print("MONITORING MODE:")
print(f"  - The app tracks your blinking frequency")
print(f"  - Warning at {NO_BLINK_WARNING} seconds without blinking")
print(f"  - Game triggers at {NO_BLINK_TRIGGER} seconds (1 minute) without blinking")
print()
print("GAME MODE (Auto-triggered):")
print(f"  - BLINK to make the plane jump")
print(f"  - Move your EYES up/down to steer the plane")
print(f"  - Goal: Blink {BLINKS_REQUIRED} times & avoid {OBSTACLES_TO_AVOID} obstacles")
print(f"  - Duration: {GAME_DURATION} seconds")
print()
print("This helps prevent eye strain and dry eyes!")
print("Press 'Q' to quit, 'R' to reset timer")
print("=" * 70)

frame_count = 0
last_obstacle_spawn = 0
game_over_time = 0
game_over_state = None
obstacles_avoided = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    current_time = time.time()
    frame_count += 1
    
    # Detect face
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    detection_result = detector.detect(mp_image)
    
    # Calculate time since last blink
    time_since_blink = current_time - last_blink_time
    
    if detection_result.face_landmarks:
        landmarks = detection_result.face_landmarks[0]
        
        # Calculate EAR for both eyes
        left_ear = calculate_eye_aspect_ratio(landmarks, LEFT_EYE)
        right_ear = calculate_eye_aspect_ratio(landmarks, RIGHT_EYE)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Detect blink
        if avg_ear < BLINK_THRESHOLD:
            blink_frames += 1
        else:
            if blink_frames >= BLINK_CONSECUTIVE_FRAMES:
                # Blink detected!
                blink_counter += 1
                last_blink_time = current_time
                time_since_blink = 0
                
                if game_active and current_time - last_blink_for_jump > 0.3:
                    # Jump in game
                    game_blinks += 1
                    plane_velocity = -0.15  # Jump up (negative = up)
                    last_blink_for_jump = current_time
                    print(f"👁️ Blink detected! Game blinks: {game_blinks}/{BLINKS_REQUIRED}")
            
            blink_frames = 0
        
        previous_ear = avg_ear
        
        # Get gaze direction for game control
        if game_active:
            gaze_y = get_gaze_direction(landmarks)
            gaze_history.append(gaze_y)
            
            # Average gaze position
            if len(gaze_history) > 0:
                target_y = sum(gaze_history) / len(gaze_history)
                # Always apply gaze control, blended with physics
                # Gaze control overrides gravity gradually
                gaze_influence = 0.3  # How much gaze affects position
                plane_y += (target_y - plane_y) * gaze_influence
                
                # Dampen velocity when actively looking
                if abs(target_y - plane_y) > 0.05:
                    plane_velocity *= 0.7  # Reduce velocity when actively steering
    
    # Game state management
    if not game_active and game_over_state is None:
        # Monitoring mode
        frame = draw_monitoring_ui(frame, time_since_blink, blink_counter)
        
        # Trigger game if no blink for too long
        if time_since_blink >= NO_BLINK_TRIGGER:
            game_active = True
            game_start_time = current_time
            game_blinks = 0
            game_score = 0
            obstacles = []
            obstacles_avoided = 0
            plane_y = 0.5
            plane_velocity = 0.0
            last_obstacle_spawn = 0
            print("\n" + "=" * 70)
            print("🎮 EYE EXERCISE GAME STARTED!")
            print("Remember: BLINK to jump, move EYES to steer!")
            print("=" * 70 + "\n")
    
    elif game_active:
        # Game mode
        game_time = current_time - game_start_time
        time_remaining = GAME_DURATION - game_time
        
        # Apply gravity and velocity to plane
        plane_velocity += 0.008  # Gravity
        plane_y += plane_velocity
        
        # Clamp plane position to screen bounds
        plane_y = max(0.1, min(0.9, plane_y))
        
        # Dampen velocity at boundaries
        if plane_y <= 0.1 or plane_y >= 0.9:
            plane_velocity *= 0.5
        
        # Spawn obstacles
        if current_time - last_obstacle_spawn > 1.5:
            spawn_obstacle(obstacles, w, h)
            last_obstacle_spawn = current_time
        
        # Update obstacles
        for obs in obstacles[:]:
            obs.update(OBSTACLE_SPEED)
            
            # Check if passed
            if obs.x < 50 and not obs.passed:
                obs.passed = True
                obstacles_avoided += 1
                game_score += 10
            
            # Check collision
            if obs.check_collision(plane_y):
                game_over_state = 'crash'
                game_over_time = current_time
                game_active = False
                print(f"\n💥 Crashed! Blinks: {game_blinks}, Avoided: {obstacles_avoided}")
            
            # Remove off-screen obstacles
            if obs.is_off_screen():
                obstacles.remove(obs)
        
        # Draw game
        frame = draw_game_ui(frame, game_blinks, game_score, obstacles_avoided, time_remaining)
        
        # Draw obstacles
        for obs in obstacles:
            obs.draw(frame)
        
        # Draw plane
        draw_plane(frame, plane_y)
        
        # Check win condition
        if game_blinks >= BLINKS_REQUIRED and obstacles_avoided >= OBSTACLES_TO_AVOID:
            game_over_state = 'success'
            game_over_time = current_time
            game_active = False
            print(f"\n🎉 SUCCESS! Great job exercising your eyes!")
        
        # Check time limit
        if time_remaining <= 0:
            if game_blinks >= BLINKS_REQUIRED and obstacles_avoided >= OBSTACLES_TO_AVOID:
                game_over_state = 'success'
            else:
                game_over_state = 'crash'
            game_over_time = current_time
            game_active = False
    
    elif game_over_state:
        # Game over screen
        frame = draw_game_over(frame, game_over_state == 'success', game_blinks, obstacles_avoided)
        
        # Auto-restart monitoring after 3 seconds
        if current_time - game_over_time > 3:
            game_over_state = None
            last_blink_time = current_time  # Reset blink timer
            blink_counter = 0
            print("\n👁️ Returning to monitoring mode...")
    
    cv2.imshow('Eye Health Guardian', frame)
    
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r') and not game_active:
        last_blink_time = current_time
        blink_counter = 0
        print("Timer reset!")

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 70)
print("Session Summary")
print(f"Total blinks detected: {blink_counter}")
print("Take care of your eyes! 👁️")
print("=" * 70)
