import cv2
import mediapipe as mp
import numpy as np
import math
import random
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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

# Game settings
GAME_WIDTH = 1000
GAME_HEIGHT = 600
GROUND_HEIGHT = 450

# Colors
SKY_COLOR = (135, 206, 250)
GROUND_COLOR = (34, 139, 34)
MOUNTAIN_COLOR = (105, 105, 105)
CLOUD_COLOR = (255, 255, 255)
PLANE_COLOR = (0, 191, 255)
PLANE_OUTLINE = (0, 100, 200)
OBSTACLE_COLOR = (220, 20, 60)
TEXT_COLOR = (255, 255, 255)

# Game variables
class Plane:
    def __init__(self):
        self.x = 200  # Fixed horizontal position
        self.y = GROUND_HEIGHT - 80
        self.width = 60
        self.height = 40
        self.velocity_y = 0
        self.is_jumping = False
        self.gravity = 0.8
        self.jump_power = -18
        self.rotation = 0  # For visual effect when jumping
        
    def jump(self):
        if not self.is_jumping:
            self.velocity_y = self.jump_power
            self.is_jumping = True
    
    def update(self):
        if self.is_jumping:
            self.y += self.velocity_y
            self.velocity_y += self.gravity
            
            # Rotation effect (tilt up when jumping, down when falling)
            self.rotation = -self.velocity_y * 2
            self.rotation = np.clip(self.rotation, -30, 30)
            
            # Land
            if self.y >= GROUND_HEIGHT - 80:
                self.y = GROUND_HEIGHT - 80
                self.is_jumping = False
                self.velocity_y = 0
                self.rotation = 0
        else:
            self.rotation = 0
    
    def draw(self, img):
        # Create plane shape
        # Body (fuselage)
        body = np.array([
            [-30, 0],   # Nose
            [20, -8],   # Top back
            [25, 0],    # Tail top
            [20, 8],    # Bottom back
        ], np.int32)
        
        # Wings
        wing = np.array([
            [-10, -5],
            [-10, -20],
            [15, -15],
            [15, -5]
        ], np.int32)
        
        wing_bottom = np.array([
            [-10, 5],
            [-10, 15],
            [10, 12],
            [10, 5]
        ], np.int32)
        
        # Rotate and translate
        angle_rad = math.radians(self.rotation)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        
        def rotate_point(point):
            x, y = point
            new_x = x * cos_a - y * sin_a + self.x
            new_y = x * sin_a + y * cos_a + self.y
            return [int(new_x), int(new_y)]
        
        body_rotated = np.array([rotate_point(p) for p in body], np.int32)
        wing_rotated = np.array([rotate_point(p) for p in wing], np.int32)
        wing_bottom_rotated = np.array([rotate_point(p) for p in wing_bottom], np.int32)
        
        # Draw plane
        cv2.fillPoly(img, [wing_rotated], (150, 150, 255))
        cv2.fillPoly(img, [wing_bottom_rotated], (100, 100, 200))
        cv2.fillPoly(img, [body_rotated], PLANE_COLOR)
        cv2.polylines(img, [body_rotated], True, PLANE_OUTLINE, 2)
        
        # Cockpit window
        window_x = int(self.x - 15 * cos_a + self.y * 0)
        window_y = int(self.y - 15 * sin_a)
        cv2.circle(img, (window_x, window_y), 5, (50, 50, 50), -1)

class Obstacle:
    def __init__(self):
        self.x = GAME_WIDTH
        self.y = GROUND_HEIGHT - 60
        self.width = 50
        self.height = 60
        self.speed = 7
        
    def update(self):
        self.x -= self.speed
        
    def draw(self, img):
        # Draw cactus-like obstacle
        # Main body
        cv2.rectangle(img, 
                     (int(self.x - self.width//4), int(self.y - self.height)),
                     (int(self.x + self.width//4), int(self.y)),
                     OBSTACLE_COLOR, -1)
        
        # Left arm
        cv2.rectangle(img,
                     (int(self.x - self.width//2), int(self.y - self.height//2)),
                     (int(self.x - self.width//4), int(self.y - self.height//3)),
                     OBSTACLE_COLOR, -1)
        
        # Right arm
        cv2.rectangle(img,
                     (int(self.x + self.width//4), int(self.y - self.height*0.7)),
                     (int(self.x + self.width//2), int(self.y - self.height*0.6)),
                     OBSTACLE_COLOR, -1)
        
        # Outline
        cv2.rectangle(img, 
                     (int(self.x - self.width//4), int(self.y - self.height)),
                     (int(self.x + self.width//4), int(self.y)),
                     (139, 0, 0), 2)
    
    def is_off_screen(self):
        return self.x < -self.width

class Cloud:
    def __init__(self):
        self.x = GAME_WIDTH + random.randint(0, 200)
        self.y = random.randint(50, 250)
        self.speed = random.uniform(1, 3)
        
    def update(self):
        self.x -= self.speed
        
    def draw(self, img):
        cv2.circle(img, (int(self.x), int(self.y)), 25, CLOUD_COLOR, -1)
        cv2.circle(img, (int(self.x + 20), int(self.y)), 30, CLOUD_COLOR, -1)
        cv2.circle(img, (int(self.x + 40), int(self.y)), 25, CLOUD_COLOR, -1)
        cv2.circle(img, (int(self.x - 20), int(self.y)), 20, CLOUD_COLOR, -1)

# Initialize game objects
plane = Plane()
obstacles = []
clouds = []
score = 0
game_over = False
spawn_timer = 0
cloud_timer = 0
ground_offset = 0

# Helper functions
def calculate_finger_distance(landmark1, landmark2):
    return math.sqrt((landmark2.x - landmark1.x)**2 + (landmark2.y - landmark1.y)**2)

def is_hand_open(landmarks):
    """Check if hand is open (fingers extended)"""
    if len(landmarks) < 21:
        return False
    
    # Check if fingers are extended by comparing fingertip to MCP joint
    # When hand faces camera with fingers up, fingertips have SMALLER y than knuckles
    index_extended = landmarks[8].y < landmarks[5].y
    middle_extended = landmarks[12].y < landmarks[9].y
    ring_extended = landmarks[16].y < landmarks[13].y
    pinky_extended = landmarks[20].y < landmarks[17].y
    
    # Count extended fingers (thumb is tricky so we skip it)
    extended_count = sum([index_extended, middle_extended, ring_extended, pinky_extended])
    
    # Hand is open if at least 3 fingers are extended
    return extended_count >= 3

def is_fist(landmarks):
    """Check if hand is closed (fist)"""
    if len(landmarks) < 21:
        return False
    
    # Check if fingertips are close to palm
    palm_center = landmarks[0]  # Wrist
    
    fingers_closed = 0
    for tip_idx in [8, 12, 16, 20]:  # Index, middle, ring, pinky tips
        dist = calculate_finger_distance(palm_center, landmarks[tip_idx])
        if dist < 0.15:  # Threshold for closed finger
            fingers_closed += 1
    
    return fingers_closed >= 3

def draw_background(img, offset):
    # Sky
    img[:GROUND_HEIGHT, :] = SKY_COLOR
    
    # Mountains in background
    for i in range(3):
        x_offset = (i * 400 - offset // 3) % 1200
        pts = np.array([
            [x_offset - 100, GROUND_HEIGHT],
            [x_offset, GROUND_HEIGHT - 150],
            [x_offset + 100, GROUND_HEIGHT]
        ], np.int32)
        cv2.fillPoly(img, [pts], MOUNTAIN_COLOR)
    
    # Ground
    cv2.rectangle(img, (0, GROUND_HEIGHT), (GAME_WIDTH, GAME_HEIGHT), GROUND_COLOR, -1)
    
    # Ground details (grass tufts)
    for i in range(0, GAME_WIDTH + 100, 80):
        x_pos = (i - offset % 80)
        if 0 <= x_pos <= GAME_WIDTH:
            cv2.line(img, (x_pos, GROUND_HEIGHT), (x_pos, GROUND_HEIGHT + 10), (0, 100, 0), 2)
            cv2.line(img, (x_pos + 5, GROUND_HEIGHT), (x_pos + 5, GROUND_HEIGHT + 8), (0, 100, 0), 2)

# Video Capture
cap = cv2.VideoCapture(0)

print("=" * 50)
print("SIDE-SCROLLING PLANE GAME")
print("=" * 50)
print("CONTROLS:")
print("  OPEN HAND ✋ - Jump over obstacles")
print("  Plane flies automatically!")
print("=" * 50)
print("Press 'q' to quit, 'r' to restart")
print("=" * 50)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    
    # Create game screen
    game_screen = np.zeros((GAME_HEIGHT, GAME_WIDTH, 3), dtype=np.uint8)
    
    if not game_over:
        # *** DEFAULT FORWARD SPEED: Change 7 to adjust scrolling speed ***
        scroll_speed = 7
        ground_offset += scroll_speed
        
        # Draw background
        draw_background(game_screen, ground_offset)
        
        # Process hand detection
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = detector.detect(mp_image)
        
        hand_detected = False
        if detection_result.hand_landmarks:
            landmarks = detection_result.hand_landmarks[0]
            hand_detected = True
            
            # Draw hand landmarks on camera feed
            for landmark in landmarks:
                h_frame, w_frame, _ = frame.shape
                cx, cy = int(landmark.x * w_frame), int(landmark.y * h_frame)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
            
            # Gesture recognition
            if is_hand_open(landmarks):
                plane.jump()
                cv2.putText(frame, "JUMP! HAND OPEN", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                # Draw indicator on game screen too
                cv2.circle(game_screen, (GAME_WIDTH - 50, 50), 30, (0, 255, 255), -1)
                cv2.putText(game_screen, "JUMP!", (GAME_WIDTH - 150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            elif is_fist(landmarks):
                cv2.putText(frame, "FLYING", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Update plane
        plane.update()
        
        # Update and draw clouds
        cloud_timer += 1
        if cloud_timer > 60:
            clouds.append(Cloud())
            cloud_timer = 0
        
        for cloud in clouds[:]:
            cloud.update()
            cloud.draw(game_screen)
            if cloud.x < -100:
                clouds.remove(cloud)
        
        # Spawn obstacles
        spawn_timer += 1
        # *** OBSTACLE SPAWN RATE: Change 90 to adjust how often obstacles appear (higher = less frequent) ***
        if spawn_timer > 90:
            obstacles.append(Obstacle())
            spawn_timer = 0
        
        # Update and draw obstacles
        for obstacle in obstacles[:]:
            obstacle.update()
            obstacle.draw(game_screen)
            
            # Check collision (more precise hitbox)
            plane_left = plane.x - 25
            plane_right = plane.x + 25
            plane_top = plane.y - 20
            plane_bottom = plane.y + 15
            
            obs_left = obstacle.x - obstacle.width // 2
            obs_right = obstacle.x + obstacle.width // 2
            obs_top = obstacle.y - obstacle.height
            obs_bottom = obstacle.y
            
            if (plane_right > obs_left and plane_left < obs_right and
                plane_bottom > obs_top and plane_top < obs_bottom):
                game_over = True
            
            # Remove off-screen obstacles
            if obstacle.is_off_screen():
                obstacles.remove(obstacle)
                score += 10
        
        # Draw plane
        plane.draw(game_screen)
        
        # Draw HUD
        cv2.putText(game_screen, f"Score: {score}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, TEXT_COLOR, 2)
        
        if not hand_detected:
            cv2.putText(game_screen, "Show your hand!", (GAME_WIDTH//2 - 150, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    else:
        # Game over screen
        draw_background(game_screen, ground_offset)
        cv2.putText(game_screen, "GAME OVER!", (GAME_WIDTH//2 - 180, GAME_HEIGHT//2 - 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        cv2.putText(game_screen, f"Final Score: {score}", (GAME_WIDTH//2 - 150, GAME_HEIGHT//2 + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, TEXT_COLOR, 2)
        cv2.putText(game_screen, "Press 'R' to restart", (GAME_WIDTH//2 - 150, GAME_HEIGHT//2 + 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
    
    # Display
    cv2.imshow('Camera Feed', frame)
    cv2.imshow('Plane Game - Side Scroller', game_screen)
    
    # Key controls
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        # Restart game
        plane = Plane()
        obstacles = []
        clouds = []
        score = 0
        game_over = False
        spawn_timer = 0
        cloud_timer = 0
        ground_offset = 0

cap.release()
cv2.destroyAllWindows()
