import cv2
import numpy as np

# Create a large canvas for the architecture diagram
width = 1400
height = 1000
canvas = np.ones((height, width, 3), dtype=np.uint8) * 250

# Colors
BG_COLOR = (250, 250, 250)
BOX_COLOR = (230, 230, 230)
INPUT_COLOR = (144, 238, 144)   # Light green
PREPROCESS_COLOR = (135, 206, 250)  # Sky blue
CNN_COLOR = (255, 182, 193)  # Light pink
RNN_COLOR = (255, 218, 185)  # Peach
CTC_COLOR = (221, 160, 221)  # Plum
LM_COLOR = (255, 255, 153)   # Light yellow
OUTPUT_COLOR = (152, 251, 152)  # Pale green
ARROW_COLOR = (100, 100, 100)
TEXT_COLOR = (0, 0, 0)

def draw_box(img, x, y, w, h, color, label, sublabel=""):
    """Draw a component box"""
    # Shadow
    cv2.rectangle(img, (x+5, y+5), (x+w+5, y+h+5), (180, 180, 180), -1)
    # Main box
    cv2.rectangle(img, (x, y), (x+w, y+h), color, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (100, 100, 100), 2)
    
    # Label
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(label, font, 0.7, 2)[0]
    text_x = x + (w - text_size[0]) // 2
    text_y = y + (h - text_size[1]) // 2
    cv2.putText(img, label, (text_x, text_y), font, 0.7, TEXT_COLOR, 2)
    
    if sublabel:
        sub_size = cv2.getTextSize(sublabel, font, 0.4, 1)[0]
        sub_x = x + (w - sub_size[0]) // 2
        sub_y = text_y + 25
        cv2.putText(img, sublabel, (sub_x, sub_y), font, 0.4, TEXT_COLOR, 1)

def draw_arrow(img, x1, y1, x2, y2, label=""):
    """Draw an arrow between components"""
    cv2.arrowedLine(img, (x1, y1), (x2, y2), ARROW_COLOR, 3, tipLength=0.02)
    
    if label:
        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2 - 10
        cv2.putText(img, label, (mid_x - 30, mid_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, ARROW_COLOR, 1)

# Title
cv2.putText(canvas, "LIP READING SYSTEM - COMPLETE PIPELINE ARCHITECTURE", 
           (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
cv2.line(canvas, (50, 55), (width-50, 55), (0, 0, 0), 2)

# ========== LAYER 1: INPUT ==========
y_start = 100
x_offset = 100

# Video Input
draw_box(canvas, x_offset, y_start, 200, 80, INPUT_COLOR, "VIDEO INPUT", "30 fps, 640x480")

# Sample video frames visualization
for i in range(3):
    frame_x = x_offset + 20 + i * 60
    frame_y = y_start + 90
    cv2.rectangle(canvas, (frame_x, frame_y), (frame_x + 50, frame_y + 40), (100, 100, 100), 2)
    cv2.putText(canvas, f"t+{i}", (frame_x + 10, frame_y + 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

# ========== LAYER 2: PREPROCESSING ==========
y_layer2 = y_start + 200

# Face Detection
draw_arrow(canvas, x_offset + 100, y_start + 80, x_offset + 100, y_layer2)
draw_box(canvas, x_offset, y_layer2, 200, 80, PREPROCESS_COLOR, "FACE DETECTION", "MediaPipe/MTCNN")

# Landmark Detection
x_offset2 = x_offset + 250
draw_arrow(canvas, x_offset + 200, y_layer2 + 40, x_offset2, y_layer2 + 40)
draw_box(canvas, x_offset2, y_layer2, 200, 80, PREPROCESS_COLOR, "LANDMARK", "468 face points")

# Mouth ROI Extraction
x_offset3 = x_offset2 + 250
draw_arrow(canvas, x_offset2 + 200, y_layer2 + 40, x_offset3, y_layer2 + 40)
draw_box(canvas, x_offset3, y_layer2, 200, 80, PREPROCESS_COLOR, "MOUTH ROI", "Crop & Normalize")

# ROI visualization
roi_x = x_offset3 + 50
roi_y = y_layer2 + 90
cv2.rectangle(canvas, (roi_x, roi_y), (roi_x + 100, roi_y + 50), (0, 255, 0), 2)
cv2.putText(canvas, "100x50px", (roi_x + 10, roi_y + 30), 
           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

# ========== LAYER 3: FEATURE EXTRACTION ==========
y_layer3 = y_layer2 + 200
x_cnn = x_offset + 350

# 3D CNN
draw_arrow(canvas, x_offset3 + 100, y_layer2 + 80, x_cnn + 150, y_layer3, "T frames")
draw_box(canvas, x_cnn, y_layer3, 300, 100, CNN_COLOR, "3D CONVOLUTIONAL", "Spatial-Temporal")

# CNN layers visualization
cnn_layers = ["Conv3D(32)", "MaxPool3D", "Conv3D(64)", "Conv3D(128)"]
for i, layer in enumerate(cnn_layers):
    layer_x = x_cnn + 20 + i * 65
    layer_y = y_layer3 + 110
    cv2.rectangle(canvas, (layer_x, layer_y), (layer_x + 55, layer_y + 30), (255, 150, 150), -1)
    cv2.rectangle(canvas, (layer_x, layer_y), (layer_x + 55, layer_y + 30), (100, 100, 100), 1)
    
    # Split layer name and params
    parts = layer.split('(')
    layer_name = parts[0]
    layer_param = parts[1].rstrip(')') if len(parts) > 1 else ""
    
    cv2.putText(canvas, layer_name, (layer_x + 5, layer_y + 15), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
    if layer_param:
        cv2.putText(canvas, layer_param, (layer_x + 5, layer_y + 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 0), 1)

# ========== LAYER 4: SEQUENCE PROCESSING ==========
y_layer4 = y_layer3 + 180
x_rnn = x_cnn

# Bidirectional LSTM/GRU
draw_arrow(canvas, x_cnn + 150, y_layer3 + 100, x_rnn + 150, y_layer4, "Features")
draw_box(canvas, x_rnn, y_layer4, 300, 100, RNN_COLOR, "BIDIRECTIONAL LSTM", "2 x 256 units")

# LSTM visualization
lstm_x = x_rnn + 30
lstm_y = y_layer4 + 110
for i in range(5):
    cell_x = lstm_x + i * 50
    cv2.rectangle(canvas, (cell_x, lstm_y), (cell_x + 40, lstm_y + 40), (255, 200, 150), -1)
    cv2.rectangle(canvas, (cell_x, lstm_y), (cell_x + 40, lstm_y + 40), (100, 100, 100), 2)
    cv2.putText(canvas, f"t{i}", (cell_x + 10, lstm_y + 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    if i < 4:
        cv2.arrowedLine(canvas, (cell_x + 40, lstm_y + 20), (cell_x + 50, lstm_y + 20), 
                       (100, 100, 100), 2, tipLength=0.3)

# ========== LAYER 5: DECODING ==========
y_layer5 = y_layer4 + 180
x_ctc = x_rnn - 200

# CTC Layer
draw_arrow(canvas, x_rnn + 150, y_layer4 + 100, x_ctc + 150, y_layer5, "Sequence")
draw_box(canvas, x_ctc, y_layer5, 250, 80, CTC_COLOR, "CTC DECODER", "Align & Decode")

# Language Model
x_lm = x_ctc + 300
draw_arrow(canvas, x_ctc + 250, y_layer5 + 40, x_lm, y_layer5 + 40, "Raw Text")
draw_box(canvas, x_lm, y_layer5, 250, 80, LM_COLOR, "LANGUAGE MODEL", "Beam Search + n-gram")

# ========== LAYER 6: OUTPUT ==========
y_layer6 = y_layer5 + 150
x_output = x_lm - 100

# Final Output
draw_arrow(canvas, x_lm + 125, y_layer5 + 80, x_output + 150, y_layer6)
draw_box(canvas, x_output, y_layer6, 300, 80, OUTPUT_COLOR, "TEXT OUTPUT", "Final Transcription")

# Example output
cv2.putText(canvas, '"Hello World"', (x_output + 80, y_layer6 + 100), 
           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 0), 2)

# ========== SIDE PANEL: KEY INFORMATION ==========
info_x = 50
info_y = y_layer3

cv2.rectangle(canvas, (info_x - 10, info_y - 10), (info_x + 250, info_y + 380), (200, 200, 200), -1)
cv2.rectangle(canvas, (info_x - 10, info_y - 10), (info_x + 250, info_y + 380), (100, 100, 100), 2)

cv2.putText(canvas, "KEY COMPONENTS:", (info_x, info_y + 20), 
           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

info_items = [
    ("1. INPUT:", "Video @ 30fps"),
    ("", "Extract frames"),
    ("2. PREPROCESSING:", "Detect face & lips"),
    ("", "Normalize mouth ROI"),
    ("3. CNN:", "Extract features"),
    ("", "Spatial + Temporal"),
    ("4. RNN/LSTM:", "Sequence modeling"),
    ("", "Context learning"),
    ("5. CTC:", "Alignment-free"),
    ("", "Decode to chars"),
    ("6. LANGUAGE MODEL:", "Fix errors"),
    ("", "Add context"),
    ("7. OUTPUT:", "Final text")
]

y_offset = info_y + 50
for item, desc in info_items:
    if item:
        cv2.putText(canvas, item, (info_x, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    else:
        cv2.putText(canvas, desc, (info_x + 20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)
    y_offset += 25

# ========== BOTTOM: TRAINING INFO ==========
train_y = height - 120
cv2.rectangle(canvas, (50, train_y), (width - 50, height - 20), (255, 240, 200), -1)
cv2.rectangle(canvas, (50, train_y), (width - 50, height - 20), (100, 100, 100), 2)

cv2.putText(canvas, "TRAINING REQUIREMENTS:", (70, train_y + 30), 
           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

train_info = [
    "Dataset: 100,000+ labeled video clips (LRS2/LRS3)",
    "Hardware: GPU (V100/A100) for weeks",
    "Loss: CTC Loss + Cross-Entropy",
    "Accuracy: 50-60% word level (state-of-the-art)"
]

y_offset = train_y + 60
for i, info in enumerate(train_info):
    cv2.putText(canvas, f"• {info}", (90, y_offset + i * 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1)

# Legend
cv2.putText(canvas, "Press 'Q' to close", (width - 200, height - 10), 
           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

# Display
cv2.imshow('Lip Reading Pipeline Architecture', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save the diagram
cv2.imwrite('lip_reading_architecture.png', canvas)
print("Architecture diagram saved as 'lip_reading_architecture.png'")
