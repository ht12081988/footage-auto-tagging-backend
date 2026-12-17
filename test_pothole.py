import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8-pothole.pt")
print("Classes:", model.names)

# Create a random noise image to see if it predicts anything at 0 conf
img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
results = model(img, conf=0.01)

print("Number of detections:", len(results[0].boxes))
if len(results[0].boxes) > 0:
    print("Detected classes:", [model.names[int(c)] for c in results[0].boxes.cls])
