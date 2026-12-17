import cv2
from ultralytics import YOLO

model = YOLO('yolov8-fire.pt')
cap = cv2.VideoCapture('test_fire.mp4')
frame_idx = 0
total_detections = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % 30 == 0:
        results = model(frame, conf=0.1, verbose=False)
        boxes = results[0].boxes
        if len(boxes) > 0:
            total_detections += len(boxes)
            print(f"Frame {frame_idx}: Detected {len(boxes)} boxes. Confs: {boxes.conf.tolist()}")
    frame_idx += 1
cap.release()
print(f"Total detections sampled at 1fps: {total_detections}")
