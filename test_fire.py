import cv2
from ultralytics import YOLO

model = YOLO('yolov8-fire.pt')
cap = cv2.VideoCapture('test_fire.mp4')
ret, frame = cap.read()
if ret:
    results = model(frame, conf=0.1)
    print("Boxes:", results[0].boxes)
    print("Confidences:", results[0].boxes.conf.tolist() if len(results[0].boxes) > 0 else [])
    print("Classes:", results[0].boxes.cls.tolist() if len(results[0].boxes) > 0 else [])
    print("Names:", model.names)
cap.release()
