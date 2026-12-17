from ultralytics import YOLO
import urllib.request
import cv2
import json

# Download a sample pothole image
url = "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg"
urllib.request.urlretrieve(url, "test.jpg")

model = YOLO("yolov8-seg-pothole.pt")
results = model("test.jpg")

print(f"Detected {len(results[0].boxes)} objects.")
if results[0].masks:
    masks = results[0].masks.xyn
    print(f"Extracted {len(masks)} masks.")
    for i, mask in enumerate(masks):
        print(f"Mask {i} points: {len(mask)}")
        # Verify JSON serialization
        print(f"Sample JSON: {json.dumps(mask.tolist())[:50]}...")
else:
    print("No masks found (expected if image has no potholes, but testing logic).")
