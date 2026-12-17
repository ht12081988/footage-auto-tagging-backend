import os
import requests
from sqlalchemy import create_engine, text

models = {
    'yolov8-violence.pt': 'https://huggingface.co/siwon23/violence-detection-yolov8/resolve/main/yolo_best.pt',
    'yolov8-weapon.pt': 'https://huggingface.co/Hadi959/weapon-detection-yolov8/resolve/main/best.pt',
    'yolov8-fall.pt': 'https://huggingface.co/kamalchibrani/yolov8_fall_detection_25/resolve/main/best.pt',
    'yolov8-pothole.pt': 'https://huggingface.co/Harisanth/Pothole-Finetuned-YOLOv8/resolve/main/best.pt'
}

for filename, url in models.items():
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        r = requests.get(url)
        with open(filename, 'wb') as f:
            f.write(r.content)
    else:
        print(f"{filename} already exists.")

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://postgres:Admin%40123@localhost:5432/footage_auto_tagging")
engine = create_engine(DATABASE_URL)

try:
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE videos ADD COLUMN process_violence BOOLEAN DEFAULT false;"))
        print("Added process_violence column")
except Exception as e:
    print("process_violence error:", e)

try:
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE videos ADD COLUMN process_weapon BOOLEAN DEFAULT false;"))
        print("Added process_weapon column")
except Exception as e:
    print("process_weapon error:", e)

try:
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE videos ADD COLUMN process_fall BOOLEAN DEFAULT false;"))
        print("Added process_fall column")
except Exception as e:
    print("process_fall error:", e)

try:
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE videos ADD COLUMN process_pothole BOOLEAN DEFAULT false;"))
        print("Added process_pothole column")
except Exception as e:
    print("process_pothole error:", e)

